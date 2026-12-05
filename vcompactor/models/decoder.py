"""Training-only double-stream decoder for reconstruction (Sec. 3.2, Fig. S1a)."""
import torch
import torch.nn as nn

from vcompactor.models.blocks import DoubleStreamBlock, run_blocks
from vcompactor.models.config import VCompactorConfig


class DoubleStreamDecoder(nn.Module):
    """Final encoder query representations [B, groups * queries_per_step, width] -> standardized vision features
    [B, n_steps * grid^2, d]. A single learned mask vector is repeated over the original spatiotemporal grid; the last
    block keeps only the mask stream's outputs."""

    def __init__(self, cfg: VCompactorConfig):
        super().__init__()
        self.cfg = cfg
        w = cfg.width
        self.mask_token = nn.Parameter(torch.randn(w) * w ** -0.5)
        self.mask_in = nn.Linear(w, w)
        self.query_in = nn.Linear(w, w)
        self.blocks = nn.ModuleList([DoubleStreamBlock(cfg, (True, i < cfg.decoder_depth - 1))
                                     for i in range(cfg.decoder_depth)])
        self.norm_out = nn.RMSNorm(w, eps=1e-6)
        self.recon_out = nn.Linear(w, cfg.vision_dim)

    def forward(self, queries, n_steps: int, ropes):
        b = queries.shape[0]
        masks = self.mask_in(self.mask_token).expand(b, n_steps * self.cfg.tokens_per_frame, -1)
        masks, _ = run_blocks(self.blocks, [masks, self.query_in(queries)], ropes, self.cfg.gradient_checkpointing)
        return self.recon_out(self.norm_out(masks.float()))
