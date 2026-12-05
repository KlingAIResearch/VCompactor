"""Double-stream encoder (Sec. 3.2): a vision stream and a query stream with joint bidirectional attention."""
import torch
import torch.nn as nn

from vcompactor.models.blocks import DoubleStreamBlock, run_blocks
from vcompactor.models.config import VCompactorConfig


class DoubleStreamEncoder(nn.Module):
    """Standardized vision tokens [B, n_steps * grid^2, d] -> final query representations
    [B, groups * queries_per_step, width], step by step and, within a step, output position by output position and
    sub-token by sub-token. The learned query bank is repeated across temporal steps (or groups)."""

    def __init__(self, cfg: VCompactorConfig):
        super().__init__()
        self.cfg = cfg
        w = cfg.width
        self.vision_in = nn.Linear(cfg.vision_dim, w)
        self.query_bank = nn.Parameter(torch.randn(cfg.queries_per_step, w) * w ** -0.5)
        self.query_in = nn.Linear(w, w)
        # the last block keeps only the query stream's outputs; vision features still supply keys and values
        self.blocks = nn.ModuleList([DoubleStreamBlock(cfg, (i < cfg.encoder_depth - 1, True))
                                     for i in range(cfg.encoder_depth)])
        self.norm_out = nn.RMSNorm(w, eps=1e-6)
        self.query_out = nn.Linear(w, w)

    def forward(self, x, n_steps: int, ropes):
        groups = self.cfg.temporal_groups or n_steps
        q = self.query_in(self.query_bank).repeat(groups, 1)[None].expand(x.shape[0], -1, -1)
        _, q = run_blocks(self.blocks, [self.vision_in(x), q], ropes, self.cfg.gradient_checkpointing)
        return self.query_out(self.norm_out(q.float()))
