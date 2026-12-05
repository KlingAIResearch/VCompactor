"""Output heads on the grouped query representations.

EmbeddingHead (labeled Visual Token Head in Fig. S3a) is kept for inference. KVAlignmentHead is the temporary,
training-only KV head of the LLaVA intermediate-alignment phase (Fig. S2a), with its reverse projection for
reconstruction.
"""
from dataclasses import asdict, dataclass, field
from typing import List

import torch
import torch.nn as nn

from vcompactor.models.config import VCompactorConfig
from vcompactor.models.rope import group_centres


class EmbeddingHead(nn.Module):
    """Concatenate the query sub-tokens of each output position and project them to the VLM dimension: RMSNorm, a
    linear map, then the fixed channelwise scale and shift of the input features. Zero-initialized, so training starts
    from the mean vision token."""

    def __init__(self, cfg: VCompactorConfig):
        super().__init__()
        self.cfg = cfg
        dim = cfg.subtokens_per_token * cfg.width
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.proj = nn.Linear(dim, cfg.vision_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, queries, feature_mean, feature_std):
        """queries [B, m * u, width] -> compact tokens [B, m, d] in the VLM's input space."""
        cfg = self.cfg
        grouped = queries.float().reshape(queries.shape[0], -1, cfg.subtokens_per_token * cfg.width)
        return feature_mean + feature_std * self.proj(self.norm(grouped))


@dataclass
class KVHeadConfig:
    target_layers: List[int] = field(default_factory=lambda: list(range(8, 20)))
    num_layers: int = 28
    num_kv_heads: int = 4
    kv_head_dim: int = 128
    use_beta: bool = True
    # positions one temporal step occupies in the VLM input: grid^2 (LLaVA-OneVision), grid * (grid + 1) with
    # LLaVA-Video's newline after every row
    step_span: int = 196

    @property
    def code_dim(self) -> int:
        return len(self.target_layers) * self.num_kv_heads * (2 * self.kv_head_dim + 1)

    def to_dict(self) -> dict:
        return asdict(self)


class KVAlignmentHead(nn.Module):
    """Grouped query representations -> normalized keys, values and logit biases for every target layer and KV head
    (12 x 4 x (128 + 128 + 1) channels on LLaVA-7B). Keys and values are restored with the frozen VLM's pre-RoPE
    statistics; keys are rotated to the centre of their temporal step. The reverse projection maps the complete code
    back to query representations for the reconstruction decoder. Initialized as a unit-output-scale random matrix and
    its approximate pseudoinverse."""

    def __init__(self, cfg: VCompactorConfig, kv: KVHeadConfig):
        super().__init__()
        self.cfg, self.kv_cfg = cfg, kv
        dim = cfg.subtokens_per_token * cfg.width
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.proj = nn.Linear(dim, kv.code_dim)
        self.reverse = nn.Linear(kv.code_dim, dim)
        with torch.no_grad():
            nn.init.normal_(self.proj.weight, std=dim ** -0.5)
            nn.init.zeros_(self.proj.bias)
            self.reverse.weight.copy_(self.proj.weight.t() * (dim / kv.code_dim))
            nn.init.zeros_(self.reverse.bias)
        shape = (len(kv.target_layers), kv.num_kv_heads, kv.kv_head_dim)
        for name in ("k_mean", "v_mean"):
            self.register_buffer(name, torch.zeros(shape))
        for name in ("k_std", "v_std"):
            self.register_buffer(name, torch.ones(shape))

    @torch.no_grad()
    def set_kv_stats(self, k_mean, k_std, v_mean, v_std):
        self.k_mean.copy_(k_mean)
        self.k_std.copy_(k_std)
        self.v_mean.copy_(v_mean)
        self.v_std.copy_(v_std)

    def codes(self, queries):
        """[B, m * u, width] -> normalized KV codes [B, m, code_dim]."""
        cfg = self.cfg
        grouped = queries.float().reshape(queries.shape[0], -1, cfg.subtokens_per_token * cfg.width)
        return self.proj(self.norm(grouped))

    def reverse_queries(self, codes):
        """[B, m, code_dim] -> query representations [B, m * u, width]."""
        return self.reverse(codes).view(codes.shape[0], -1, self.cfg.width)

    def kv(self, codes):
        """Codes of one input [m, code_dim] -> pre-RoPE keys, values [L_t, H_kv, m, d_h] and beta [L_t, H_kv, m]."""
        kv = self.kv_cfg
        o = codes.view(-1, len(kv.target_layers), kv.num_kv_heads, 2 * kv.kv_head_dim + 1).permute(1, 2, 0, 3)
        keys = o[..., : kv.kv_head_dim] * self.k_std[:, :, None] + self.k_mean[:, :, None]
        values = o[..., kv.kv_head_dim : 2 * kv.kv_head_dim] * self.v_std[:, :, None] + self.v_mean[:, :, None]
        return keys, values, o[..., -1]

    def token_positions(self, n_steps: int, prefix_len: int):
        """Position of every compact token in the uncompressed input: the centre of its temporal step (or group)."""
        steps = group_centres(self.cfg, n_steps, "cpu")
        span = self.kv_cfg.step_span
        centres = torch.round(steps * span).long() + span // 2
        return (prefix_len + centres).repeat_interleave(self.cfg.tokens_per_step)
