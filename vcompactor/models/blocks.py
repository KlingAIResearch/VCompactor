"""Double-stream Transformer block (Fig. S1b of the supplement).

Each stream has its own QKV projection, feed-forward network and normalization; joint bidirectional attention runs
over the concatenated streams. Blocks use pre-normalization, headwise query-key normalization, Q/K RoPE and sandwich
RMSNorm before each residual sum. In the final encoder (decoder) block only the query (mask) stream is updated;
the other stream still supplies keys and values.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from vcompactor.models.config import VCompactorConfig
from vcompactor.models.rope import apply_rope


class SwiGLU(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        hidden = 256 * ((8 * width // 3 + 255) // 256)
        self.w12 = nn.Linear(width, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class StreamLayer(nn.Module):
    """One stream's weights in a double-stream block. A stream without output only supplies keys and values."""

    def __init__(self, cfg: VCompactorConfig, has_output: bool = True):
        super().__init__()
        w = cfg.width
        self.attn_norm = nn.RMSNorm(w, eps=1e-6)
        self.qkv = nn.Linear(w, 3 * w, bias=False)
        self.k_norm = nn.RMSNorm(cfg.head_dim, eps=1e-6)
        self.has_output = has_output
        if has_output:
            self.q_norm = nn.RMSNorm(cfg.head_dim, eps=1e-6)
            self.proj = nn.Linear(w, w, bias=False)
            self.mlp_norm = nn.RMSNorm(w, eps=1e-6)
            self.mlp = SwiGLU(w)
            self.attn_post = nn.RMSNorm(w, eps=1e-6)
            self.mlp_post = nn.RMSNorm(w, eps=1e-6)


class DoubleStreamBlock(nn.Module):
    """Joint bidirectional attention over [stream 0 | stream 1]; everything else is per stream."""

    def __init__(self, cfg: VCompactorConfig, outputs=(True, True)):
        super().__init__()
        self.heads, self.head_dim = cfg.width // cfg.head_dim, cfg.head_dim
        self.streams = nn.ModuleList([StreamLayer(cfg, has_output) for has_output in outputs])

    def forward(self, xs, ropes):
        """Residual streams and norms stay in fp32; linear layers and attention run in bf16 under autocast.
        Streams without output come back as None."""
        xs = [x.float() for x in xs]
        qs, ks, vs = [], [], []
        for x, s, (cos, sin) in zip(xs, self.streams, ropes):
            b, n, _ = x.shape
            q, k, v = s.qkv(s.attn_norm(x)).view(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
            if s.has_output:
                qs.append(apply_rope(s.q_norm(q.float()), cos, sin).to(v.dtype))
            ks.append(apply_rope(s.k_norm(k.float()), cos, sin).to(v.dtype))
            vs.append(v)
        keep = [s.has_output for s in self.streams]
        attended = F.scaled_dot_product_attention(torch.cat(qs, 2), torch.cat(ks, 2), torch.cat(vs, 2))
        parts = iter(attended.split([x.shape[1] for x, k_ in zip(xs, keep) if k_], 2))
        out = []
        for x, s, keep_s in zip(xs, self.streams, keep):
            if not keep_s:
                out.append(None)
                continue
            o = next(parts)
            b, n, _ = x.shape
            x = x + s.attn_post(s.proj(o.transpose(1, 2).reshape(b, n, -1)).float())
            out.append(x + s.mlp_post(s.mlp(s.mlp_norm(x)).float()))
        return out


def run_blocks(blocks, xs, ropes, gradient_checkpointing: bool):
    for block in blocks:
        if gradient_checkpointing and torch.is_grad_enabled():
            xs = checkpoint(block, xs, ropes, use_reentrant=False)
        else:
            xs = block(xs, ropes)
    return xs


def init_weights(module: nn.Module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
