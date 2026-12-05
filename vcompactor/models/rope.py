"""3D rotary position embeddings of the two streams (Sec. A.1 of the supplement).

Vision tokens use their (t, h, w) coordinates. Query sub-token u of output position s at temporal step t uses
(t, 4s + u, 0), i.e. the j-th query of a step sits at (t, j, 0).
"""
import torch

from vcompactor.models.config import VCompactorConfig


def group_centres(cfg: VCompactorConfig, n_steps: int, device) -> torch.Tensor:
    """Temporal coordinate of every query group: each step itself, or with temporal_groups = G the mean index of the
    steps assigned to group floor(t * G / n_steps)."""
    steps = torch.arange(n_steps, device=device, dtype=torch.float32)
    if not cfg.temporal_groups:
        return steps
    group = (torch.arange(n_steps, device=device) * cfg.temporal_groups) // n_steps
    sums = torch.zeros(cfg.temporal_groups, device=device).index_add_(0, group, steps)
    return sums / torch.bincount(group, minlength=cfg.temporal_groups).clamp(min=1).float()


def rope_tables(positions: torch.Tensor, cfg: VCompactorConfig):
    """positions [N, 3] (t, h, w) -> cos, sin [N, head_dim / 2]."""
    angles = []
    for axis, (dim, theta) in enumerate(((cfg.rope_time, cfg.theta_time), (cfg.rope_space, cfg.theta_space),
                                         (cfg.rope_space, cfg.theta_space))):
        freqs = theta ** (-torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32) / dim)
        angles.append(positions[:, axis : axis + 1].float() * freqs)
    angles = torch.cat(angles, dim=-1)
    return angles.cos(), angles.sin()


def stream_ropes(cfg: VCompactorConfig, n_steps: int, device):
    """RoPE tables [(cos, sin) of the vision stream, (cos, sin) of the query stream]."""
    t, g, j = (torch.arange(n, device=device, dtype=torch.float32)
               for n in (n_steps, cfg.grid, cfg.queries_per_step))
    g = g * cfg.space_scale
    vision = torch.stack(torch.meshgrid(t, g, g, indexing="ij"), dim=-1).reshape(-1, 3)
    zero = torch.zeros(1, device=device)
    query = torch.stack(torch.meshgrid(group_centres(cfg, n_steps, device), j, zero, indexing="ij"),
                        dim=-1).reshape(-1, 3)
    return [rope_tables(vision, cfg), rope_tables(query, cfg)]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [B, H, N, d]; rotates the (first half, second half) pairs."""
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
