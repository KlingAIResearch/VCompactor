"""Shared training utilities: configuration, distributed setup, schedules, EMA, checkpoints and logging."""
import argparse
import json
import math
import os
import time

import torch
import torch.distributed as dist


def parse_args(parser: argparse.ArgumentParser, argv=None, required=()):
    """Parse arguments with optional YAML defaults (--config); command-line values override the file."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    known, _ = pre.parse_known_args(argv)
    parser.add_argument("--config", help="YAML file with default values for the arguments below")
    if known.config:
        import yaml

        with open(known.config) as f:
            values = yaml.safe_load(f) or {}
        valid = {action.dest for action in parser._actions}
        unknown = sorted(set(values) - valid)
        if unknown:
            raise ValueError(f"unknown keys in {known.config}: {unknown}")
        parser.set_defaults(**values)
    args = parser.parse_args(argv)
    missing = [name for name in required if getattr(args, name) in (None, "")]
    if missing:
        parser.error("missing required arguments: " + ", ".join("--" + m.replace("_", "-") for m in missing))
    return args


def init_distributed():
    """-> (rank, world size, distributed). Launch with torchrun; the entry scripts make one GPU visible per process."""
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group("nccl")
        return dist.get_rank(), dist.get_world_size(), True
    return 0, 1, False


def cleanup_distributed(distributed: bool):
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


def warmup_stable_decay(step: int, warmup: int, decay_start: int, decay_steps: int, min_ratio: float) -> float:
    """Learning-rate factor: linear warmup, constant, then linear decay to min_ratio over decay_steps."""
    warm = min(1.0, (step + 1) / warmup)
    t = min(1.0, max(0, step - decay_start) / max(1, decay_steps))
    return warm * (1 - (1 - min_ratio) * t)


def warmup_cosine(step: int, warmup: int, total: int) -> float:
    """Learning-rate factor: linear warmup times a cosine decay to zero over all steps."""
    return min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(step, total) / total))


def decay_groups(module: torch.nn.Module, weight_decay: float):
    """AdamW groups without weight decay on 1-D parameters, the query bank and the mask token."""
    def decayed(name, p):
        return p.dim() >= 2 and "query_bank" not in name and "mask_token" not in name

    named = list(module.named_parameters())
    return [{"params": [p for n, p in named if decayed(n, p)], "weight_decay": weight_decay},
            {"params": [p for n, p in named if not decayed(n, p)], "weight_decay": 0.0}]


@torch.no_grad()
def ema_update(ema_params, params, step: int, max_decay: float):
    """Exponential moving average with decay min(max_decay, (1 + step) / (10 + step))."""
    decay = min(max_decay, (1 + step) / (10 + step))
    torch._foreach_lerp_(ema_params, params, 1 - decay)


def save_atomic(obj, path: str):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


class JsonlLogger:
    """Print and append json lines on rank 0."""

    def __init__(self, path: str, rank: int):
        self.path, self.rank, self.t0 = path, rank, time.time()

    def __call__(self, **entry):
        if self.rank:
            return
        entry["sec"] = round(time.time() - self.t0, 1)
        line = json.dumps(entry)
        print(line, flush=True)
        with open(self.path, "a") as f:
            f.write(line + "\n")


def all_reduce_mean(tensor: torch.Tensor, world: int, distributed: bool) -> torch.Tensor:
    if distributed:
        dist.all_reduce(tensor)
        tensor /= world
    return tensor
