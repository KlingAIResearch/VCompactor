"""Video decoding and frame sampling."""
import json
import random

import numpy as np
import torch


def read_list(path: str):
    """Video paths from a jsonl file with a 'video' field per line, or from a text file with one path per line."""
    lines = [l.strip() for l in open(path) if l.strip()]
    return [json.loads(l)["video"] if l.startswith("{") else l for l in lines]


def frame_indices(n_total: int, n: int, jitter: bool = False):
    """n uniformly spaced frame indices, or with jitter one random frame per uniform segment (training)."""
    if not jitter:
        return np.linspace(0, n_total - 1, n, dtype=int)
    edges = np.linspace(0, n_total, n + 1)
    return np.array([min(n_total - 1, int(random.uniform(a, b))) for a, b in zip(edges[:-1], edges[1:])])


def load_frames(path: str, n: int, jitter: bool = False):
    """[n, H, W, 3] uint8 frames of a video."""
    from decord import VideoReader, cpu

    vr = VideoReader(path, ctx=cpu(0), num_threads=1)
    return vr.get_batch(frame_indices(len(vr), n, jitter)).asnumpy()


class VideoDataset(torch.utils.data.Dataset):
    """Preprocessed pixels [F, 3, H, W] (bf16) per video; unreadable videos return None and are dropped."""

    def __init__(self, paths, image_processor, frames: int, jitter: bool):
        self.paths, self.image_processor, self.frames, self.jitter = paths, image_processor, frames, jitter

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            frames = load_frames(self.paths[i], self.frames, self.jitter)
            return self.image_processor.preprocess(frames, return_tensors="pt")["pixel_values"].to(torch.bfloat16)
        except Exception:
            return None


def collate(items):
    items = [x for x in items if x is not None]
    return torch.stack(items) if items else None
