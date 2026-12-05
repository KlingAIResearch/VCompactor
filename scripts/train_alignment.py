#!/usr/bin/env python
"""Intermediate alignment for LLaVA (see vcompactor/train/alignment.py). One process per GPU, e.g.
torchrun --nnodes 4 --nproc_per_node 8 ... scripts/train_alignment.py \
    --config configs/llava_onevision_7b/alignment.yaml --model <dir> --videos <train.jsonl> --val <val.jsonl> \
    --init <reconstruction_step30000.pt> --kv-stats <out>/kv_stats.pt --out <out>
"""
from vcompactor.launch import one_gpu_per_process

one_gpu_per_process()

from vcompactor.train.alignment import main  # noqa: E402

if __name__ == "__main__":
    main()
