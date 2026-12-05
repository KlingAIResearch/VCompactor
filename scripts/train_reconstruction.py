#!/usr/bin/env python
"""Reconstruction pretraining (see vcompactor/train/reconstruction.py). One process per GPU, e.g.
torchrun --nnodes 4 --nproc_per_node 8 ... scripts/train_reconstruction.py \
    --config configs/llava_onevision_7b/reconstruction.yaml --model <dir> --videos <train.jsonl> --val <val.jsonl> \
    --stats <out>/feature_stats.pt --out <out>
"""
from vcompactor.launch import one_gpu_per_process

one_gpu_per_process()

from vcompactor.train.reconstruction import main  # noqa: E402

if __name__ == "__main__":
    main()
