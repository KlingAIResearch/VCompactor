#!/usr/bin/env python
"""Output-distribution matching for LLaVA (see vcompactor/train/distribution_matching.py). One process per GPU, e.g.
torchrun --nnodes 4 --nproc_per_node 8 ... scripts/train_distribution_matching.py \
    --config configs/llava_onevision_7b/distribution_matching.yaml --model <dir> \
    --answer-cache <cache dir> --init <alignment_step12000.pt> --out <out>
"""
from vcompactor.launch import one_gpu_per_process

one_gpu_per_process()

from vcompactor.train.distribution_matching import main  # noqa: E402

if __name__ == "__main__":
    main()
