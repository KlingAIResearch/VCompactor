<div align="center">

# VCompactor: Learning Compact Vision Tokens for Frozen VLMs

**[Paper](https://arxiv.org/abs/2612.09375)** | [**Checkpoints**](https://huggingface.co/dingyikang/VCompactor)

</div>

<p align="center"><img src="assets/teaser.png" width="100%"></p>

**VCompactor** learns to turn the thousands of vision tokens of a frozen VLM into a configurable handful of compact
tokens, which replace the original vision tokens in the VLM's input. The VLM itself is never fine-tuned.

- **96.4%** of the uncompressed accuracy at ~100x compression (64 tokens per video) and **94.5%** at ~200x on
  LLaVA-OneVision-7B, 4.4 and 6.2 points above SimpleCluster, the strongest baseline.
- Works across backbones: LLaVA-OneVision-7B, LLaVA-Video-7B, Qwen3.6-35B-A3B (MoE) and Qwen3.8-27B (dense).
- One Matryoshka encoder serves 32 to 640 tokens and transfers to images (POPE, MME) without image training.
- With 64 tokens, compute per video drops from 112.5 to 30.8 TFLOPs and the KV cache from 349 MiB to 9.6 MiB.

## Overview

<p align="center"><img src="assets/framework.png" width="100%"></p>

A double-stream Transformer encoder with learnable queries reads the vision tokens X, and an embedding head maps the
query features to compact tokens Z, which enter the frozen VLM through its native input interface. The frozen VLM
supervises training through three objectives:

1. **Visual content preservation** (`L_rec`): a training-only decoder reconstructs X from the query features.
2. **Frozen-VLM alignment** (`L_align`): the VLM's layer-wise attention readouts of Z match those of X (through a
   training-only KV head on LLaVA).
3. **Prediction-behavior preservation** (`L_KL`): the VLM's full-vocabulary next-token distributions with Z match
   those with X.

## Results

**LLaVA-OneVision-7B**, 6,272 vision tokens compressed to 64 (~100x):

| Method | MVBench | EgoSchema | LongVideoBench | Video-MME | Avg. |
|---|:-:|:-:|:-:|:-:|:-:|
| Vanilla (6,272 tokens) | 58.4 | 60.4 | 56.3 | 58.5 | 58.4 |
| VisionZip | 41.6 | 43.9 | 44.6 | 45.6 | 43.9 |
| EarlyTom | 43.3 | 48.1 | 45.3 | 45.9 | 45.7 |
| OTT-Vid | 48.2 | 52.2 | 46.7 | 49.3 | 49.1 |
| KiToke | 52.5 | - | 51.1 | 50.2 | - |
| SimpleCluster | 51.3 | 54.4 | 50.5 | 51.3 | 51.9 |
| TBD (LLM fine-tuned) | 47.7 | 48.9 | 46.4 | 48.4 | 47.8 |
| VisionSelector | 50.0 | 53.5 | 47.3 | 49.1 | 50.0 |
| **VCompactor** | **56.8** | **59.4** | **54.3** | **54.7** | **56.3** |

<p align="center"><img src="assets/results_llava_ov.png" width="100%"></p>

**LLaVA-Video-7B**, 10,816 vision tokens:

| Tokens | Method | MVBench | EgoSchema | LongVideoBench | Video-MME | Avg. |
|:-:|---|:-:|:-:|:-:|:-:|:-:|
| 10,816 | Vanilla | 62.0 | 57.2 | 59.7 | 64.0 | 60.7 |
| 128 | SimpleCluster | 55.1 | 45.8 | 51.6 | 55.5 | 52.0 |
| 128 | **VCompactor** | **60.3** | **55.2** | **56.6** | **60.4** | **58.1** |
| 640 | SimpleCluster | 58.9 | 50.6 | 55.5 | 59.3 | 56.1 |
| 640 | **VCompactor** | **61.7** | **56.6** | **58.7** | **63.4** | **60.1** |

**Qwen3.8-27B and Qwen3.6-35B-A3B**, average over the four benchmarks (6,272 vision tokens):

<p align="center"><img src="assets/results_qwen.png" width="65%"></p>

**Zero-shot image understanding** with the video-trained Matryoshka encoder on LLaVA-OneVision-7B (compression
relative to a pooled 14 x 14 grid per image crop):

| Method | POPE accuracy (100x / 50x / 20x / 10x) | MME perception (100x / 50x / 20x / 10x) |
|---|:-:|:-:|
| Vanilla | 89.12 | 1578.4 |
| Pooling | 67.08 / 75.96 / 82.16 / 85.21 | 523.9 / 639.1 / 877.6 / 1057.7 |
| FastV | 52.71 / 59.08 / 64.66 / 67.59 | 529.7 / 570.3 / 717.8 / 842.8 |
| VisionZip | 64.99 / 70.94 / 76.81 / 79.39 | 723.5 / 782.3 / 935.9 / 1138.8 |
| SimpleCluster | 68.02 / 75.79 / 83.68 / **86.70** | 609.2 / 830.8 / 1084.1 / 1227.4 |
| VisionSelector | 67.48 / 72.90 / 76.91 / 82.27 | 722.3 / 856.4 / 964.5 / 1149.1 |
| **VCompactor** | **81.11** / **83.89** / **85.63** / 86.12 | **1081.4** / **1140.0** / **1346.9** / **1375.3** |

## Model Zoo

| Backbone | Frames | Compact tokens | Avg. accuracy | Checkpoint |
|---|:-:|:-:|:-:|:-:|
| LLaVA-OneVision-7B | 32 | 64 | 56.3 | [llava-onevision-7b-64tok](https://huggingface.co/dingyikang/VCompactor/tree/main/llava-onevision-7b-64tok) |
| LLaVA-OneVision-7B (Matryoshka) | 32 | 32 / 64 / 128 / 320 / 640 | 54.7 / 55.8 / 57.0 / 57.4 / 57.5 | [llava-onevision-7b-matryoshka](https://huggingface.co/dingyikang/VCompactor/tree/main/llava-onevision-7b-matryoshka) |
| LLaVA-Video-7B | 64 | 128 | 58.1 | [llava-video-7b-128tok](https://huggingface.co/dingyikang/VCompactor/tree/main/llava-video-7b-128tok) |
| Qwen3.6-35B-A3B | 64 | 64 | 64.8 | [qwen3.6-35b-a3b-64tok](https://huggingface.co/dingyikang/VCompactor/tree/main/qwen3.6-35b-a3b-64tok) |
| Qwen3.8-27B | 64 | 64 | 58.7 | [qwen3.8-27b-64tok](https://huggingface.co/dingyikang/VCompactor/tree/main/qwen3.8-27b-64tok) |

Accuracy is the average over MVBench, EgoSchema, LongVideoBench and Video-MME. All checkpoints live in one Hub
repository; pass `dingyikang/VCompactor/<subfolder>` wherever a compactor is expected, and only that subfolder is
downloaded.

## Installation

LLaVA-NeXT needs Transformers 4.57 and the Qwen models need Transformers 5.19, so use one environment per backbone
family:

```bash
conda create -n vcompactor python=3.12 -y && conda activate vcompactor
# install PyTorch for your CUDA version first
pip install flash-attn==2.7.4.post1 --no-build-isolation
pip install -r requirements.txt   # LLaVA; requirements-qwen.txt for Qwen
pip install -e . --no-deps
```

Download the frozen VLMs with `huggingface-cli download <repo> --local-dir checkpoints/<name>`:
`lmms-lab/llava-onevision-qwen2-7b-ov`, `lmms-lab/LLaVA-Video-7B-Qwen2`, `Qwen/Qwen3.6-35B-A3B`, `Qwen/Qwen3.8-27B`.

## Quick Start

```bash
python scripts/infer.py --model checkpoints/llava-onevision-qwen2-7b-ov \
    --compactor dingyikang/VCompactor/llava-onevision-7b-64tok --video demo.mp4 --question "Describe this video in detail."
```

The backbone is read from the model's config. `--tokens-per-step` selects a Matryoshka budget and `--uncompressed`
answers from all vision tokens. In Python:

```python
from vcompactor import VCompactor

compactor = VCompactor.from_pretrained("dingyikang/VCompactor/llava-onevision-7b-64tok", device="cuda")
compact = compactor(vision_tokens)  # [B, frames * 196, 3584] -> [B, frames * 2, 3584]
```

## Evaluation

Evaluation runs on [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval):

```bash
# MVBench, EgoSchema (scored by the official server), LongVideoBench, Video-MME
MODEL=checkpoints/llava-onevision-qwen2-7b-ov COMPACTOR=dingyikang/VCompactor/llava-onevision-7b-64tok \
bash scripts/eval.sh

# Matryoshka budget (tokens per frame) and images: POPE with LLaVA's answer parsing, MME
MODEL=checkpoints/llava-onevision-qwen2-7b-ov COMPACTOR=dingyikang/VCompactor/llava-onevision-7b-matryoshka \
TOKENS_PER_STEP=2 TASKS=mme,pope_llava bash scripts/eval.sh

# Qwen3.8 restricts the first generated token to A-E, as in the paper
MODEL=checkpoints/Qwen3.8-27B COMPACTOR=dingyikang/VCompactor/qwen3.8-27b-64tok ANSWER_LETTERS=ABCDE \
bash scripts/eval.sh
```

## Training

Training code is released for the LLaVA backbones. `configs/` holds the paper settings (32 GPUs); the commands below
train the 64-token LLaVA-OneVision compactor.

```bash
OV=checkpoints/llava-onevision-qwen2-7b-ov
DATA=data/llava_video_178k
RUN="torchrun --nnodes 4 --nproc_per_node 8 --rdzv_backend c10d --rdzv_endpoint $MASTER_ADDR:29500"

# data: the under-30-second YouTube subset of LLaVA-Video-178K
python scripts/prepare_data.py --root $DATA

# 1) reconstruction pretraining
$RUN scripts/train_reconstruction.py --config configs/llava_onevision_7b/reconstruction.yaml --model $OV \
  --videos $DATA/train.jsonl --val $DATA/val.jsonl --stats outputs/feature_stats.pt --out outputs/reconstruction

# 2) frozen-VLM alignment
$RUN scripts/train_alignment.py --config configs/llava_onevision_7b/alignment.yaml --model $OV \
  --videos $DATA/train.jsonl --val $DATA/val.jsonl --kv-stats outputs/kv_stats.pt \
  --init outputs/reconstruction/reconstruction_step30000.pt --out outputs/alignment

# 3) teacher answers, then output-distribution matching
torchrun --nproc_per_node 8 scripts/build_answer_cache.py --model $OV --videos $DATA/train.jsonl \
  --out data/answer_cache --limit 40000
$RUN scripts/train_distribution_matching.py --config configs/llava_onevision_7b/distribution_matching.yaml \
  --model $OV --answer-cache data/answer_cache --init outputs/alignment/alignment_step12000.pt \
  --out outputs/distribution_matching
```

The compactor is exported to `outputs/distribution_matching/compactor_step5000/`. For other budgets, set
`--tokens-per-step` and start alignment from a smaller aligned model (`--init-alignment`); see the comments in
`configs/` for LLaVA-Video, the Matryoshka variant and the budgets used in the paper.

## Acknowledgements

Built on [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT), [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval)
and [LLaVA-Video-178K](https://huggingface.co/datasets/lmms-lab/LLaVA-Video-178K).

## License

Apache-2.0, see [LICENSE](LICENSE). The VLMs and datasets keep their own licenses.
