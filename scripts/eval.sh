#!/usr/bin/env bash
# Evaluate VCompactor with lmms-eval (Sec. A.5 of the supplement).
#
#   MODEL=<VLM dir> COMPACTOR=<VCompactor dir> bash scripts/eval.sh
#
# Environment variables:
#   MODEL            local LLaVA-OneVision-7B, LLaVA-Video-7B, Qwen3.6-35B-A3B or Qwen3.8-27B checkpoint directory
#   COMPACTOR        VCompactor directory (config.json + model.safetensors)
#   TASKS            default: mvbench,egoschema,longvideobench_val_v,videomme; images (LLaVA): mme,pope_llava
#   FRAMES           default: 32 for LLaVA-OneVision, 64 for LLaVA-Video and Qwen
#   TOKENS_PER_STEP  compact tokens per frame / image crop / Qwen temporal patch (default: all of the compactor's)
#   ANSWER_LETTERS   Qwen only: restrict the first generated token, e.g. ABCDE (the paper's Qwen3.8 protocol)
#   NUM_GPUS         default: 8
#   OUTPUT           default: results/<compactor name>
#   LIMIT            optional, samples per task (smoke tests)
set -euo pipefail

: "${MODEL:?set MODEL to the VLM checkpoint directory}"
: "${COMPACTOR:?set COMPACTOR to the VCompactor directory}"
TASKS=${TASKS:-mvbench,egoschema,longvideobench_val_v,videomme}
NUM_GPUS=${NUM_GPUS:-8}
TOKENS_PER_STEP=${TOKENS_PER_STEP:-0}
SUFFIX=""
[ "$TOKENS_PER_STEP" != 0 ] && SUFFIX="_k$TOKENS_PER_STEP"
OUTPUT=${OUTPUT:-results/$(basename "$COMPACTOR")$SUFFIX}

MODEL_TYPE=$(python -c 'import json, sys; print(json.load(open(sys.argv[1])).get("model_type", ""))' "$MODEL/config.json")
case "$MODEL_TYPE" in
  qwen3_5|qwen3_5_moe)  # Qwen3.8-27B / Qwen3.6-35B-A3B: 64 frames at 448 x 448, thinking off
    LMMS_MODEL=vcompactor_qwen
    FRAMES=${FRAMES:-64}
    MODEL_ARGS="pretrained=$MODEL,max_num_frames=$FRAMES,frame_size=448,total_pixels=None,enable_thinking=False"
    MODEL_ARGS+=",attn_implementation=flash_attention_2"
    [ -n "${ANSWER_LETTERS:-}" ] && MODEL_ARGS+=",answer_letters=$ANSWER_LETTERS" ;;
  *)
    LMMS_MODEL=vcompactor_llava
    if grep -q '"mm_newline_position": *"grid"' "$MODEL/config.json"; then  # LLaVA-Video
      FRAMES=${FRAMES:-64}; POOL=average
    else
      FRAMES=${FRAMES:-32}; POOL=bilinear
    fi
    MODEL_ARGS="pretrained=$MODEL,model_name=llava_qwen,attn_implementation=flash_attention_2"
    MODEL_ARGS+=",max_frames_num=$FRAMES,mm_spatial_pool_mode=$POOL" ;;
esac
MODEL_ARGS+=",compactor=$COMPACTOR,tokens_per_step=$TOKENS_PER_STEP"

EXTRA=()
[ -n "${LIMIT:-}" ] && EXTRA+=(--limit "$LIMIT")
LAUNCH=(--num_processes "$NUM_GPUS" --main_process_port "${MASTER_PORT:-29500}" --mixed_precision no)
[ "$NUM_GPUS" -gt 1 ] && LAUNCH+=(--multi_gpu)

mkdir -p "$OUTPUT"
python -m accelerate.commands.launch "${LAUNCH[@]}" -m vcompactor.eval.run \
  --model "$LMMS_MODEL" --model_args "$MODEL_ARGS" --tasks "$TASKS" --batch_size 1 \
  --output_path "$OUTPUT" --log_samples ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$OUTPUT/console.txt"
