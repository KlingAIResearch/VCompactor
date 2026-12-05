#!/usr/bin/env python
"""Teacher answer cache for output-distribution matching (Sec. A.4 of the supplement).

For every training video, the frozen VLM on the uncompressed vision tokens answers four generic questions and the
video's two dataset questions, greedily (caps 320/192/192/192 and 128 tokens, the model's repetition penalty).
Writes <out>/shard<k>.jsonl lines {"video", "prompts", "answers" (token ids, EOS included)}; resumable.

One process per GPU, e.g. torchrun --nproc_per_node 8 scripts/build_answer_cache.py --model <dir> \
    --videos data/llava_video_178k/train.jsonl --out data/answer_cache/llava_onevision_7b --limit 40000
(without torchrun: --shard k --num-shards n). LLaVA-Video-7B: --frames 64.
"""
from vcompactor.launch import one_gpu_per_process

one_gpu_per_process()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

import torch  # noqa: E402

from vcompactor.data.answer_cache import video_prompts  # noqa: E402
from vcompactor.data.video import load_frames  # noqa: E402
from vcompactor.vlm.kv_cache import block_from_vlm, eos_ids, generate_with_block  # noqa: E402
from vcompactor.vlm.llava import load_llava, prefix_embeds, suffix_embeds, vision_tokens, visual_input  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="local LLaVA-OneVision / LLaVA-Video checkpoint directory")
    ap.add_argument("--videos", required=True, help="training list from scripts/prepare_data.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N videos of the list")
    ap.add_argument("--shard", type=int, default=int(os.environ.get("RANK", 0)))
    ap.add_argument("--num-shards", type=int, default=int(os.environ.get("WORLD_SIZE", 1)))
    args = ap.parse_args()

    tokenizer, model, image_processor = load_llava(args.model)
    eos = eos_ids(model, tokenizer)
    penalty = model.generation_config.repetition_penalty or 1.0
    with torch.no_grad():
        prefix = prefix_embeds(model, tokenizer)
        newline = model.get_model().image_newline.to(prefix.dtype)

    items = [json.loads(line) for line in open(args.videos) if line.strip()]
    items = (items[: args.limit] if args.limit else items)[args.shard :: args.num_shards]
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"shard{args.shard:02d}.jsonl")
    done = {json.loads(line)["video"] for line in open(out_path)} if os.path.exists(out_path) else set()

    for item in items:
        if item["video"] in done:
            continue
        try:
            pixels = image_processor.preprocess(load_frames(item["video"], args.frames),
                                                return_tensors="pt")["pixel_values"]
        except Exception as e:  # unreadable video: skip, the trainer only sees cached videos
            print(f"[shard {args.shard}] skip {item['video']}: {e}", flush=True)
            continue
        prompts = video_prompts(item.get("questions", []))
        with torch.no_grad():
            x = vision_tokens(model, pixels.to(model.device, torch.bfloat16)[None])
            block = block_from_vlm(model, prefix, visual_input(model, x, newline))
            answers = [generate_with_block(model, prefix, block, suffix_embeds(model, tokenizer, q), cap, eos,
                                           penalty)[0].tolist() for q, cap in prompts]
        with open(out_path, "a") as f:
            f.write(json.dumps({"video": item["video"], "prompts": [q for q, _ in prompts], "answers": answers}) + "\n")


if __name__ == "__main__":
    main()
