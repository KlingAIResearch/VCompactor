#!/usr/bin/env python
"""Answer a question about a video with a frozen VLM reading VCompactor's compact tokens.

The backbone is read from the checkpoint's config.json: LLaVA-OneVision-7B / LLaVA-Video-7B (requirements.txt) or
Qwen3.6-35B-A3B / Qwen3.8-27B (requirements-qwen.txt).

Usage: python scripts/infer.py --model <VLM dir> --compactor <VCompactor dir> --video demo.mp4 \
           --question "What is the person doing?" [--tokens-per-step 1] [--uncompressed]
"""
import argparse
import json
import os

import torch


def is_qwen(model_dir: str) -> bool:
    with open(os.path.join(model_dir, "config.json")) as f:
        return json.load(f).get("model_type") in ("qwen3_5", "qwen3_5_moe")


@torch.no_grad()
def answer_llava(args):
    from vcompactor.data.video import load_frames
    from vcompactor.models.compactor import VCompactor
    from vcompactor.vlm.kv_cache import block_from_vlm, eos_ids, generate_with_block
    from vcompactor.vlm.llava import (has_row_newlines, load_llava, prefix_embeds, suffix_embeds, vision_tokens,
                                      visual_input)

    tokenizer, model, image_processor = load_llava(args.model)
    frames = args.frames or (64 if has_row_newlines(model) else 32)
    pixels = image_processor.preprocess(load_frames(args.video, frames), return_tensors="pt")["pixel_values"]
    x = vision_tokens(model, pixels.to(model.device, torch.bfloat16)[None])  # [1, frames * grid^2, d]
    prefix = prefix_embeds(model, tokenizer)
    newline = model.get_model().image_newline.to(prefix.dtype)
    if args.uncompressed:
        visual = visual_input(model, x, newline)
    else:
        compactor = VCompactor.from_pretrained(args.compactor, device=model.device)
        tokens = compactor.select_budget(compactor(x.float()), args.tokens_per_step or None)
        visual = torch.cat([tokens.to(prefix.dtype), newline.expand(1, 1, -1)], dim=1)
    block = block_from_vlm(model, prefix, visual)
    penalty = model.generation_config.repetition_penalty or 1.0
    ids = generate_with_block(model, prefix, block, suffix_embeds(model, tokenizer, args.question),
                              args.max_new_tokens, eos_ids(model, tokenizer), penalty)
    return x.shape[1], visual.shape[1], tokenizer.decode(ids[0], skip_special_tokens=True)


@torch.no_grad()
def answer_qwen(args):
    from vcompactor.models.compactor import VCompactor
    from vcompactor.vlm.qwen import chat_inputs, compact_inputs, fetch_frames, load_qwen, vision_tokens

    processor, model = load_qwen(args.model)
    frames, metadata = fetch_frames(args.video, args.frames or 64)
    inputs = chat_inputs(processor, frames, metadata, args.question).to(model.device)
    greedy = {"max_new_tokens": args.max_new_tokens, "do_sample": False, "temperature": None, "top_p": None}
    x, _ = vision_tokens(model, inputs["pixel_values_videos"], inputs["video_grid_thw"])
    if args.uncompressed:
        out, visual = model.generate(**inputs, **greedy), x.shape[1]
        prompt_len = inputs["input_ids"].shape[1]
    else:
        compactor = VCompactor.from_pretrained(args.compactor, device=model.device)
        k = args.tokens_per_step or compactor.cfg.tokens_per_step
        tokens = compactor.select_budget(compactor(x.float()), k)[0]
        compact = compact_inputs(model, inputs["input_ids"], inputs["mm_token_type_ids"], inputs["video_grid_thw"],
                                 tokens, k)
        out, visual = model.generate(**compact, **greedy), tokens.shape[0]
        prompt_len = compact["input_ids"].shape[1]
    return x.shape[1], visual, processor.batch_decode(out[:, prompt_len:], skip_special_tokens=True)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="local VLM checkpoint directory")
    ap.add_argument("--compactor", help="VCompactor directory (config.json + model.safetensors)")
    ap.add_argument("--video", required=True)
    ap.add_argument("--question", required=True)
    ap.add_argument("--frames", type=int, help="default: 32 (LLaVA-OneVision) or 64 (LLaVA-Video, Qwen)")
    ap.add_argument("--tokens-per-step", type=int, default=0, help="Matryoshka budget (default: all)")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--uncompressed", action="store_true", help="answer from all vision tokens instead")
    args = ap.parse_args()
    if not args.uncompressed and not args.compactor:
        ap.error("--compactor is required unless --uncompressed")
    n_vision, n_visual, answer = (answer_qwen if is_qwen(args.model) else answer_llava)(args)
    print(f"[{n_vision} vision tokens -> {n_visual} visual tokens in the VLM input]")
    print(answer.strip())


if __name__ == "__main__":
    main()
