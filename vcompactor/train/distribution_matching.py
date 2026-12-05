"""Output-distribution matching for LLaVA (Sec. 3.3, Eq. S3, Table S2).

The temporary KV head is discarded; the visual token head (zero-initialized) maps the encoder's query representations
to compact tokens that enter the frozen VLM through its native input-embedding path. For each training video, the
teacher (the same frozen VLM on the uncompressed vision tokens) has answered four generic questions and two dataset
questions (scripts/build_answer_cache.py). Every step samples one video per GPU and up to six of its question-answer
pairs; the loss is L_KL (full-vocabulary KL on the teacher-forced answers) + L_rec (the reconstruction decoder reads
the encoder's query representations directly).

Matryoshka (--matryoshka-budgets 1,2,4,10,20): the encoder always produces tokens_per_step tokens per step, and every
step samples how many of them (the leading ones of each step) the VLM reads.

Outputs: <out>/compactor_step*/ (config.json + model.safetensors, loadable with VCompactor.from_pretrained).
"""
import argparse
import json
import os
import random

import torch
import torch.distributed as dist

from vcompactor.data.answer_cache import load_answer_cache
from vcompactor.data.video import load_frames
from vcompactor.losses.kl import AnswerExample, kl_loss, teacher_logprobs
from vcompactor.losses.reconstruction import reconstruction_loss
from vcompactor.models.compactor import DistributionMatchingModel, VCompactor
from vcompactor.models.config import VCompactorConfig
from vcompactor.models.decoder import DoubleStreamDecoder
from vcompactor.train.common import (JsonlLogger, all_reduce_mean, cleanup_distributed, init_distributed, parse_args,
                                     save_atomic, warmup_cosine)
from vcompactor.vlm.kv_cache import block_from_tokens, block_from_vlm
from vcompactor.vlm.llava import load_llava, pooled_side, prefix_embeds, suffix_embeds, vision_tokens, visual_input


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="local LLaVA-OneVision / LLaVA-Video checkpoint directory")
    ap.add_argument("--answer-cache", help="answer cache directory (or comma-separated directories)")
    ap.add_argument("--init", help="alignment (or reconstruction) checkpoint: encoder, decoder, feature statistics")
    ap.add_argument("--out", help="output directory")
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--matryoshka-budgets", default="", help="comma-separated tokens per step sampled every step")
    ap.add_argument("--qa-per-video", type=int, default=6, help="question-answer pairs per video and step")
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--recon-weight", type=float, default=1.0)
    ap.add_argument("--cos-weight", type=float, default=1.0, help="cosine term inside the reconstruction loss")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main(argv=None):
    args = parse_args(build_parser(), argv, required=("model", "answer_cache", "init", "out"))
    budgets = sorted({int(x) for x in str(args.matryoshka_budgets).split(",") if x})
    rank, world, distributed = init_distributed()
    rng = random.Random(args.seed + rank)
    torch.manual_seed(args.seed)
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)

    tokenizer, vlm, image_processor = load_llava(args.model)
    device = vlm.device
    lm = vlm.get_model()
    dtype = lm.embed_tokens.weight.dtype
    with torch.no_grad():
        prefix = prefix_embeds(vlm, tokenizer)
        newline = lm.image_newline.to(dtype)

    source = torch.load(args.init, map_location="cpu", mmap=True)
    if source.get("arch") not in ("vcompactor_alignment", "vcompactor_reconstruction"):
        raise ValueError("--init needs an alignment or reconstruction checkpoint")
    cfg = VCompactorConfig.from_dict(source["config"])
    cfg.gradient_checkpointing = args.gradient_checkpointing
    if cfg.grid != pooled_side(vlm) or cfg.vision_dim != vlm.config.hidden_size:
        raise ValueError("the initial checkpoint was trained on another backbone")
    if budgets and not all(0 < b <= cfg.tokens_per_step for b in budgets):
        raise ValueError(f"Matryoshka budgets must be in [1, {cfg.tokens_per_step}]")
    compactor = VCompactor(cfg)
    compactor.load_encoder(source)
    decoder = DoubleStreamDecoder(cfg)
    decoder.load_state_dict({k[len("decoder."):]: v for k, v in source["model"].items() if k.startswith("decoder.")})
    del source
    trainable = DistributionMatchingModel(compactor, decoder).to(device).train()

    records = load_answer_cache(args.answer_cache)
    videos = sorted(records)
    if rank == 0:
        print(f"{len(videos)} training videos, world size {world}, Matryoshka budgets {budgets or 'off'}", flush=True)
        with open(os.path.join(args.out, "config.json"), "w") as f:
            json.dump({**vars(args), "compactor": cfg.to_dict(), "num_videos": len(videos)}, f, indent=2)

    if distributed:
        for tensor in list(trainable.parameters()) + list(trainable.buffers()):
            dist.broadcast(tensor.data, 0)
        trainable_ddp = torch.nn.parallel.DistributedDataParallel(trainable)
    else:
        trainable_ddp = trainable
    params = [p for p in trainable.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_cosine(s, args.warmup, args.steps))
    start_step = 0
    latest = os.path.join(args.out, "latest.pt")
    if os.path.exists(latest):  # every rank loads the same state, so the replicas stay identical
        state = torch.load(latest, map_location="cpu")
        trainable.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        start_step = state["step"]
        del state
        if rank == 0:
            print(f"resumed from {latest} at step {start_step}", flush=True)
    log = JsonlLogger(os.path.join(args.out, "train_log.jsonl"), rank)

    def examples_for(pairs):
        examples = []
        with torch.no_grad():
            for question, answer in pairs:
                suffix = suffix_embeds(vlm, tokenizer, question)
                answer_ids = torch.tensor(answer, device=device)
                examples.append(AnswerExample(torch.cat([suffix, lm.embed_tokens(answer_ids)[None]], dim=1),
                                              answer_ids, suffix.shape[1]))
        return examples

    running = torch.zeros(3, device=device)  # loss, kl, recon
    for step in range(start_step + 1, args.steps + 1):
        video = rng.choice(videos)
        budget = rng.choice(budgets) if budgets else None
        pairs = rng.sample(records[video], min(args.qa_per_video, len(records[video])))
        pixels = image_processor.preprocess(load_frames(video, args.frames), return_tensors="pt")["pixel_values"]
        with torch.no_grad():
            x = vision_tokens(vlm, pixels.to(device, dtype)[None])  # [1, N, d]
            teacher = block_from_vlm(vlm, prefix, visual_input(vlm, x, newline))
            examples = examples_for(pairs)
            targets = teacher_logprobs(vlm, prefix, teacher, examples)
        tokens, recon = trainable_ddp(x.float())
        tokens = compactor.select_budget(tokens, budget)
        block = block_from_tokens(vlm, prefix, torch.cat([tokens.to(dtype), newline.expand(1, 1, -1)], dim=1))
        kl = kl_loss(vlm, prefix, block, examples, targets)
        rec = reconstruction_loss(recon[0], compactor.standardize(x[0]), args.cos_weight)[0]
        loss = args.kl_weight * kl + args.recon_weight * rec
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        running += torch.stack([loss.detach(), kl.detach(), rec.detach()])
        if step % args.log_every == 0:
            values = (all_reduce_mean(running, world, distributed) / args.log_every).tolist()
            entry = {"step": step, **{k: round(v, 4) for k, v in zip(["loss", "kl", "recon"], values)},
                     "lr": sched.get_last_lr()[0]}
            if budgets:
                entry["last_tokens_per_step"] = budget
            log(**entry)
            running.zero_()
        if rank == 0 and (step % args.save_every == 0 or step == args.steps):
            save_atomic({"model": trainable.state_dict(), "optimizer": opt.state_dict(),
                         "scheduler": sched.state_dict(), "step": step}, latest)
            compactor.save_pretrained(os.path.join(args.out, f"compactor_step{step}"))
    cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
