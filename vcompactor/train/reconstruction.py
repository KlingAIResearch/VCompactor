"""Reconstruction pretraining (Sec. 3.3 "Visual content preservation", Table S2).

The double-stream encoder and the training-only decoder reconstruct the frozen VLM's standardized vision tokens from
the query representations (L_rec = MSE + cosine distance). AdamW (0.9, 0.95), warmup-stable-decay schedule and EMA
weights for the exported checkpoints. Training videos get temporal jitter (one random frame per uniform segment);
held-out videos are evaluated with the EMA weights. Resumes from <out>/latest.pt.

Outputs: <out>/reconstruction_step*.pt (EMA weights, loadable by the alignment phase).
"""
import argparse
import copy
import json
import os
import random

import torch
import torch.distributed as dist
import torch.nn.functional as F

from vcompactor.data.video import VideoDataset, collate, read_list
from vcompactor.losses.reconstruction import reconstruction_loss
from vcompactor.models.compactor import ReconstructionAutoencoder
from vcompactor.models.config import VCompactorConfig
from vcompactor.train.common import (JsonlLogger, all_reduce_mean, cleanup_distributed, decay_groups, ema_update,
                                     init_distributed, parse_args, save_atomic, warmup_cosine, warmup_stable_decay)
from vcompactor.vlm.llava import load_llava, pooled_side, vision_tokens


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="local LLaVA-OneVision / LLaVA-Video checkpoint directory")
    ap.add_argument("--videos", help="training list (jsonl with a 'video' field, or one path per line)")
    ap.add_argument("--val", help="held-out list (excluded from training)")
    ap.add_argument("--stats", help="channelwise feature statistics (feature_mean / feature_std); written if missing")
    ap.add_argument("--out", help="output directory")
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=4, help="videos per GPU per step")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--schedule", choices=["constant", "wsd", "cosine"], default="wsd")
    ap.add_argument("--decay-steps", type=int, default=2000)
    ap.add_argument("--min-lr-ratio", type=float, default=0.02)
    ap.add_argument("--until-converged", action="store_true",
                    help="wsd without a preset end: decay starts at the first validation where the held-out MSE fell "
                         "by less than --converge-tol (relative) over --converge-window steps, at --steps - "
                         "--decay-steps at the latest")
    ap.add_argument("--converge-window", type=int, default=4000)
    ap.add_argument("--converge-tol", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--width", type=int, default=2048)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--encoder-depth", type=int, default=8)
    ap.add_argument("--decoder-depth", type=int, default=8)
    ap.add_argument("--tokens-per-step", type=int, default=2, help="compact tokens per temporal step")
    ap.add_argument("--subtokens-per-token", type=int, default=4)
    ap.add_argument("--temporal-groups", type=int, default=0)
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--cos-weight", type=float, default=1.0)
    ap.add_argument("--stats-batches", type=int, default=16, help="batches per rank for missing feature statistics")
    ap.add_argument("--no-jitter", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--keep-every", type=int, default=10000, help="keep reconstruction_step*.pt at multiples of this")
    ap.add_argument("--seed", type=int, default=0)
    return ap


@torch.no_grad()
def feature_stats(model, loader, n_batches: int, distributed: bool):
    """Channelwise mean / std of the vision tokens over the first n_batches batches of every rank."""
    sums = None
    for i, pixels in enumerate(loader):
        if i >= n_batches:
            break
        if pixels is None:
            continue
        x = vision_tokens(model, pixels.to(model.device, torch.bfloat16)).float().flatten(0, 1)
        part = torch.stack([x.sum(0), (x * x).sum(0), torch.full_like(x[0], x.shape[0])])
        sums = part if sums is None else sums + part
    if distributed:
        dist.all_reduce(sums)
    mean = sums[0] / sums[2]
    return {"feature_mean": mean.cpu(),
            "feature_std": (sums[1] / sums[2] - mean * mean).clamp(min=1e-8).sqrt().cpu()}


@torch.no_grad()
def validate(ema, model, loader, distributed: bool):
    """Token-averaged standardized MSE, cosine distance (standardized) and cosine distance (raw) of the EMA model."""
    sums = torch.zeros(4, device=model.device)
    for pixels in loader:
        if pixels is None:
            continue
        x = vision_tokens(model, pixels.to(model.device, torch.bfloat16)).float()
        pred, target = ema(x), ema.standardize(x)
        sums += torch.stack([((pred - target) ** 2).mean(-1).sum(),
                             (1 - F.cosine_similarity(pred, target, dim=-1)).sum(),
                             (1 - F.cosine_similarity(ema.unstandardize(pred), x, dim=-1)).sum(),
                             torch.tensor(float(pred.shape[0] * pred.shape[1]), device=model.device)])
    if distributed:
        dist.all_reduce(sums)
    return (sums[:3] / sums[3].clamp(min=1)).tolist()


def main(argv=None):
    args = parse_args(build_parser(), argv, required=("model", "videos", "val", "stats", "out"))
    rank, world, distributed = init_distributed()
    torch.manual_seed(args.seed)  # identical initialization on every rank
    torch.backends.cuda.matmul.allow_tf32 = True
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)

    _, vlm, image_processor = load_llava(args.model)
    device = vlm.device
    cfg = VCompactorConfig(vision_dim=vlm.config.hidden_size, grid=pooled_side(vlm), width=args.width,
                           head_dim=args.head_dim, rope_time=args.head_dim // 2, rope_space=args.head_dim // 4,
                           encoder_depth=args.encoder_depth, decoder_depth=args.decoder_depth,
                           tokens_per_step=args.tokens_per_step, subtokens_per_token=args.subtokens_per_token,
                           temporal_groups=args.temporal_groups, gradient_checkpointing=args.gradient_checkpointing)
    model = ReconstructionAutoencoder(cfg).to(device)
    torch.manual_seed(args.seed + 1 + rank)  # data order and temporal jitter differ per rank
    random.seed(args.seed + 1 + rank)

    val_paths = read_list(args.val)
    held_out = set(val_paths)
    paths = [p for p in read_list(args.videos) if p not in held_out]
    random.Random(args.seed).shuffle(paths)
    loader = torch.utils.data.DataLoader(
        VideoDataset(paths[rank::world], image_processor, args.frames, not args.no_jitter), batch_size=args.batch,
        shuffle=True, num_workers=args.workers, persistent_workers=True, prefetch_factor=2, collate_fn=collate,
        drop_last=True)
    val_loader = torch.utils.data.DataLoader(
        VideoDataset(val_paths[rank::world], image_processor, args.frames, False), batch_size=4, shuffle=False,
        num_workers=2, persistent_workers=True, collate_fn=collate)
    if not os.path.exists(args.stats):
        stats = feature_stats(vlm, loader, args.stats_batches, distributed)
        if rank == 0:
            save_atomic(stats, args.stats)
    else:
        stats = torch.load(args.stats, map_location="cpu")
    model.set_feature_stats(stats["feature_mean"], stats["feature_std"])
    n_params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(f"{len(paths)} training / {len(val_paths)} held-out videos, world size {world}, "
              f"{n_params / 1e6:.0f}M parameters", flush=True)
        with open(os.path.join(args.out, "config.json"), "w") as f:
            json.dump({**vars(args), "compactor": cfg.to_dict(), "params": n_params}, f, indent=2)

    opt = torch.optim.AdamW(decay_groups(model, args.weight_decay), lr=args.lr, betas=(0.9, 0.95))
    if args.until_converged and args.schedule != "wsd":
        raise ValueError("--until-converged requires --schedule wsd")
    run = {"decay_start": None}

    def decay_start():
        return args.steps - args.decay_steps if run["decay_start"] is None else run["decay_start"]

    def last_step():
        return min(args.steps, decay_start() + args.decay_steps)

    def lr_factor(s):
        if args.schedule == "constant":
            return min(1.0, (s + 1) / args.warmup)
        if args.schedule == "wsd":
            return warmup_stable_decay(s, args.warmup, decay_start(), args.decay_steps, args.min_lr_ratio)
        return warmup_cosine(s, args.warmup, args.steps)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    step = 0
    latest = os.path.join(args.out, "latest.pt")
    if os.path.exists(latest):
        state = torch.load(latest, map_location="cpu")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        step, run["decay_start"] = state["step"], state.get("decay_start")
        if rank == 0:
            print(f"resumed from {latest} at step {step}", flush=True)
    val_log = os.path.join(args.out, "val_log.jsonl")
    history = {}
    if os.path.exists(val_log):
        for line in open(val_log):
            entry = json.loads(line)
            history[entry["step"]] = entry["val_mse"]
            if entry.get("converged") and run["decay_start"] is None:
                run["decay_start"] = entry["step"]
    model_ddp = torch.nn.parallel.DistributedDataParallel(model) if distributed else model
    params, ema_params = list(model.parameters()), list(ema.parameters())
    log = JsonlLogger(os.path.join(args.out, "train_log.jsonl"), rank)
    val_logger = JsonlLogger(val_log, rank)

    running = torch.zeros(3, device=device)
    while step < last_step():
        for pixels in loader:
            if pixels is None:
                continue
            step += 1
            x = vision_tokens(vlm, pixels.to(device, torch.bfloat16))
            pred = model_ddp(x.float())
            loss, mse, cos = reconstruction_loss(pred.flatten(0, 1), model.standardize(x).flatten(0, 1),
                                                 args.cos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            ema_update(ema_params, params, step, args.ema_decay)
            running += torch.stack([loss.detach(), mse.detach(), cos.detach()]) / args.log_every
            if step % args.log_every == 0:
                loss_, mse_, cos_ = all_reduce_mean(running, world, distributed).tolist()
                log(step=step, loss=round(loss_, 4), mse=round(mse_, 4), cos=round(cos_, 4),
                    lr=sched.get_last_lr()[0])
                running.zero_()
            if step % args.val_every == 0 or step == last_step():
                v_mse, v_cos, v_raw = validate(ema, vlm, val_loader, distributed)
                entry = {"step": step, "val_mse": round(v_mse, 4), "val_cos": round(v_cos, 4),
                         "val_raw_cos": round(v_raw, 4)}
                history[step] = entry["val_mse"]
                past = history.get(step - args.converge_window)
                if (args.until_converged and run["decay_start"] is None and step < decay_start() and past
                        and (past - entry["val_mse"]) / past < args.converge_tol):
                    run["decay_start"] = step
                    entry.update(converged=True, decay_until=last_step())
                val_logger(**entry)
            if rank == 0 and (step % args.save_every == 0 or step == last_step()):
                save_atomic({"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": opt.state_dict(),
                             "scheduler": sched.state_dict(), "step": step, "decay_start": run["decay_start"]}, latest)
                save_atomic({"arch": "vcompactor_reconstruction", "config": cfg.to_dict(), "model": ema.state_dict(),
                             "step": step}, os.path.join(args.out, f"reconstruction_step{step}.pt"))
                previous = os.path.join(args.out, f"reconstruction_step{step - args.save_every}.pt")
                if step - args.save_every > 0 and (step - args.save_every) % args.keep_every and os.path.exists(previous):
                    os.remove(previous)
            if step >= last_step():
                break
    cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
