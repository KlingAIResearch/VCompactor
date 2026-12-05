"""Intermediate alignment for LLaVA (Sec. 3.3 "Frozen-VLM alignment", Fig. S2, Table S2).

A temporary KV head maps the encoder's query representations to compact keys, values and logit biases for the target
layers (8-19 on LLaVA-7B). At every target layer, 1,024 reference queries sampled from the teacher's visual-token
positions read the entire uncompressed and compressed visual blocks; L_align matches their readouts and log-masses.
Reconstruction passes through the KV codes and their reverse projection, so the KV representation must retain
reconstructible content: L = L_rec + 0.2 L_align. No question-answer pairs are needed.

Initialization: --init (a reconstruction checkpoint: encoder, decoder, feature statistics), or --init-alignment (an
aligned checkpoint of a lower budget: its query bank is repeated to --tokens-per-step tokens per step, plus a little
noise). The VLM's pre-RoPE K / V statistics are read from --kv-stats (written by rank 0 on first use).

Outputs: <out>/alignment_step*.pt (EMA weights, loadable by output-distribution matching).
"""
import argparse
import copy
import json
import os
import random

import torch
import torch.distributed as dist

from vcompactor.data.video import VideoDataset, collate, read_list
from vcompactor.losses.alignment import kv_alignment_loss
from vcompactor.losses.reconstruction import reconstruction_loss
from vcompactor.models.compactor import AlignmentModel
from vcompactor.models.config import VCompactorConfig
from vcompactor.models.heads import KVHeadConfig
from vcompactor.train.common import (JsonlLogger, all_reduce_mean, cleanup_distributed, decay_groups, ema_update,
                                     init_distributed, parse_args, save_atomic, warmup_stable_decay)
from vcompactor.train.reconstruction import validate
from vcompactor.vlm.kv_cache import KVBlock, QueryCapture, block_from_tokens, kv_head_block, pre_rope_kv_stats
from vcompactor.vlm.llava import (has_row_newlines, load_llava, pooled_side, prefix_embeds, row_content_index,
                                  vision_tokens, visual_input)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="local LLaVA-OneVision / LLaVA-Video checkpoint directory")
    ap.add_argument("--videos", help="training list")
    ap.add_argument("--val", help="held-out list (excluded from training)")
    ap.add_argument("--out", help="output directory")
    ap.add_argument("--init", help="reconstruction checkpoint (reconstruction_step*.pt)")
    ap.add_argument("--init-alignment", help="aligned checkpoint of a lower budget whose query bank is expanded")
    ap.add_argument("--kv-stats", help="pre-RoPE K / V statistics of the target layers (written if missing)")
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--tokens-per-step", type=int, default=None, help="default: the initial checkpoint's")
    ap.add_argument("--temporal-groups", type=int, default=None, help="default: the initial checkpoint's")
    ap.add_argument("--layers", default="8:20", help="target layers a:b")
    ap.add_argument("--no-beta", action="store_true", help="no logit bias on the compact keys")
    ap.add_argument("--align-weight", type=float, default=0.2)
    ap.add_argument("--mass-weight", type=float, default=1.0)
    ap.add_argument("--queries", type=int, default=1024, help="reference queries per input")
    ap.add_argument("--cos-weight", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=4, help="videos per GPU per step")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--decay-steps", type=int, default=2000)
    ap.add_argument("--min-lr-ratio", type=float, default=0.02)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--stats-videos", type=int, default=8)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--keep-every", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    return ap


class AlignmentTrainer(torch.nn.Module):
    """What DDP wraps: KV codes and the reconstruction made from them."""

    def __init__(self, model: AlignmentModel):
        super().__init__()
        self.model = model

    def forward(self, x):
        codes, n_steps = self.model.kv_codes(x)
        return codes, self.model.reconstruct(codes, n_steps)


def expand_query_bank(state: dict, old_cfg: VCompactorConfig, cfg: VCompactorConfig) -> dict:
    """Repeat the query bank of an aligned checkpoint to cfg.tokens_per_step tokens per step (plus noise when the
    budget changes)."""
    state = dict(state)
    old = state.pop("encoder.query_bank")
    if old_cfg.subtokens_per_token != cfg.subtokens_per_token:
        raise ValueError("query bank expansion needs the same number of sub-tokens")
    k_old = old_cfg.tokens_per_step
    bank = old.view(k_old, cfg.subtokens_per_token, -1)[torch.arange(cfg.tokens_per_step) % k_old]
    bank = bank.reshape(-1, old.shape[-1])
    if cfg.tokens_per_step != k_old:
        bank = bank + 0.01 * old.std() * torch.randn_like(bank)
    state["encoder.query_bank"] = bank
    return state


@torch.no_grad()
def uncompressed_pass(vlm, capture: QueryCapture, prefix, tokens):
    """Run the frozen VLM on [prefix | uncompressed visual input] (a batch); returns its visual block and the captured
    queries of every layer ([B, H, prefix + span, d])."""
    with capture.capture() as queries:
        block = block_from_tokens(vlm, prefix.expand(tokens.shape[0], -1, -1), tokens)
    return block, dict(queries)


def main(argv=None):
    args = parse_args(build_parser(), argv, required=("model", "videos", "val", "out", "kv_stats"))
    if bool(args.init) == bool(args.init_alignment):
        raise SystemExit("give exactly one of --init and --init-alignment")
    rank, world, distributed = init_distributed()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)

    tokenizer, vlm, image_processor = load_llava(args.model)
    capture = QueryCapture(vlm)
    device = vlm.device
    side, row_newlines = pooled_side(vlm), has_row_newlines(vlm)
    scaling = vlm.get_model().layers[0].self_attn.scaling
    with torch.no_grad():
        prefix = prefix_embeds(vlm, tokenizer)
        newline = vlm.get_model().image_newline.to(prefix.dtype)

    source = torch.load(args.init or args.init_alignment, map_location="cpu", mmap=True)
    cfg = VCompactorConfig.from_dict(source["config"])
    old_cfg = VCompactorConfig.from_dict(source["config"])
    if args.tokens_per_step is not None:
        cfg.tokens_per_step = args.tokens_per_step
    if args.temporal_groups is not None:
        cfg.temporal_groups = args.temporal_groups
    cfg.gradient_checkpointing = args.gradient_checkpointing
    if cfg.grid != side or cfg.vision_dim != vlm.config.hidden_size:
        raise ValueError("the initial checkpoint was trained on another backbone")
    start, end = (int(x) for x in args.layers.split(":"))
    kv_cfg = KVHeadConfig(target_layers=list(range(start, end)), num_layers=vlm.config.num_hidden_layers,
                          num_kv_heads=vlm.config.num_key_value_heads,
                          kv_head_dim=vlm.config.hidden_size // vlm.config.num_attention_heads,
                          use_beta=not args.no_beta, step_span=side * (side + 1) if row_newlines else side * side)
    model = AlignmentModel(cfg, kv_cfg).to(device)
    if args.init:
        if cfg.tokens_per_step != old_cfg.tokens_per_step or cfg.temporal_groups != old_cfg.temporal_groups:
            raise ValueError("--init keeps the reconstruction checkpoint's budget; use --init-alignment to expand")
        model.load_autoencoder(source)
    else:
        if source.get("arch") != "vcompactor_alignment":
            raise ValueError("--init-alignment needs an aligned checkpoint")
        missing, unexpected = model.load_state_dict(expand_query_bank(source["model"], old_cfg, cfg), strict=False)
        if missing or unexpected:
            raise ValueError(f"incompatible aligned checkpoint: missing {missing}, unexpected {unexpected}")
    del source

    val_paths = read_list(args.val)
    held_out = set(val_paths)
    paths = [p for p in read_list(args.videos) if p not in held_out]
    random.Random(args.seed).shuffle(paths)

    def frame_and_input_tokens(pixels):
        """-> frame tokens [B, N, d] and the VLM's own input layout for them."""
        x = vision_tokens(vlm, pixels.to(device, torch.bfloat16))
        return x, visual_input(vlm, x, newline)

    if rank == 0 and not os.path.exists(args.kv_stats):
        blocks = []
        loader = torch.utils.data.DataLoader(VideoDataset(paths[: 2 * args.stats_videos], image_processor,
                                                          args.frames, False), batch_size=1, num_workers=4,
                                             collate_fn=collate)
        for pixels in loader:
            if pixels is None:
                continue
            _, tokens = frame_and_input_tokens(pixels)
            block, _ = uncompressed_pass(vlm, capture, prefix, tokens)
            blocks.append(KVBlock([k.clone() for k in block.keys], [v.clone() for v in block.values], block.span))
            if len(blocks) >= args.stats_videos:
                break
        keep = row_content_index(blocks[0].span // kv_cfg.step_span, side, device) if row_newlines else None
        k_mean, k_std, v_mean, v_std = pre_rope_kv_stats(vlm, blocks, prefix.shape[1], kv_cfg.target_layers, keep)
        save_atomic({"k_mean": k_mean.cpu(), "k_std": k_std.cpu(), "v_mean": v_mean.cpu(), "v_std": v_std.cpu(),
                     "layers": kv_cfg.target_layers}, args.kv_stats)
        del blocks
    if distributed:
        dist.barrier()
    kv_stats = torch.load(args.kv_stats, map_location="cpu")
    if kv_stats["layers"] != kv_cfg.target_layers:
        raise ValueError("--kv-stats were computed for other layers")
    model.kv_head.set_kv_stats(*(kv_stats[k].to(device) for k in ("k_mean", "k_std", "v_mean", "v_std")))
    torch.manual_seed(args.seed + 1 + rank)
    random.seed(args.seed + 1 + rank)

    loader = torch.utils.data.DataLoader(
        VideoDataset(paths[rank::world], image_processor, args.frames, True), batch_size=args.batch, shuffle=True,
        num_workers=args.workers, persistent_workers=True, prefetch_factor=2, collate_fn=collate, drop_last=True)
    val_loader = torch.utils.data.DataLoader(
        VideoDataset(val_paths[rank::world], image_processor, args.frames, False), batch_size=4, shuffle=False,
        num_workers=2, persistent_workers=True, collate_fn=collate)
    n_params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(f"{len(paths)} training / {len(val_paths)} held-out videos, world size {world}, "
              f"{n_params / 1e6:.0f}M parameters, alignment weight {args.align_weight}", flush=True)
        with open(os.path.join(args.out, "config.json"), "w") as f:
            json.dump({**vars(args), "compactor": cfg.to_dict(), "kv_head": kv_cfg.to_dict(), "params": n_params},
                      f, indent=2)

    opt = torch.optim.AdamW(decay_groups(model, args.weight_decay), lr=args.lr, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_stable_decay(
        s, args.warmup, args.steps - args.decay_steps, args.decay_steps, args.min_lr_ratio))
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    step = 0
    latest = os.path.join(args.out, "latest.pt")
    if os.path.exists(latest):
        state = torch.load(latest, map_location="cpu")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        step = state["step"]
        del state
        if rank == 0:
            print(f"resumed from {latest} at step {step}", flush=True)
    trainer = AlignmentTrainer(model)
    trainer_ddp = torch.nn.parallel.DistributedDataParallel(trainer) if distributed else trainer
    params, ema_params = list(model.parameters()), list(ema.parameters())
    log = JsonlLogger(os.path.join(args.out, "train_log.jsonl"), rank)
    val_logger = JsonlLogger(os.path.join(args.out, "val_log.jsonl"), rank)
    prefix_len = prefix.shape[1]

    running = torch.zeros(6, device=device)  # loss, mse, cos, align, readout error, log-mass error
    while step < args.steps:
        for pixels in loader:
            if pixels is None:
                continue
            step += 1
            x, tokens = frame_and_input_tokens(pixels)
            n_steps = x.shape[1] // cfg.tokens_per_frame
            if args.align_weight:
                teacher, queries = uncompressed_pass(vlm, capture, prefix, tokens)
            codes, recon = trainer_ddp(x.float())
            rec, mse, cos = reconstruction_loss(recon.flatten(0, 1), model.standardize(x).flatten(0, 1),
                                                args.cos_weight)
            zero = rec.new_zeros(())
            align, readout, mass = zero, zero, zero
            if args.align_weight:
                rows = torch.randperm(x.shape[1], device=device)[: args.queries]
                if row_newlines:  # frame-token rows -> their positions among the row newlines
                    rows = row_content_index(n_steps, side, device)[rows]
                positions = model.kv_head.token_positions(n_steps, prefix_len).to(device)
                parts = []
                for b in range(x.shape[0]):
                    keys, values, beta = model.kv_head.kv(codes[b])
                    student = kv_head_block(vlm, keys, values, positions, kv_cfg.num_layers, kv_cfg.target_layers,
                                            torch.float32)
                    parts.append(kv_alignment_loss(student, beta if kv_cfg.use_beta else None, teacher, queries, b,
                                                   rows, prefix_len, kv_cfg.target_layers, scaling,
                                                   args.mass_weight))
                align, readout, mass = (torch.stack(t).mean() for t in zip(*parts))
                del teacher, queries
            loss = rec + args.align_weight * align
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            ema_update(ema_params, params, step, args.ema_decay)
            running += torch.stack([loss.detach(), mse.detach(), cos.detach(), align.detach(), readout, mass])
            if step % args.log_every == 0:
                values = (all_reduce_mean(running, world, distributed) / args.log_every).tolist()
                names = ["loss", "mse", "cos", "align", "readout_err", "log_mass_err"]
                log(step=step, **{k: round(v, 4) for k, v in zip(names, values)}, lr=sched.get_last_lr()[0])
                running.zero_()
            if step % args.val_every == 0 or step == args.steps:
                v_mse, v_cos, v_raw = validate(ema, vlm, val_loader, distributed)
                val_logger(step=step, val_mse=round(v_mse, 4), val_cos=round(v_cos, 4), val_raw_cos=round(v_raw, 4))
            if rank == 0 and (step % args.save_every == 0 or step == args.steps):
                save_atomic({"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": opt.state_dict(),
                             "scheduler": sched.state_dict(), "step": step}, latest)
                save_atomic({"arch": "vcompactor_alignment", "config": cfg.to_dict(), "kv_head": kv_cfg.to_dict(),
                             "model": ema.state_dict(), "step": step},
                            os.path.join(args.out, f"alignment_step{step}.pt"))
                previous = os.path.join(args.out, f"alignment_step{step - args.save_every}.pt")
                if step - args.save_every > 0 and (step - args.save_every) % args.keep_every and os.path.exists(previous):
                    os.remove(previous)
            if step >= args.steps:
                break
    cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
