#!/usr/bin/env python
"""Download and prepare the under-30-second YouTube subset of LLaVA-Video-178K (Sec. A.4 of the supplement).

Writes <root>/train.jsonl and <root>/val.jsonl, one line per video: {"video": path, "questions": [...]}. Videos whose
YouTube id appears in Video-MME are dropped; 256 videos are held out to validate reconstruction and alignment.

Usage: python scripts/prepare_data.py --root data/llava_video_178k [--skip-download]
"""
import argparse
import os

from vcompactor.data.llava_video_178k import SUBSET, build_lists, download, extract_archives


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="output directory")
    ap.add_argument("--subset", default=SUBSET)
    ap.add_argument("--skip-download", action="store_true", help="archives already under <root>/raw/<subset>")
    ap.add_argument("--questions-per-video", type=int, default=2)
    ap.add_argument("--val-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    raw_root = os.path.join(args.root, "raw")
    raw_dir, video_dir = os.path.join(raw_root, args.subset), os.path.join(args.root, "videos", args.subset)
    if not args.skip_download:
        download(raw_root, args.subset)
    extract_archives(raw_dir, video_dir)
    build_lists(raw_dir, video_dir, os.path.join(args.root, "train.jsonl"), os.path.join(args.root, "val.jsonl"),
                questions_per_video=args.questions_per_video, val_size=args.val_size, seed=args.seed)


if __name__ == "__main__":
    main()
