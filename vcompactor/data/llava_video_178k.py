"""Training lists from LLaVA-Video-178K (Sec. A.4 of the supplement).

Training uses the under-30-second YouTube subset (`0_30_s_youtube_v0_1`). Each line of the training list is
{"video": path, "questions": [open-ended dataset questions]}; videos whose YouTube id appears in Video-MME are dropped.
A held-out split (256 videos by default) validates reconstruction and alignment.
"""
import glob
import json
import os
import random
import re
import tarfile

SUBSET = "0_30_s_youtube_v0_1"


def youtube_id(path: str):
    match = re.search(r"ytb_([A-Za-z0-9_-]{11})", path)
    return match.group(1) if match else None


def download(raw_dir: str, subset: str = SUBSET):
    """Archives and question-answer annotations of one LLaVA-Video-178K subset into raw_dir/subset."""
    from huggingface_hub import snapshot_download

    snapshot_download("lmms-lab/LLaVA-Video-178K", repo_type="dataset", allow_patterns=[f"{subset}/*"],
                      local_dir=raw_dir)


def extract_archives(raw_dir: str, video_dir: str):
    """Extract every downloaded *.tar.gz of a subset once (a marker file records finished archives)."""
    os.makedirs(video_dir, exist_ok=True)
    for archive in sorted(glob.glob(os.path.join(raw_dir, "*.tar.gz"))):
        marker = os.path.join(video_dir, "." + os.path.basename(archive) + ".extracted")
        if os.path.exists(marker) or os.path.exists(archive + ".aria2"):  # done before, or still downloading
            continue
        with tarfile.open(archive) as tar:
            tar.extractall(video_dir)
        open(marker, "w").close()
        print(f"extracted {os.path.basename(archive)}", flush=True)


def build_lists(raw_dir: str, video_dir: str, out: str, val_out: str, questions_per_video: int = 2,
                val_size: int = 256, seed: int = 0, exclude_videomme: bool = True):
    """Write the training list `out` and the held-out list `val_out` (excluded from training by the trainers)."""
    excluded = set()
    if exclude_videomme:
        from datasets import load_dataset

        excluded = {str(d["videoID"]) for d in load_dataset("lmms-eval/Video-MME", split="test", token=True)}
    questions = {}
    for path in glob.glob(os.path.join(raw_dir, "*oe*_qa_processed.json")):
        for entry in json.load(open(path)):
            question = entry["conversations"][0]["value"].replace("<image>", "").strip()
            questions.setdefault(entry["video"], []).append(question)

    rng = random.Random(seed)
    rows, dropped, missing = [], 0, 0
    for video in sorted(questions):
        if youtube_id(video) in excluded:
            dropped += 1
            continue
        path = os.path.join(video_dir, video)
        if not os.path.exists(path):
            missing += 1
            continue
        qs = questions[video]
        rng.shuffle(qs)
        rows.append({"video": path, "questions": qs[:questions_per_video]})
    val = set(rng.sample(range(len(rows)), min(val_size, len(rows))))
    for path, subset in ((out, [r for i, r in enumerate(rows) if i not in val]),
                         (val_out, [r for i, r in enumerate(rows) if i in val])):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            for row in subset:
                f.write(json.dumps(row) + "\n")
    print(f"{len(rows) - len(val)} training / {len(val)} held-out videos; {dropped} dropped (in Video-MME), "
          f"{missing} missing")
