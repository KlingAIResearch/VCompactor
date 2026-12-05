"""Teacher answer caches (Sec. A.4 of the supplement).

Each training video has four generic questions and two questions from its dataset annotations; all six answers are
generated greedily by the frozen VLM from the uncompressed input. Caches are jsonl shards with one line per video:
{"video": path, "prompts": [question, ...], "answers": [[token id, ...], ...]}.
"""
import glob
import json
import os

GENERIC_PROMPTS = [
    ("Describe this video in detail, in temporal order.", 320),
    ("List the people, animals and objects in the video and what each of them does.", 192),
    ("What happens at the beginning, in the middle and at the end of the video?", 192),
    ("Describe how the people or animals in the video interact with each other or with objects, and why.", 192),
]
DATASET_QUESTION_MAX_TOKENS = 128


def video_prompts(questions):
    """(question, answer length cap) pairs of one video: the generic prompts, then its dataset questions."""
    return list(GENERIC_PROMPTS) + [(q, DATASET_QUESTION_MAX_TOKENS) for q in questions]


def load_answer_cache(directories: str):
    """{video: [(question, answer token ids), ...]} from one or more cache directories (comma-separated)."""
    records = {}
    paths = [p for d in directories.split(",") for p in sorted(glob.glob(os.path.join(d, "shard*.jsonl")))]
    for path in paths:
        for line in open(path):
            record = json.loads(line)
            pairs = list(zip(record["prompts"], record["answers"]))
            if pairs:
                records[record["video"]] = pairs
    if not records:
        raise FileNotFoundError(f"no answer cache shards (shard*.jsonl) under {directories}")
    return records
