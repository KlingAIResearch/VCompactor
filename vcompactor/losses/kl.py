"""Output-distribution matching L_KL (Eq. S3).

Teacher and student are two passes of the same frozen VLM with the same question and teacher-forced answer prefix: the
teacher reads the uncompressed visual block, the student the compact one. KL(p_T || p_S) over the full vocabulary is
averaged over the answer tokens of each question-answer pair, then over the pairs.
"""
from dataclasses import dataclass
from typing import List

import torch
import torch.nn.functional as F

from vcompactor.vlm.kv_cache import KVBlock, prefill_with_block


@dataclass
class AnswerExample:
    suffix: torch.Tensor  # [1, n, d] question and assistant header, followed by the teacher's answer tokens (embeddings)
    answer_ids: torch.Tensor  # [T] teacher answer token ids (including the recorded EOS)
    prompt_len: int  # rows of `suffix` before the answer


def answer_logprobs(model, hidden, example: AnswerExample):
    """Log-probabilities [T, V] of the positions that predict the answer tokens."""
    rows = hidden[0, example.prompt_len - 1 : example.prompt_len - 1 + example.answer_ids.numel()]
    return F.log_softmax(model.lm_head(rows).float(), dim=-1)


@torch.no_grad()
def teacher_logprobs(model, prefix, block: KVBlock, examples: List[AnswerExample]):
    """Fixed teacher targets: answer log-probabilities with the uncompressed visual block (bf16 to save memory)."""
    out = []
    for example in examples:
        _, hidden, _, _ = prefill_with_block(model, prefix, block, example.suffix)
        out.append(answer_logprobs(model, hidden, example).to(torch.bfloat16))
    return out


def kl_loss(model, prefix, block: KVBlock, examples: List[AnswerExample], targets: List[torch.Tensor]):
    total = 0.0
    for example, teacher in zip(examples, targets):
        _, hidden, _, _ = prefill_with_block(model, prefix, block, example.suffix)
        student = answer_logprobs(model, hidden, example)
        teacher = teacher.float()
        total = total + (teacher.exp() * (teacher - student)).sum(-1).mean()
    return total / len(examples)
