"""Frozen-VLM alignment L_align for LLaVA (Eq. 4-5): readout and log-mass matching of reference queries.

Reference queries are sampled at the teacher's visual-token positions; each reads the entire uncompressed visual block
and the entire compressed block (the KV head's keys, values and logit biases) without a causal mask.
"""
import torch

from vcompactor.vlm.kv_cache import KVBlock


def block_readout(queries, keys, values, scaling: float, beta=None):
    """Readout o(q) and log-mass l(q) of a visual block. queries [H, R, d], keys / values [H_kv, B, d], beta
    [H_kv, B] -> o [H, R, d], l [H, R]."""
    group = queries.shape[0] // keys.shape[0]
    k = keys.float().repeat_interleave(group, dim=0)
    v = values.float().repeat_interleave(group, dim=0)
    logits = torch.matmul(queries.float(), k.transpose(-1, -2)) * scaling
    if beta is not None:
        logits = logits + beta.float().repeat_interleave(group, dim=0)[:, None, :]
    return torch.matmul(logits.softmax(dim=-1), v), torch.logsumexp(logits, dim=-1)


def kv_alignment_loss(student: KVBlock, beta, teacher: KVBlock, queries, b: int, rows, prefix_len: int,
                      target_layers, scaling: float, mass_weight: float = 1.0, eps: float = 1e-6):
    """Input b of the batch: mean over target layers of the relative readout error plus mass_weight times the squared
    log-mass error, for the teacher's queries at visual rows `rows`.

    student: the compact block of input b (keys / values of the target layers); beta [L_t, H_kv, m];
    teacher: the uncompressed block of the batch; queries: layer -> [B, H, n, d] captured teacher queries.
    Returns (loss, readout error, log-mass error), the last two detached."""
    losses, readouts, masses = [], [], []
    for i, layer in enumerate(target_layers):
        q = queries[layer][b][:, prefix_len + rows].float()
        with torch.no_grad():
            o_t, m_t = block_readout(q, teacher.keys[layer][b], teacher.values[layer][b], scaling)
        o_s, m_s = block_readout(q, student.keys[layer][0], student.values[layer][0], scaling,
                                 None if beta is None else beta[i])
        readout = (((o_s - o_t) ** 2).sum(-1) / ((o_t ** 2).sum(-1) + eps)).mean()
        mass = ((m_s - m_t) ** 2).mean()
        losses.append(readout + mass_weight * mass)
        readouts.append(readout.detach())
        masses.append(mass.detach())
    return torch.stack(losses).mean(), torch.stack(readouts).mean(), torch.stack(masses).mean()
