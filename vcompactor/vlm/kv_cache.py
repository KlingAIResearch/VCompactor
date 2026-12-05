"""KV-cache utilities around a frozen LLaVA language model.

A visual block is the per-layer KV of the visual segment, computed once by the frozen VLM on [prefix | visual tokens]
and reused for every question about the same input: the teacher's block holds the uncompressed vision tokens, the
student's block the compact tokens at compact positions (the VLM's native input-embedding path). Questions and answers
are then run on top of [prefix | block].
"""
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterable, List, Optional

import torch
from transformers import AttentionInterface, DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


@dataclass
class KVBlock:
    keys: List[torch.Tensor]  # per layer [1, H_kv, B_l, d_h], RoPE-rotated
    values: List[torch.Tensor]  # per layer [1, H_kv, B_l, d_h]
    span: int  # positions the block stands for; text after it starts at prefix_len + span

    @property
    def length(self) -> int:
        return self.keys[0].shape[2]


class QueryCapture:
    """Attention implementation for the frozen VLM: flash attention, and while `capture()` is active it also keeps
    every layer's RoPE-rotated queries ([B, H, n, d])."""

    name = "vcompactor_query_capture"

    def __init__(self, model):
        self.queries, self.enabled = {}, False
        AttentionInterface.register(self.name, self._attention)
        model.config._attn_implementation = self.name

    @contextmanager
    def capture(self):
        self.queries, self.enabled = {}, True
        try:
            yield self.queries
        finally:
            self.enabled = False

    def _attention(self, module, query, key, value, attention_mask, **kwargs):
        if self.enabled:
            self.queries[module.layer_idx] = query.detach()
        return ALL_ATTENTION_FUNCTIONS["flash_attention_2"](module, query, key, value, attention_mask, **kwargs)


def forward_chunk(lm, embeds, cache, start_pos: int, start_slot: int):
    """Run `embeds` through the decoder at RoPE positions start_pos.. and cache slots start_slot.."""
    n, dev = embeds.shape[1], embeds.device
    out = lm(
        inputs_embeds=embeds,
        past_key_values=cache,
        use_cache=True,
        position_ids=torch.arange(start_pos, start_pos + n, device=dev)[None],
        cache_position=torch.arange(start_slot, start_slot + n, device=dev),
    )
    return out.last_hidden_state


def block_from_tokens(model, prefix, tokens) -> KVBlock:
    """Per-layer KV of `tokens` computed by the frozen VLM on [prefix, tokens] (tokens right after the prefix).
    Differentiable with respect to `tokens`. prefix and tokens may hold a batch."""
    lm = model.get_model()
    cache = DynamicCache()
    p, n = prefix.shape[1], tokens.shape[1]
    forward_chunk(lm, torch.cat([prefix, tokens], dim=1), cache, 0, 0)
    keys, values = [], []
    for layer in range(model.config.num_hidden_layers):
        k, v = cache.layers[layer].keys, cache.layers[layer].values
        keys.append(k[:, :, p : p + n])
        values.append(v[:, :, p : p + n])
    return KVBlock(keys, values, span=n)


@torch.no_grad()
def block_from_vlm(model, prefix, tokens) -> KVBlock:
    block = block_from_tokens(model, prefix, tokens)
    return KVBlock([k.clone() for k in block.keys], [v.clone() for v in block.values], block.span)


def prefill_with_block(model, prefix, block: KVBlock, suffix):
    """Build the cache [prefix | block | suffix]; returns (cache, suffix hidden states, next position, next slot)."""
    lm = model.get_model()
    cache = DynamicCache()
    p = prefix.shape[1]
    forward_chunk(lm, prefix, cache, 0, 0)
    for layer, (k, v) in enumerate(zip(block.keys, block.values)):
        cache.update(k.to(prefix.dtype), v.to(prefix.dtype), layer)
    pos, slot = p + block.span, p + block.length
    hidden = forward_chunk(lm, suffix, cache, pos, slot)
    n = suffix.shape[1]
    return cache, hidden, pos + n, slot + n


def apply_repetition_penalty(logits, generated: List[torch.Tensor], penalty: float):
    """Same rule as HF RepetitionPenaltyLogitsProcessor; with inputs_embeds-only generation HF only sees the generated
    ids, so the prompt is not penalized."""
    if penalty == 1.0 or not generated:
        return logits
    ids = torch.unique(torch.cat(generated))
    score = logits[:, ids]
    logits[:, ids] = torch.where(score < 0, score * penalty, score / penalty)
    return logits


@torch.no_grad()
def generate_with_block(model, prefix, block: KVBlock, suffix, max_new_tokens: int, eos_token_ids: Iterable[int],
                        repetition_penalty: float = 1.0):
    """Greedy decoding on top of [prefix | block | suffix]; returns the generated ids [1, T] (EOS included).
    LLaVA-OneVision's generation config sets repetition_penalty (1.05 for 7B); pass it to match native generation."""
    lm = model.get_model()
    eos = set(int(t) for t in eos_token_ids)
    cache, hidden, pos, slot = prefill_with_block(model, prefix, block, suffix)
    generated = []
    for step in range(max_new_tokens):
        logits = model.lm_head(hidden[:, -1]).float()
        token = apply_repetition_penalty(logits, generated, repetition_penalty).argmax(dim=-1)
        generated.append(token)
        if int(token.item()) in eos or step == max_new_tokens - 1:
            break
        hidden = forward_chunk(lm, lm.embed_tokens(token)[:, None], cache, pos, slot)
        pos, slot = pos + 1, slot + 1
    return torch.stack(generated, dim=1)


def eos_ids(model, tokenizer) -> List[int]:
    ids = model.generation_config.eos_token_id
    ids = list(ids) if isinstance(ids, (list, tuple)) else ([ids] if ids is not None else [])
    if tokenizer.eos_token_id is not None:
        ids.append(tokenizer.eos_token_id)
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        ids.append(im_end)
    return sorted(set(ids))


def rotate_keys(model, keys, delta_positions):
    """Rotate RoPE keys [..., B, d] by delta_positions [B] with the VLM's rotary embedding (rotations compose)."""
    k = keys.float()
    cos, sin = model.get_model().rotary_emb(k, delta_positions[None].float())
    half = k.shape[-1] // 2
    rotated_half = torch.cat([-k[..., half:], k[..., :half]], dim=-1)
    return (k * cos[:, None] + rotated_half * sin[:, None]).to(keys.dtype)


def kv_head_block(model, keys, values, positions, num_layers: int, target_layers: List[int], dtype) -> KVBlock:
    """KVBlock from the KV head's pre-RoPE keys / values [L_t, H_kv, m, d_h]: keys rotated to `positions` [m]; layers
    outside target_layers stay empty."""
    cos, sin = model.get_model().rotary_emb(keys.float(), positions[None].float())
    half = keys.shape[-1] // 2
    rotated_half = torch.cat([-keys[..., half:], keys[..., :half]], dim=-1)
    keys = keys * cos[:, None] + rotated_half * sin[:, None]
    empty = keys.new_zeros(1, keys.shape[1], 0, keys.shape[-1])
    index = {layer: i for i, layer in enumerate(target_layers)}
    layer_keys, layer_values = [], []
    for layer in range(num_layers):
        if layer in index:
            layer_keys.append(keys[index[layer]][None].to(dtype))
            layer_values.append(values[index[layer]][None].to(dtype))
        else:
            layer_keys.append(empty.to(dtype))
            layer_values.append(empty.to(dtype))
    return KVBlock(layer_keys, layer_values, span=0)


def pre_rope_kv_stats(model, blocks: List[KVBlock], prefix_len: int, target_layers: List[int],
                      keep: Optional[torch.Tensor] = None):
    """Mean / std over positions (all, or `keep`, e.g. without LLaVA-Video's row newlines) of the VLM's pre-RoPE keys
    and values in the target layers, from uncompressed visual blocks (cached keys are rotated back by their
    positions)."""
    keep = slice(None) if keep is None else keep
    ks, vs = [], []
    for block in blocks:
        n = block.keys[0].shape[2]
        back = -(prefix_len + torch.arange(n, device=block.keys[0].device)).float()
        ks.append(torch.stack([rotate_keys(model, block.keys[l], back)[0, :, keep].float() for l in target_layers]))
        vs.append(torch.stack([block.values[l][0, :, keep].float() for l in target_layers]))
    k, v = torch.cat(ks, dim=2), torch.cat(vs, dim=2)  # [L_t, H_kv, N_total, d]
    return k.mean(2), k.std(2) + 1e-4, v.mean(2), v.std(2) + 1e-4
