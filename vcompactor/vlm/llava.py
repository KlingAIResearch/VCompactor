"""Frozen LLaVA backbones (LLaVA-OneVision-7B, LLaVA-Video-7B) through LLaVA-NeXT.

Vision tokens X are the projected features that would otherwise enter the language model: LLaVA-OneVision pools each
frame's 27 x 27 SigLIP features bilinearly with stride 2 to 14 x 14 and appends one newline token after the video;
LLaVA-Video average-pools to 13 x 13 and appends a newline after every row. VCompactor reads the frame tokens without
newlines and keeps one final newline after the compact tokens.
"""
import json
import math
import os

import torch

from vcompactor.vlm.compat import patch_llava_next_imports


def llava_overwrite_config(model_dir: str) -> dict:
    """Pooling of the evaluation protocol: stride-2 bilinear (LLaVA-OneVision) or average (LLaVA-Video, whose config
    puts a newline after every row)."""
    with open(os.path.join(model_dir, "config.json")) as f:
        row_newlines = json.load(f).get("mm_newline_position") == "grid"
    return {"mm_spatial_pool_stride": 2, "mm_spatial_pool_mode": "average" if row_newlines else "bilinear"}


def load_llava(model_dir: str, attn_implementation: str = "flash_attention_2"):
    """-> tokenizer, frozen model (bf16, eval), image processor. model_dir must be a local checkpoint directory."""
    patch_llava_next_imports()
    from llava.model.builder import load_pretrained_model

    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_dir, None, "llava_qwen", device_map="auto", torch_dtype="bfloat16",
        attn_implementation=attn_implementation, overwrite_config=llava_overwrite_config(model_dir), multimodal=True,
    )
    model.eval().requires_grad_(False)
    return tokenizer, model, image_processor


def has_row_newlines(model) -> bool:
    return getattr(model.config, "mm_newline_position", "one_token") == "grid"


def pooled_side(model) -> int:
    """Side of the pooled per-frame grid: 14 for bilinear pooling, 13 for average pooling of 27 x 27 patches."""
    patches = model.get_vision_tower().num_patches_per_side
    stride = model.config.mm_spatial_pool_stride
    return patches // stride if model.config.mm_spatial_pool_mode in ("average", "max") else math.ceil(patches / stride)


@torch.no_grad()
def vision_tokens(model, pixels):
    """[B, F, 3, H, W] pixels -> [B, F * grid^2, d] projected, pooled frame tokens (no newlines)."""
    pooled = model.get_2dPool(model.encode_images(pixels.flatten(0, 1)), model.config.mm_spatial_pool_stride)
    return pooled.reshape(pixels.shape[0], -1, pooled.shape[-1])


def prompt_ids(tokenizer, question: str):
    """Token ids of the Qwen chat prompt with the visual placeholder before the question."""
    from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.mm_utils import tokenizer_image_token

    conv = conv_templates["qwen_1_5"].copy()
    conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + question)
    conv.append_message(conv.roles[1], None)
    return tokenizer_image_token(conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")


def prefix_embeds(model, tokenizer):
    """Embeddings of the fixed prompt prefix before the visual placeholder."""
    from llava.constants import IMAGE_TOKEN_INDEX

    ids = prompt_ids(tokenizer, "")
    pos = int((ids == IMAGE_TOKEN_INDEX).nonzero().item())
    return model.get_model().embed_tokens(ids[:pos].to(model.device))[None]


def suffix_embeds(model, tokenizer, question: str):
    """Embeddings of the prompt after the visual placeholder: question and assistant header."""
    from llava.constants import IMAGE_TOKEN_INDEX

    ids = prompt_ids(tokenizer, question)
    pos = int((ids == IMAGE_TOKEN_INDEX).nonzero().item())
    return model.get_model().embed_tokens(ids[pos + 1 :].to(model.device))[None]


def split_multimodal_embeds(model, input_ids, images, modalities, image_sizes=None):
    """(prefix, visual, suffix) input embeddings of a single sample with one visual placeholder, as LLaVA builds them."""
    from llava.constants import IMAGE_TOKEN_INDEX

    if input_ids.shape[0] != 1:
        raise ValueError("expected a single sample")
    image_pos = (input_ids[0] == IMAGE_TOKEN_INDEX).nonzero().flatten()
    if image_pos.numel() != 1:
        raise ValueError(f"expected exactly one visual placeholder, got {image_pos.numel()}")
    _, _, _, _, embeds, _ = model.prepare_inputs_labels_for_multimodal(
        input_ids, None, None, None, None, images, modalities, image_sizes=image_sizes
    )
    p = int(image_pos.item())
    n_visual = embeds.shape[1] - (input_ids.shape[1] - 1)
    return embeds[:, :p], embeds[:, p : p + n_visual], embeds[:, p + n_visual :]


def row_content_index(n_steps: int, side: int, device=None):
    """Positions of the frame tokens in LLaVA-Video's layout (a newline after every row of every frame)."""
    return torch.arange(n_steps * side * (side + 1), device=device).view(n_steps, side, side + 1)[:, :, :side].flatten()


def without_row_newlines(video, side: int):
    """LLaVA-Video embeddings [1, F * side * (side + 1), d] -> [1, F * side * side + 1, d]: the frame tokens and one
    final newline."""
    rows = video.view(1, -1, side, side + 1, video.shape[-1])
    return torch.cat([rows[:, :, :, :side].flatten(1, 3), video[:, -1:]], dim=1)


def visual_input(model, tokens, newline):
    """The VLM's own input layout for frame tokens [B, F * side^2, d]: one final newline (LLaVA-OneVision) or a newline
    after every row (LLaVA-Video)."""
    if not has_row_newlines(model):
        return torch.cat([tokens, newline.expand(tokens.shape[0], 1, -1)], dim=1)
    side = pooled_side(model)
    rows = tokens.view(tokens.shape[0], -1, side, side, tokens.shape[-1])
    return torch.cat([rows, newline.expand(*rows.shape[:3], 1, -1)], dim=3).flatten(1, 3)
