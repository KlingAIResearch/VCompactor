"""lmms-eval model `vcompactor_llava`: LLaVA-OneVision-7B / LLaVA-Video-7B reading VCompactor's compact tokens.

The model keeps lmms-eval's LLaVA-OneVision pipeline (frame sampling, anyres image processing, prompts) and replaces
`model.generate`: LLaVA builds the input embeddings as usual, VCompactor replaces the visual segment with the compact
tokens plus one final newline, and greedy decoding (with the model's repetition penalty and EOS stopping) runs on a KV
cache of [prefix | compact tokens | question]. This equals feeding the shortened input embeddings to the frozen VLM.

Model arguments, in addition to lmms-eval's `llava_onevision` ones:
  compactor         VCompactor directory (config.json + model.safetensors)
  tokens_per_step   Matryoshka budget: compact tokens kept per temporal step / image crop (default: all)

Videos: LLaVA-OneVision pools frames to 14 x 14 (bilinear), LLaVA-Video to 13 x 13 (average, the default here when the
checkpoint puts a newline after every row); VCompactor reads the frame tokens without newlines.
Images: every native 27 x 27 crop of LLaVA-OneVision's anyres input (base view and high-resolution crops, before
unpadding) is one temporal step; its spatial RoPE coordinates are scaled into the trained grid range (Sec. B.5).
"""
import contextlib
import json
import math
import os

import torch

from vcompactor.vlm.compat import patch_llava_next_imports

patch_llava_next_imports()

from lmms_eval.models.simple.llava_onevision import Llava_OneVision  # noqa: E402

from vcompactor.models.compactor import VCompactor  # noqa: E402
from vcompactor.vlm.kv_cache import KVBlock, block_from_vlm, eos_ids, generate_with_block  # noqa: E402
from vcompactor.vlm.llava import (has_row_newlines, pooled_side, split_multimodal_embeds,  # noqa: E402
                                  without_row_newlines)


@contextlib.contextmanager
def native_grid(compactor: VCompactor, grid: int):
    """Read `grid` x `grid` steps with spatial RoPE coordinates scaled into the trained range."""
    cfg = compactor.cfg
    saved = cfg.grid, cfg.space_scale
    cfg.space_scale, cfg.grid = (cfg.grid - 1) / (grid - 1), grid
    try:
        yield
    finally:
        cfg.grid, cfg.space_scale = saved


class LlavaVCompactor(Llava_OneVision):
    def __init__(self, compactor: str = None, tokens_per_step: int = 0, batch_size=1, **kwargs) -> None:
        if not compactor:
            raise ValueError("model_args must include compactor=<VCompactor directory>")
        if int(batch_size) != 1:
            raise ValueError("vcompactor_llava supports batch_size=1 only")
        pretrained = kwargs.get("pretrained")
        if pretrained and os.path.exists(os.path.join(pretrained, "config.json")):
            with open(os.path.join(pretrained, "config.json")) as f:
                llava_video = json.load(f).get("mm_newline_position") == "grid"
            kwargs.setdefault("mm_spatial_pool_mode", "average" if llava_video else "bilinear")
        super().__init__(batch_size=batch_size, **kwargs)
        model = self.model
        self.compactor = VCompactor.from_pretrained(compactor, device=model.device).requires_grad_(False)
        cfg = self.compactor.cfg
        side, row_newlines = pooled_side(model), has_row_newlines(model)
        if cfg.grid != side or cfg.vision_dim != model.config.hidden_size:
            raise ValueError(f"the compactor expects {cfg.grid} x {cfg.grid} x {cfg.vision_dim} vision tokens, the "
                             f"backbone produces {side} x {side} x {model.config.hidden_size}")
        budget = int(tokens_per_step) or None
        if budget is not None and not 0 < budget <= cfg.tokens_per_step:
            raise ValueError(f"tokens_per_step must be in [1, {cfg.tokens_per_step}]")
        eos = eos_ids(model, self.tokenizer)
        penalty = model.generation_config.repetition_penalty or 1.0

        crops = {}
        encode_images = model.encode_images

        def encode_and_keep(images):
            crops["features"] = encode_images(images)  # [crops (or frames), patches, d], projected, unpooled
            return crops["features"]

        model.encode_images = encode_and_keep

        def compress(tokens):
            return self.compactor.select_budget(self.compactor(tokens.float()), budget)

        def text_only(input_ids, max_new_tokens):
            """lmms-eval drops the visual input when a video fails to load; answer from the text like the native
            model, with an empty visual block."""
            embeds = model.get_model().embed_tokens(input_ids)
            head_dim = model.config.hidden_size // model.config.num_attention_heads
            empty = embeds.new_zeros(1, model.config.num_key_value_heads, 0, head_dim)
            layers = model.config.num_hidden_layers
            block = KVBlock([empty] * layers, [empty] * layers, span=0)
            return generate_with_block(model, embeds[:, :1], block, embeds[:, 1:], max_new_tokens, eos, penalty)

        def generate(inputs=None, images=None, image_sizes=None, modalities=("image",), max_new_tokens=1024,
                     **gen_kwargs):
            from llava.constants import IMAGE_TOKEN_INDEX

            if gen_kwargs.get("do_sample") or (gen_kwargs.get("num_beams") or 1) != 1:
                raise ValueError("vcompactor_llava supports greedy decoding only")
            if images is None or not bool((inputs == IMAGE_TOKEN_INDEX).any()):
                return text_only(inputs, max_new_tokens)
            prefix, visual, suffix = split_multimodal_embeds(model, inputs, images, list(modalities), image_sizes)
            if modalities[0] == "video":
                if row_newlines:
                    visual = without_row_newlines(visual, side)
                n = (visual.shape[1] // cfg.tokens_per_frame) * cfg.tokens_per_frame
                tokens, trailing = compress(visual[:, :n]), visual[:, n:]
            else:
                features = crops["features"]
                with native_grid(self.compactor, math.isqrt(features.shape[1])):
                    tokens = compress(features.reshape(1, -1, features.shape[-1]))
                trailing = model.get_model().image_newline[None, None].to(visual.dtype)
            block = block_from_vlm(model, prefix, torch.cat([tokens.to(visual.dtype), trailing], dim=1))
            return generate_with_block(model, prefix, block, suffix, max_new_tokens, eos, penalty)

        model.generate = generate
