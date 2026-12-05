"""lmms-eval model `vcompactor_qwen`: Qwen3.6-35B-A3B / Qwen3.8-27B reading VCompactor's compact tokens.

The model keeps lmms-eval's Qwen3.5 pipeline (qwen_vl_utils frame reading, chat template, processor) and replaces
`model.generate`: the video's merged vision tokens are compressed per temporal patch (two frames), every patch's
placeholders become its compact tokens (a 1 x k grid, see vcompactor/vlm/qwen.py), and the frozen model generates from
the shortened input embeddings with its native M-RoPE. Generation is greedy unless a task asks otherwise.

Model arguments, in addition to lmms-eval's `qwen3_5` ones (paper protocol: max_num_frames=64, total_pixels=None,
enable_thinking=False):
  compactor        VCompactor directory (config.json + model.safetensors)
  tokens_per_step  compact tokens kept per temporal patch (default: all)
  frame_size       square frame side in pixels (448: 14 x 14 tokens per temporal patch)
  answer_letters   e.g. ABCDE: restrict the first generated token to these letters (used for Qwen3.8, which tends to
                   explain before answering multiple-choice questions even with thinking off)
"""
import torch
from lmms_eval.models.simple.qwen3_5 import Qwen3_5
from transformers import LogitsProcessor, LogitsProcessorList

from vcompactor.models.compactor import VCompactor
from vcompactor.vlm.qwen import compact_inputs, patch_qwen_vl_utils, vision_tokens

patch_qwen_vl_utils()


class FirstTokenIn(LogitsProcessor):
    """Masks every token except `allowed` at the first generation step (one instance per generate call)."""

    def __init__(self, allowed):
        self.allowed, self.first = allowed, True

    def __call__(self, input_ids, scores):
        if not self.first:
            return scores
        self.first = False
        masked = torch.full_like(scores, float("-inf"))
        masked[:, self.allowed] = scores[:, self.allowed]
        return masked


class QwenVCompactor(Qwen3_5):
    DEFAULT_GEN_KWARGS = {"max_new_tokens": 128, "temperature": 0.0}

    def __init__(self, compactor: str = None, tokens_per_step: int = 0, frame_size: int = 448, answer_letters: str = "",
                 **kwargs) -> None:
        if not compactor:
            raise ValueError("model_args must include compactor=<VCompactor directory>")
        for key in ("total_pixels", "fps"):  # model_args cannot express None
            if kwargs.get(key) == "None":
                kwargs[key] = None
        super().__init__(**kwargs)
        if int(self.batch_size) != 1:
            raise ValueError("vcompactor_qwen supports batch_size=1 only")
        self.frame_size = int(frame_size)
        self.compactor = VCompactor.from_pretrained(compactor, device=self.model.device).requires_grad_(False)
        cfg = self.compactor.cfg
        if cfg.vision_dim != self.model.config.text_config.hidden_size:
            raise ValueError(f"the compactor expects {cfg.vision_dim}-d vision tokens, the backbone produces "
                             f"{self.model.config.text_config.hidden_size}-d ones")
        self.budget = int(tokens_per_step) or cfg.tokens_per_step
        if not 0 < self.budget <= cfg.tokens_per_step:
            raise ValueError(f"tokens_per_step must be in [1, {cfg.tokens_per_step}]")
        self.answer_ids = []
        for letter in answer_letters:
            ids = self.tokenizer.encode(letter, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"answer letter {letter!r} is not a single token: {ids}")
            self.answer_ids.append(ids[0])
        generate = self.model.generate
        self.model.generate = lambda **inputs: self._generate_compact(generate, **inputs)

    def _build_generate_kwargs(self, gen_kwargs):
        kwargs = super()._build_generate_kwargs(gen_kwargs)
        if self.answer_ids:
            kwargs["logits_processor"] = LogitsProcessorList([FirstTokenIn(self.answer_ids)])
        return kwargs

    def _build_video_kwargs(self):
        video_kwargs = super()._build_video_kwargs()
        if self.frame_size:
            video_kwargs.pop("min_pixels", None)
            video_kwargs.pop("max_pixels", None)
            video_kwargs.update(resized_height=self.frame_size, resized_width=self.frame_size)
        return video_kwargs

    @torch.no_grad()
    def _generate_compact(self, generate, input_ids, attention_mask, pixel_values_videos=None, video_grid_thw=None,
                          mm_token_type_ids=None, **kwargs):
        if pixel_values_videos is None:  # no video (or it failed to load): the native model
            return generate(input_ids=input_ids, attention_mask=attention_mask, mm_token_type_ids=mm_token_type_ids,
                            **kwargs)
        x, (t, h, w) = vision_tokens(self.model, pixel_values_videos, video_grid_thw)
        if h != self.compactor.cfg.grid or w != self.compactor.cfg.grid:
            raise ValueError(f"expected {self.compactor.cfg.grid} x {self.compactor.cfg.grid} tokens per temporal "
                             f"patch, got {h} x {w} (frame_size)")
        tokens = self.compactor.select_budget(self.compactor(x.float()), self.budget)[0]
        inputs = compact_inputs(self.model, input_ids, mm_token_type_ids, video_grid_thw, tokens, self.budget)
        out = generate(**inputs, **kwargs)
        return torch.cat([input_ids, out[:, inputs["input_ids"].shape[1]:]], dim=1)  # the caller trims the prompt
