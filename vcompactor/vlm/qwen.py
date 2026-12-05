"""Frozen Qwen3.6-35B-A3B / Qwen3.8-27B backbones (the Qwen3.5 architecture in Transformers >= 5.19).

Protocol (Sec. A.5): 64 uniformly sampled frames, each resized to 448 x 448; Qwen merges two frames into one temporal
patch of 14 x 14 vision tokens (32 x 196 = 6,272 tokens per video). The processor writes every temporal patch as
<timestamp> <vision_start> [14 x 14 video placeholders] <vision_end>. VCompactor keeps the timestamps and vision
delimiters and replaces each patch's placeholders by its k compact tokens, laid out as a 1 x k grid: video_grid_thw is
rewritten accordingly, so the model's own M-RoPE code positions the compact tokens, which are written into
inputs_embeds.
"""
import torch

SYSTEM_PROMPT = "You are a helpful assistant."


def load_qwen(model_dir: str, attn_implementation: str = "flash_attention_2"):
    """-> processor, frozen model (bf16, eval)."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_dir)
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda",
                                                        attn_implementation=attn_implementation)
    return processor, model.eval().requires_grad_(False)


def patch_qwen_vl_utils():
    """qwen_vl_utils rounds a requested frame count up to an even number, which can exceed a short video's frames
    (lmms-eval caps a request at the 35 frames of a 35-frame video, rounding asks for 36): cap the request at the
    largest even count the video has, as in the paper's evaluation."""
    import qwen_vl_utils.vision_process as vision_process

    if getattr(vision_process.smart_nframes, "within_video", False):
        return
    smart_nframes = vision_process.smart_nframes

    def within_video(ele, total_frames, video_fps):
        most = total_frames - total_frames % vision_process.FRAME_FACTOR
        if "nframes" in ele and ele["nframes"] > most:
            ele = {**ele, "nframes": most}
        return smart_nframes(ele, total_frames, video_fps)

    within_video.within_video = True
    vision_process.smart_nframes = within_video  # the video readers look it up at call time


def fetch_frames(path: str, n_frames: int = 64, size: int = 448):
    """(float frames [n, 3, size, size], metadata) read as lmms-eval's Qwen models read them (qwen_vl_utils)."""
    from qwen_vl_utils import fetch_video

    patch_qwen_vl_utils()
    return fetch_video({"video": path, "nframes": n_frames, "resized_height": size, "resized_width": size},
                       image_patch_size=16, return_video_metadata=True)


def chat_inputs(processor, frames, metadata, question: str):
    """Processor inputs of one question about one video: system prompt, video, question, thinking off."""
    text = processor.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT},
         {"role": "user", "content": [{"type": "video", "video": "<video>"}, {"type": "text", "text": question}]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return processor(text=[text], videos=[frames], video_metadata=[metadata], do_resize=False,
                     do_sample_frames=False, return_tensors="pt")


@torch.no_grad()
def vision_tokens(model, pixel_values_videos, video_grid_thw):
    """Merged vision tokens [1, T * h * w, d] of one video and its (T, h, w) token grid."""
    merge = model.model.visual.spatial_merge_size
    t, gh, gw = video_grid_thw[0].tolist()
    features = model.model.get_video_features(pixel_values_videos, video_grid_thw[:1], return_dict=True).pooler_output
    return features[0][None], (t, gh // merge, gw // merge)


def rewrite_video_runs(input_ids, mm_token_type_ids, video_token_id: int, per_patch_old: int, per_patch_new: int):
    """Replace every run of per_patch_old video placeholders (one temporal patch) by per_patch_new of them."""
    ids, types = input_ids.tolist(), mm_token_type_ids.tolist()
    out_ids, out_types, i = [], [], 0
    while i < len(ids):
        if ids[i] != video_token_id:
            out_ids.append(ids[i])
            out_types.append(types[i])
            i += 1
            continue
        j = i
        while j < len(ids) and ids[j] == video_token_id:
            j += 1
        if (j - i) % per_patch_old:
            raise ValueError(f"video run of {j - i} tokens is not a multiple of {per_patch_old}")
        n = (j - i) // per_patch_old * per_patch_new
        out_ids += [video_token_id] * n
        out_types += [types[i]] * n
        i = j
    return (torch.tensor(out_ids, dtype=input_ids.dtype, device=input_ids.device),
            torch.tensor(out_types, dtype=mm_token_type_ids.dtype, device=mm_token_type_ids.device))


def compact_inputs(model, input_ids, mm_token_type_ids, video_grid_thw, tokens, tokens_per_patch: int):
    """generate() inputs of a single sample whose video placeholders are replaced by compact tokens [T * k, d]."""
    merge = model.model.visual.spatial_merge_size
    t, gh, gw = video_grid_thw[0].tolist()
    video_id = model.config.video_token_id
    ids, types = rewrite_video_runs(input_ids[0], mm_token_type_ids[0], video_id, (gh // merge) * (gw // merge),
                                    tokens_per_patch)
    ids, types = ids[None], types[None]
    embeds = model.model.get_input_embeddings()(ids)
    embeds[ids == video_id] = tokens.to(embeds.dtype)
    grid = torch.tensor([[t, merge, tokens_per_patch * merge]], dtype=video_grid_thw.dtype,
                        device=video_grid_thw.device)
    return {"input_ids": ids, "inputs_embeds": embeds, "attention_mask": torch.ones_like(ids),
            "mm_token_type_ids": types, "video_grid_thw": grid}
