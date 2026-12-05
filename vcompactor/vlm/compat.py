"""Compatibility of LLaVA-NeXT with recent Transformers releases."""


def patch_llava_next_imports():
    """LLaVA-NeXT's Q-Former module imports helpers that Transformers moved to `transformers.pytorch_utils`. Without
    them `llava.model` silently drops `llava_qwen` (it catches the ImportError), so loading LLaVA fails."""
    import transformers.modeling_utils as modeling_utils
    from transformers import pytorch_utils

    for name in ("apply_chunking_to_forward", "find_pruneable_heads_and_indices", "prune_linear_layer"):
        if not hasattr(modeling_utils, name) and hasattr(pytorch_utils, name):
            setattr(modeling_utils, name, getattr(pytorch_utils, name))
