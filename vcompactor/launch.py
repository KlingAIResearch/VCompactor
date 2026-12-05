"""Process setup that has to run before torch is imported."""
import os


def one_gpu_per_process():
    """Under torchrun, leave only this process's GPU visible: LLaVA-NeXT's loader assumes the current device is
    cuda:0 (and device_map="auto" would spread the frozen VLM over every visible GPU)."""
    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank is None:
        return
    visible = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    os.environ["CUDA_VISIBLE_DEVICES"] = visible[int(local_rank)] if visible else local_rank
