"""lmms-eval entry point with `--model vcompactor_llava` / `vcompactor_qwen` registered and the tasks in
vcompactor/eval/tasks included.

Usage: accelerate launch --num_processes 8 -m vcompactor.eval.run --model vcompactor_llava --model_args ... \
           --tasks mvbench,egoschema,longvideobench_val_v,videomme --batch_size 1 --output_path <dir>
"""
import os
import sys

from lmms_eval.models import AVAILABLE_SIMPLE_MODELS, MODEL_REGISTRY_V2
from lmms_eval.models.registry_v2 import ModelManifest

MODELS = {"vcompactor_llava": "vcompactor.eval.lmms_eval_model.LlavaVCompactor",
          "vcompactor_qwen": "vcompactor.eval.lmms_eval_qwen.QwenVCompactor"}
TASKS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tasks")

for model_id, class_path in MODELS.items():
    MODEL_REGISTRY_V2.register_manifest(ModelManifest(model_id=model_id, simple_class_path=class_path), overwrite=True)
    AVAILABLE_SIMPLE_MODELS[model_id] = class_path.rsplit(".", 1)[-1]


def main():
    if "--include_path" not in sys.argv:
        sys.argv += ["--include_path", TASKS]
    from lmms_eval.__main__ import cli_evaluate

    cli_evaluate()


if __name__ == "__main__":
    main()
