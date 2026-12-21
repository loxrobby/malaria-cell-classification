"""Compare reloaded checkpoints with saved validation scores for all six models."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data_pipeline as dp

dp.enable_gpu_memory_growth()

import numpy as np
import tensorflow as tf

import models as model_lib

ROOT = dp.PROJECT_ROOT
OUT = ROOT / "outputs/experiments/phase5"
MODELS = {
    "custom_cnn": (ROOT / "outputs/checkpoints/custom_cnn/best.keras", ROOT / "outputs/experiments/custom_cnn/validation_scores.npy"),
    "mobilenetv2": (ROOT / "outputs/checkpoints/mobilenetv2/best.keras", ROOT / "outputs/experiments/mobilenetv2/validation_scores.npy"),
    "resnet50": (ROOT / "outputs/checkpoints/resnet50/best.keras", ROOT / "outputs/experiments/resnet50/validation_scores.npy"),
    "mobilenetv2_finetune": (ROOT / "outputs/checkpoints/phase5/mobilenetv2_finetune/best.keras", OUT / "mobilenetv2_finetune/validation_scores.npy"),
    "resnet50_finetune": (ROOT / "outputs/checkpoints/phase5/resnet50_finetune/best.keras", OUT / "resnet50_finetune/validation_scores.npy"),
    "custom_cnn_no_augmentation": (ROOT / "outputs/checkpoints/phase5/custom_cnn_no_augmentation/best.keras", OUT / "custom_cnn_no_augmentation/validation_scores.npy"),
}


def main() -> int:
    dataset = dp.build_dataset("validation", batch_size=32, augment=False)
    labels = dp.validation_labels()
    if not np.array_equal(dp.labels_from_dataset(dataset), labels):
        raise RuntimeError("Validation order differs from validation.csv.")
    report = {"evaluation_split": "validation", "test_split_used": False, "score_tolerance": 0.01, "models": {}}
    for name, (checkpoint, scores_path) in MODELS.items():
        model = tf.keras.models.load_model(
            checkpoint,
            custom_objects={"ResNet50Preprocess": model_lib.ResNet50Preprocess},
        )
        saved = np.load(scores_path).reshape(-1)
        runs = [model.predict(dataset, verbose=0).reshape(-1) for _ in range(2)]
        difference = np.abs(runs[0] - saved)
        changed = np.flatnonzero((runs[0] >= 0.5) != (saved >= 0.5))
        report["models"][name] = {
            "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
            "maximum_absolute_score_difference": float(difference.max()),
            "mean_absolute_score_difference": float(difference.mean()),
            "median_absolute_score_difference": float(np.median(difference)),
            "within_tolerance": bool(difference.max() <= 0.01),
            "changed_classes_at_threshold_0_5": int(len(changed)),
            "changed_saved_scores": [float(saved[index]) for index in changed],
            "repeated_prediction_maximum_difference": float(np.max(np.abs(runs[0] - runs[1]))),
            "saved_accuracy": float(((saved >= 0.5).astype(int) == labels).mean()),
            "reloaded_accuracy": float(((runs[0] >= 0.5).astype(int) == labels).mean()),
            "preprocessing_layers": [
                layer.name for layer in model.layers
                if layer.name in {"scale_to_0_1", "mobilenetv2_preprocess", "resnet50_preprocess"}
            ],
        }
        print(name, report["models"][name], flush=True)
        del model
        tf.keras.backend.clear_session()
    (OUT / "reload_consistency/all_models_reload_check.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
