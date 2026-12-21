"""Run the three predeclared Phase 5 experiments on training and validation data.

The plan is outputs/experiments/phase5/experiment_plan.json.

A. MobileNetV2 partial fine-tuning from the frozen-baseline checkpoint.
B. ResNet50 partial fine-tuning from the frozen-baseline checkpoint.
C. Custom CNN trained without random augmentation.

Phase 4 checkpoints and results are read and are not overwritten.
The test split is not loaded.

Usage:
    python src/train_phase5.py
    python src/train_phase5.py --experiments A
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data_pipeline as dp

dp.enable_gpu_memory_growth()

import numpy as np
import tensorflow as tf
import keras

import models as model_lib
from train_baselines import (
    binary_metrics,
    environment_record,
    evaluate_validation,
    require_gpu,
)

ROOT = dp.PROJECT_ROOT
PLAN_PATH = ROOT / "outputs/experiments/phase5/experiment_plan.json"
EXPERIMENT_DIR = ROOT / "outputs/experiments/phase5"
CHECKPOINT_DIR = ROOT / "outputs/checkpoints/phase5"
BASELINE_CHECKPOINTS = {
    "custom_cnn": ROOT / "outputs/checkpoints/custom_cnn/best.keras",
    "mobilenetv2": ROOT / "outputs/checkpoints/mobilenetv2/best.keras",
    "resnet50": ROOT / "outputs/checkpoints/resnet50/best.keras",
}
EXPECTED_SPLIT_HASHES = {
    "data/splits/train.csv": "e64f1ae3e92a25a16c34c11bc8c9532874a4a9599568cade99ca87be4d89aae4",
    "data/splits/validation.csv": "bb01f7f73cd1b6cd9c8a1e22b21e400e41eba7422046f474d80396eec8def8f1",
    "data/splits/test.csv": "9e307a1ba6837faca5f784cda832e605dd43310ed9009dcc7f3689988cc7a704",
}
FINE_TUNE = {
    "A": {
        "name": "mobilenetv2_finetune",
        "baseline": "mobilenetv2",
        "first_unfrozen_index": 125,
        "first_unfrozen_layer": "block_14_expand",
    },
    "B": {
        "name": "resnet50_finetune",
        "baseline": "resnet50",
        "first_unfrozen_index": 143,
        "first_unfrozen_layer": "conv5_block1_1_conv",
    },
}
NO_AUGMENTATION = {"C": {"name": "custom_cnn_no_augmentation", "baseline": "custom_cnn"}}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_hashes() -> dict:
    return {f"data/splits/{name}.csv": dp.split_file_hash(name) for name in ("train", "validation", "test")}


def baseline_hashes() -> dict:
    result = {}
    for name, path in BASELINE_CHECKPOINTS.items():
        result[path.relative_to(ROOT).as_posix()] = sha256(path)
        scores = ROOT / "outputs/experiments" / name / "validation_scores.npy"
        result[scores.relative_to(ROOT).as_posix()] = sha256(scores)
        record = ROOT / "outputs/experiments" / name / "result.json"
        result[record.relative_to(ROOT).as_posix()] = sha256(record)
    return result


def load_checkpoint(path: Path):
    return tf.keras.models.load_model(
        path,
        custom_objects={"ResNet50Preprocess": model_lib.ResNet50Preprocess},
    )


def pretrained_base(model):
    return next(layer for layer in model.layers if isinstance(layer, tf.keras.Model))


def configure_partial_finetuning(model, first_index: int, expected_name: str) -> dict:
    base = pretrained_base(model)
    if base.layers[first_index].name != expected_name:
        raise RuntimeError(
            f"Layer {first_index} is {base.layers[first_index].name}, expected {expected_name}."
        )
    base.trainable = True
    frozen = []
    unfrozen = []
    frozen_bn_in_upper = []
    for index, layer in enumerate(base.layers):
        is_bn = isinstance(layer, tf.keras.layers.BatchNormalization)
        if index < first_index or is_bn:
            layer.trainable = False
            frozen.append(layer.name)
            if index >= first_index and is_bn:
                frozen_bn_in_upper.append(layer.name)
        else:
            layer.trainable = True
            unfrozen.append(layer.name)
    for layer in model.layers:
        if layer is not base:
            layer.trainable = True
    return {
        "base_name": base.name,
        "base_layer_count": len(base.layers),
        "first_unfrozen_index": first_index,
        "first_unfrozen_layer": expected_name,
        "frozen_base_layers": frozen,
        "unfrozen_base_layers": unfrozen,
        "batch_normalization_layers_kept_frozen_in_upper_portion": frozen_bn_in_upper,
        "batch_normalization_layers_trainable": sum(
            bool(layer.trainable)
            for layer in base.layers
            if isinstance(layer, tf.keras.layers.BatchNormalization)
        ),
        "base_called_with_training_false": True,
        "classification_head_trainable": [
            layer.name for layer in model.layers if layer is not base and layer.trainable and layer.weights
        ],
    }


def callbacks(name: str, plan: dict) -> list:
    checkpoint_path = CHECKPOINT_DIR / name / "best.keras"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    shared = plan["shared_settings"]
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=shared["early_stopping"]["patience"],
            restore_best_weights=True,
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=shared["reduce_learning_rate"]["factor"],
            patience=shared["reduce_learning_rate"]["patience"],
            min_lr=shared["reduce_learning_rate"]["min_lr"],
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(EXPERIMENT_DIR / name / "history.csv")),
        tf.keras.callbacks.TerminateOnNaN(),
    ]


def bn_statistics(model) -> dict:
    if not any(isinstance(layer, tf.keras.Model) for layer in model.layers):
        return {}
    base = pretrained_base(model)
    values = {}
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            values[layer.name] = {
                "moving_mean": hashlib.sha256(layer.moving_mean.numpy().tobytes()).hexdigest(),
                "moving_variance": hashlib.sha256(layer.moving_variance.numpy().tobytes()).hexdigest(),
            }
    return values


def train_experiment(experiment_id: str, plan: dict, train_data, validation_data, force: bool) -> dict:
    specification = FINE_TUNE.get(experiment_id) or NO_AUGMENTATION[experiment_id]
    name = specification["name"]
    run_dir = EXPERIMENT_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"
    checkpoint_path = CHECKPOINT_DIR / name / "best.keras"
    if result_path.is_file() and checkpoint_path.is_file() and not force:
        print(f"{name}: loading saved Phase 5 run", flush=True)
        return json.loads(result_path.read_text(encoding="utf-8"))

    dp.set_seeds(plan["shared_settings"]["seed"])
    planned = next(item for item in plan["experiments"] if item["id"] == experiment_id)
    layer_record = None
    bn_before = {}
    initial_metrics = None

    if experiment_id in FINE_TUNE:
        source = BASELINE_CHECKPOINTS[specification["baseline"]]
        model = load_checkpoint(source)
        initial_metrics, _ = evaluate_validation(model, validation_data)
        layer_record = configure_partial_finetuning(
            model,
            specification["first_unfrozen_index"],
            specification["first_unfrozen_layer"],
        )
        learning_rate = planned["learning_rate"]
        model_lib.compile_model(model, learning_rate)
        bn_before = bn_statistics(model)
        source_description = source.relative_to(ROOT).as_posix()
        source_hash = sha256(source)
    else:
        learning_rate = planned["learning_rate"]
        model = model_lib.build_custom_cnn(learning_rate)
        source_description = "random initialization"
        source_hash = None

    counts = model_lib.parameter_counts(model)
    started = datetime.now(timezone.utc)
    start = time.perf_counter()
    history = model.fit(
        train_data,
        validation_data=validation_data,
        epochs=plan["shared_settings"]["max_epochs"],
        callbacks=callbacks(name, plan),
        verbose=2,
        shuffle=False,
    )
    duration = time.perf_counter() - start

    best_model = load_checkpoint(checkpoint_path)
    metrics, scores = evaluate_validation(best_model, validation_data)
    bn_after = bn_statistics(best_model)
    history_dict = {key: [float(value) for value in values] for key, values in history.history.items()}
    (run_dir / "history.json").write_text(json.dumps(history_dict, indent=2) + "\n", encoding="utf-8")
    np.save(run_dir / "validation_scores.npy", scores)
    best_epoch = int(np.argmin(history_dict["val_loss"])) + 1

    saved_layers = None
    if experiment_id in FINE_TUNE:
        saved_base = pretrained_base(best_model)
        saved_layers = {
            "trainable_base_layers_after_reload": [
                layer.name for layer in saved_base.layers if layer.trainable
            ],
            "trainable_batch_normalization_layers_after_reload": [
                layer.name for layer in saved_base.layers
                if isinstance(layer, tf.keras.layers.BatchNormalization) and layer.trainable
            ],
        }

    result = {
        "experiment_id": experiment_id,
        "model": name,
        "description": planned["description"],
        "started_utc": started.isoformat(),
        "baseline_checkpoint": source_description,
        "baseline_checkpoint_sha256": source_hash,
        "initial_validation_metrics_before_finetuning": initial_metrics,
        "layers": layer_record,
        "saved_checkpoint_layers": saved_layers,
        "batch_normalization_moving_statistics_unchanged": (
            bn_before == bn_after if bn_before else None
        ),
        "preprocessing": planned["preprocessing"],
        "augmentation": planned["augmentation"],
        "learning_rate": learning_rate,
        "batch_size": plan["shared_settings"]["batch_size"],
        "max_epochs": plan["shared_settings"]["max_epochs"],
        "stopping_rule": plan["shared_settings"]["early_stopping"],
        "checkpoint_selection_criterion": plan["shared_settings"]["checkpoint_selection"],
        "seed": plan["shared_settings"]["seed"],
        "training_seconds": duration,
        "training_minutes": duration / 60.0,
        "epochs_completed": len(history_dict["loss"]),
        "best_epoch_by_val_loss": best_epoch,
        "best_epoch_val_loss": history_dict["val_loss"][best_epoch - 1],
        "parameters": counts,
        "parameters_of_saved_checkpoint": model_lib.parameter_counts(best_model),
        "checkpoint": checkpoint_path.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_size_bytes": checkpoint_path.stat().st_size,
        "checkpoint_size_mib": checkpoint_path.stat().st_size / (1024 ** 2),
        "validation_metrics": metrics,
        "split_file_sha256": split_hashes(),
        "evaluation_split": "validation",
        "test_split_used": False,
        "errors_or_retries": [],
        "history": history_dict,
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    keras.backend.clear_session()
    return result


def write_comparison(plan: dict) -> None:
    rows = []
    for name in ("custom_cnn", "mobilenetv2", "resnet50"):
        result = json.loads((ROOT / "outputs/experiments" / name / "result.json").read_text(encoding="utf-8"))
        rows.append(comparison_row(f"Phase 4 baseline: {name}", result))
    for item in plan["experiments"]:
        path = EXPERIMENT_DIR / item["name"] / "result.json"
        if path.is_file():
            result = json.loads(path.read_text(encoding="utf-8"))
            rows.append(comparison_row(f"Phase 5 {item['id']}: {item['name']}", result))
    with (EXPERIMENT_DIR / "validation_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (EXPERIMENT_DIR / "validation_comparison.json").write_text(
        json.dumps({
            "evaluation_split": "validation",
            "test_split_used": False,
            "threshold": 0.5,
            "models": rows,
        }, indent=2) + "\n",
        encoding="utf-8",
    )


def comparison_row(label: str, result: dict) -> dict:
    metrics = result["validation_metrics"]
    matrix = metrics["confusion_matrix"]["matrix"]
    return {
        "model": label,
        "validation_accuracy": metrics["accuracy"],
        "validation_precision_parasitized": metrics["precision_parasitized"],
        "validation_recall_parasitized": metrics["recall_parasitized"],
        "validation_f1_parasitized": metrics["f1_parasitized"],
        "validation_roc_auc": metrics["roc_auc"],
        "tn": matrix[0][0],
        "fp": matrix[0][1],
        "fn": matrix[1][0],
        "tp": matrix[1][1],
        "training_seconds": result["training_seconds"],
        "epochs_completed": result["epochs_completed"],
        "best_epoch": result["best_epoch_by_val_loss"],
        "trainable_parameters": result["parameters"]["trainable_parameters"],
        "total_parameters": result["parameters"]["total_parameters"],
        "checkpoint_size_bytes": result["checkpoint_size_bytes"],
        "threshold": metrics["threshold"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    current = split_hashes()
    if current != EXPECTED_SPLIT_HASHES:
        raise RuntimeError("Split files differ from the frozen Phase 4 split. Training is stopped.")
    gpu = require_gpu()
    before = baseline_hashes()
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)

    batch_size = plan["shared_settings"]["batch_size"]
    validation_data = dp.build_dataset("validation", batch_size=batch_size, augment=False)
    augmented_train = None
    plain_train = None

    for experiment_id in args.experiments:
        if experiment_id == "C":
            if plain_train is None:
                plain_train = dp.build_dataset("train", batch_size=batch_size, augment=False)
            train_data = plain_train
        else:
            if augmented_train is None:
                augmented_train = dp.build_dataset("train", batch_size=batch_size, augment=True)
            train_data = augmented_train
        print(f"\n=== Phase 5 experiment {experiment_id} ===", flush=True)
        result = train_experiment(experiment_id, plan, train_data, validation_data, args.force)
        metrics = result["validation_metrics"]
        print(
            f"{result['model']}: validation accuracy={metrics['accuracy']:.4f} "
            f"precision={metrics['precision_parasitized']:.4f} "
            f"recall={metrics['recall_parasitized']:.4f} "
            f"f1={metrics['f1_parasitized']:.4f} auc={metrics['roc_auc']:.4f} "
            f"time={result['training_minutes']:.1f} min",
            flush=True,
        )

    after = baseline_hashes()
    record = {
        "environment": environment_record(),
        "gpu": gpu,
        "split_file_sha256": split_hashes(),
        "phase4_baseline_files_before": before,
        "phase4_baseline_files_after": after,
        "phase4_baseline_files_unchanged": before == after,
        "plan_sha256": sha256(PLAN_PATH),
        "test_split_used": False,
    }
    (EXPERIMENT_DIR / "run_record.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    write_comparison(plan)
    if before != after:
        raise RuntimeError("A Phase 4 baseline file changed during Phase 5.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
