"""Train and compare the three baseline models on training and validation data.

Usage, from the project root in the WSL2 environment:

    python src/train_baselines.py
    python src/train_baselines.py --models custom_cnn
    python src/train_baselines.py --models mobilenetv2 --force

Completed runs are reused unless ``--force`` is given. Models are trained one
after another. The test split is not loaded.

Outputs:

- outputs/checkpoints/<model>/best.keras
- outputs/experiments/<model>/history.csv
- outputs/experiments/<model>/result.json
- outputs/experiments/experiment_config.json
- outputs/experiments/validation_comparison.csv
- outputs/experiments/validation_comparison.json
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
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

import malaria_data as md
import models as model_lib

CHECKPOINT_DIR = md.PROJECT_ROOT / "outputs" / "checkpoints"
EXPERIMENT_DIR = md.PROJECT_ROOT / "outputs" / "experiments"
THRESHOLD = 0.5

CONFIG = {
    "image_size": list(dp.IMAGE_SIZE),
    "batch_size": dp.BATCH_SIZE,
    "seed": dp.SEED,
    "max_epochs": 30,
    "loss": "binary_crossentropy",
    "optimizer": "Adam",
    "learning_rates": {
        "custom_cnn": 1e-3,
        "mobilenetv2": 1e-3,
        "resnet50": 1e-3,
    },
    "early_stopping": {
        "monitor": "val_loss",
        "patience": 5,
        "restore_best_weights": True,
    },
    "checkpoint": {
        "monitor": "val_loss",
        "save_best_only": True,
    },
    "reduce_learning_rate": {
        "monitor": "val_loss",
        "factor": 0.5,
        "patience": 2,
        "min_lr": 1e-6,
    },
    "decision_threshold": THRESHOLD,
    "positive_class": "Parasitized (label 1)",
    "augmentation": {
        "applied_to": "training only",
        "flip": "horizontal_and_vertical",
        "rotation_degrees": [-15, 15],
        "fill": "constant black, value 0",
        "optional_zoom": False,
        "optional_translation": False,
    },
    "input_to_model": "RGB float32, 224 x 224, values 0 to 255",
    "model_preprocessing": {
        "custom_cnn": "Rescaling(1/255): values from 0 to 1",
        "mobilenetv2": "Keras MobileNetV2 preprocessing: x / 127.5 - 1, values from -1 to 1",
        "resnet50": "Keras ResNet50 preprocessing: RGB to BGR, subtract ImageNet means [103.939, 116.779, 123.68]",
    },
    "transfer_learning": "ImageNet weights, include_top=False, base frozen, batch normalization in inference mode",
    "split_rule": "stratum_group_quotas",
    "evaluation_split": "validation",
    "test_split_used": False,
}


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    """Area under the ROC curve from the Mann-Whitney rank statistic."""
    y_true = np.asarray(y_true).astype(int)
    positives = int((y_true == 1).sum())
    negatives = int((y_true == 0).sum())
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    start = 0
    while start < len(scores):
        end = start
        while end + 1 < len(scores) and sorted_scores[end + 1] == sorted_scores[start]:
            end += 1
        ranks[order[start:end + 1]] = (start + end) / 2.0 + 1.0
        start = end + 1
    positive_rank_sum = ranks[y_true == 1].sum()
    return float((positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float = THRESHOLD) -> dict:
    y_true = np.asarray(y_true).astype(int)
    predicted = (np.asarray(scores) >= threshold).astype(int)
    tn = int(((y_true == 0) & (predicted == 0)).sum())
    fp = int(((y_true == 0) & (predicted == 1)).sum())
    fn = int(((y_true == 1) & (predicted == 0)).sum())
    tp = int(((y_true == 1) & (predicted == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "accuracy": (tp + tn) / len(y_true),
        "precision_parasitized": precision,
        "recall_parasitized": recall,
        "f1_parasitized": f1,
        "roc_auc": roc_auc(y_true, np.asarray(scores)),
        "confusion_matrix": {
            "labels": ["Uninfected (0)", "Parasitized (1)"],
            "rows": "actual",
            "columns": "predicted",
            "matrix": [[tn, fp], [fn, tp]],
            "true_uninfected_predicted_uninfected": tn,
            "true_uninfected_predicted_parasitized": fp,
            "true_parasitized_predicted_uninfected": fn,
            "true_parasitized_predicted_parasitized": tp,
        },
        "samples": int(len(y_true)),
    }


def require_gpu() -> dict:
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise RuntimeError(
            "TensorFlow cannot see a GPU. Full training is stopped instead of switching to the CPU."
        )
    details = tf.config.experimental.get_device_details(gpus[0])
    with tf.device("/GPU:0"):
        value = tf.matmul(tf.ones((64, 64)), tf.ones((64, 64)))
    if "GPU" not in value.device.upper():
        raise RuntimeError(f"The test operation ran on {value.device}, not on the GPU.")
    memory = {}
    try:
        memory = tf.config.experimental.get_memory_info("GPU:0")
    except Exception as error:  # memory information is optional
        memory = {"unavailable": str(error)}
    return {
        "gpu_devices": [gpu.name for gpu in gpus],
        "gpu_name": details.get("device_name"),
        "compute_capability": list(details.get("compute_capability", [])),
        "test_operation_device": value.device,
        "memory_growth": [
            tf.config.experimental.get_memory_growth(gpu) for gpu in gpus
        ],
        "memory_info_bytes_at_start": memory,
    }


def environment_record() -> dict:
    import importlib.metadata as metadata

    packages = {}
    for name in (
        "tensorflow",
        "keras",
        "numpy",
        "nvidia-cublas-cu12",
        "nvidia-cuda-runtime-cu12",
        "nvidia-cudnn-cu12",
        "nvidia-cuda-nvcc-cu12",
        "nvidia-cuda-cupti-cu12",
    ):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "executable": sys.executable,
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "packages": packages,
        "tensorflow_built_with_cuda": bool(tf.test.is_built_with_cuda()),
    }


def callbacks(name: str) -> list:
    checkpoint_path = CHECKPOINT_DIR / name / "best.keras"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor=CONFIG["checkpoint"]["monitor"],
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor=CONFIG["early_stopping"]["monitor"],
            patience=CONFIG["early_stopping"]["patience"],
            restore_best_weights=True,
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=CONFIG["reduce_learning_rate"]["monitor"],
            factor=CONFIG["reduce_learning_rate"]["factor"],
            patience=CONFIG["reduce_learning_rate"]["patience"],
            min_lr=CONFIG["reduce_learning_rate"]["min_lr"],
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(EXPERIMENT_DIR / name / "history.csv")),
        tf.keras.callbacks.TerminateOnNaN(),
    ]


def evaluate_validation(model: tf.keras.Model, validation_data: tf.data.Dataset) -> tuple[dict, np.ndarray]:
    expected = dp.validation_labels()
    observed = dp.labels_from_dataset(validation_data)
    if not np.array_equal(expected, observed):
        raise RuntimeError("Validation labels from the dataset differ from validation.csv order.")
    scores = model.predict(validation_data, verbose=0).reshape(-1)
    if len(scores) != len(expected):
        raise RuntimeError("The number of validation predictions differs from the number of labels.")
    return binary_metrics(expected, scores), scores


def train_one(name: str, train_data, validation_data, force: bool) -> dict:
    run_dir = EXPERIMENT_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"
    checkpoint_path = CHECKPOINT_DIR / name / "best.keras"
    if result_path.is_file() and checkpoint_path.is_file() and not force:
        print(f"{name}: loading the saved run from {result_path.relative_to(md.PROJECT_ROOT)}")
        return json.loads(result_path.read_text(encoding="utf-8"))

    dp.set_seeds(CONFIG["seed"])
    learning_rate = CONFIG["learning_rates"][name]
    model = model_lib.build_model(name, learning_rate)
    counts = model_lib.parameter_counts(model)

    started = datetime.now(timezone.utc)
    start = time.perf_counter()
    history = model.fit(
        train_data,
        validation_data=validation_data,
        epochs=CONFIG["max_epochs"],
        callbacks=callbacks(name),
        verbose=2,
        shuffle=False,  # The training dataset shuffles itself.
    )
    duration = time.perf_counter() - start

    # Reload the checkpoint selected by validation loss and evaluate it.
    best_model = tf.keras.models.load_model(
        checkpoint_path,
        custom_objects={"ResNet50Preprocess": model_lib.ResNet50Preprocess},
    )
    metrics, scores = evaluate_validation(best_model, validation_data)
    history_dict = {key: [float(value) for value in values] for key, values in history.history.items()}
    (run_dir / "history.json").write_text(json.dumps(history_dict, indent=2) + "\n", encoding="utf-8")
    np.save(run_dir / "validation_scores.npy", scores)

    best_epoch = int(np.argmin(history_dict["val_loss"])) + 1
    result = {
        "model": name,
        "started_utc": started.isoformat(),
        "training_seconds": duration,
        "training_minutes": duration / 60.0,
        "epochs_completed": len(history_dict["loss"]),
        "best_epoch_by_val_loss": best_epoch,
        "best_epoch_val_loss": history_dict["val_loss"][best_epoch - 1],
        "best_epoch_val_accuracy": history_dict["val_accuracy"][best_epoch - 1],
        "final_epoch_train_accuracy": history_dict["accuracy"][-1],
        "final_epoch_val_accuracy": history_dict["val_accuracy"][-1],
        "learning_rate": learning_rate,
        "parameters": counts,
        "checkpoint": checkpoint_path.relative_to(md.PROJECT_ROOT).as_posix(),
        "checkpoint_size_bytes": checkpoint_path.stat().st_size,
        "checkpoint_size_mib": checkpoint_path.stat().st_size / (1024 ** 2),
        "validation_metrics": metrics,
        "split_file_sha256": {
            split: dp.split_file_hash(split) for split in ("train", "validation")
        },
        "test_split_used": False,
        "history": history_dict,
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    keras.backend.clear_session()
    return result


def write_comparison(results: list[dict]) -> None:
    rows = []
    for result in results:
        metrics = result["validation_metrics"]
        matrix = metrics["confusion_matrix"]["matrix"]
        rows.append({
            "model": result["model"],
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
        })
    with (EXPERIMENT_DIR / "validation_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (EXPERIMENT_DIR / "validation_comparison.json").write_text(
        json.dumps({"evaluation_split": "validation", "test_split_used": False, "models": rows}, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(model_lib.MODEL_NAMES), choices=model_lib.MODEL_NAMES)
    parser.add_argument("--force", action="store_true", help="Train again even if a saved run exists.")
    parser.add_argument("--batch-size", type=int, default=CONFIG["batch_size"])
    args = parser.parse_args()

    CONFIG["batch_size"] = args.batch_size
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    gpu = require_gpu()
    environment = environment_record()

    verification_path = md.PROJECT_ROOT / "outputs" / "audit" / "phase4_split_verification.json"
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    if not verification["passed"]:
        raise RuntimeError("The frozen split verification failed. Training is stopped.")
    current_hashes = {
        f"data/splits/{name}.csv": dp.split_file_hash(name) for name in md.SPLIT_NAMES
    }
    if current_hashes != verification["split_file_sha256"]:
        raise RuntimeError("Split files differ from the verified frozen split. Training is stopped.")

    dp.set_seeds(CONFIG["seed"])
    train_data = dp.build_dataset("train", batch_size=args.batch_size, augment=True)
    validation_data = dp.build_dataset("validation", batch_size=args.batch_size, augment=False)

    images, labels = next(iter(train_data.take(1)))
    small_batch = {
        "shape": list(images.shape),
        "dtype": images.dtype.name,
        "min": float(tf.reduce_min(images)),
        "max": float(tf.reduce_max(images)),
        "labels": sorted({int(value) for value in labels.numpy()}),
    }
    print("Small training batch:", small_batch)

    config_record = {
        "configuration": CONFIG,
        "environment": environment,
        "gpu": gpu,
        "small_training_batch": small_batch,
        "split_file_sha256": current_hashes,
        "reproducibility_note": (
            "Seeds are fixed for Python, NumPy, and TensorFlow. GPU operations can "
            "still differ slightly between runs and environments."
        ),
    }
    (EXPERIMENT_DIR / "experiment_config.json").write_text(
        json.dumps(config_record, indent=2) + "\n", encoding="utf-8"
    )

    results = []
    for name in args.models:
        print(f"\n=== {name} ===", flush=True)
        try:
            results.append(train_one(name, train_data, validation_data, args.force))
        except tf.errors.ResourceExhaustedError as error:
            raise RuntimeError(f"{name} ran out of GPU memory: {error}") from error

    available = []
    for name in model_lib.MODEL_NAMES:
        path = EXPERIMENT_DIR / name / "result.json"
        if path.is_file():
            available.append(json.loads(path.read_text(encoding="utf-8")))
    if available:
        write_comparison(available)
    for result in available:
        metrics = result["validation_metrics"]
        print(
            f"{result['model']}: validation accuracy={metrics['accuracy']:.4f} "
            f"precision={metrics['precision_parasitized']:.4f} "
            f"recall={metrics['recall_parasitized']:.4f} "
            f"f1={metrics['f1_parasitized']:.4f} auc={metrics['roc_auc']:.4f} "
            f"time={result['training_minutes']:.1f} min"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
