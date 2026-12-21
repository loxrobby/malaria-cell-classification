"""Phase 6: freeze the selected model, evaluate it once on the test set, and export it.

Commands, run from the project root in the WSL TensorFlow environment:

    python src/phase6.py select
    python src/phase6.py evaluate
    python src/phase6.py groups
    python src/phase6.py export
    python src/phase6.py check-reload --model model/final_model.keras --device cpu

``select`` uses training and validation records and validation images only.
It writes ``outputs/experiments/phase6/model_selection.json`` before any test
image is used for model evaluation.

``evaluate`` refuses to read test images unless that selection record exists
and still matches the fixed checkpoint, threshold, and split hashes. It also
refuses to overwrite an existing test evaluation.

The development pipeline in ``src/data_pipeline.py`` continues to refuse the
test split. Only this final-evaluation entry point reads test images for
prediction, and only after the selection record is fixed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PHASE6 = ROOT / "outputs" / "experiments" / "phase6"
SELECTION_PATH = PHASE6 / "model_selection.json"
PRECHECK_PATH = PHASE6 / "pre_evaluation_checks.json"
TEST_METRICS_PATH = PHASE6 / "test_metrics.json"
TEST_PREDICTIONS_PATH = PHASE6 / "test_predictions.csv"
TEST_SCORES_PATH = PHASE6 / "test_scores.npy"
GROUP_METRICS_PATH = PHASE6 / "test_group_metrics.csv"
GROUP_SUMMARY_PATH = PHASE6 / "test_group_summary.json"
FINAL_MODEL_PATH = ROOT / "model" / "final_model.keras"
METADATA_PATH = ROOT / "model" / "model_metadata.json"
RELOAD_PATH = PHASE6 / "final_model_reload_checks.json"

SOURCE_CHECKPOINT = "outputs/checkpoints/custom_cnn/best.keras"
SOURCE_VALIDATION_SCORES = "outputs/experiments/custom_cnn/validation_scores.npy"
THRESHOLD = 0.35
SCORE_TOLERANCE = 0.01
CLASS_MAPPING = {"0": "Uninfected", "1": "Parasitized"}
EXPECTED_SPLIT_SHA256 = {
    "data/splits/train.csv": "e64f1ae3e92a25a16c34c11bc8c9532874a4a9599568cade99ca87be4d89aae4",
    "data/splits/validation.csv": "bb01f7f73cd1b6cd9c8a1e22b21e400e41eba7422046f474d80396eec8def8f1",
    "data/splits/test.csv": "9e307a1ba6837faca5f784cda832e605dd43310ed9009dcc7f3689988cc7a704",
}
EXPECTED_CHECKPOINT_SHA256 = "4c9f57034d5258d96676178747eb9aed89296e3954d49d1b0f27ed71d4c7bec4"
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 42

PREPROCESSING_CONTRACT = {
    "decode": "Decode the PNG as RGB with 3 channels.",
    "resize": "Resize to 224 x 224 with bilinear interpolation, TensorFlow tf.image.resize, antialias=False.",
    "aspect_ratio": "Resizing a non-square image to a square changes its aspect ratio, as during training and validation.",
    "input_to_model": "Float32 RGB tensor shaped (batch, 224, 224, 3), pixel values from 0 to 255.",
    "embedded_preprocessing": "The first model layer, scale_to_0_1, is Rescaling(1/255) and divides the input by 255 once, giving values from 0 to 1.",
    "external_scaling": "Do not divide by 255 before calling the model. The model performs that division itself.",
    "augmentation": "No random augmentation during validation, test, or inference.",
    "inference_mode": "Call the model with predict or with training=False, so dropout is inactive and batch normalization uses its stored statistics.",
    "output": "One sigmoid score from 0 to 1. Higher scores indicate stronger model evidence for the parasitized class.",
    "decision_rule": "score >= 0.35 means Parasitized (1). score < 0.35 means Uninfected (0).",
    "score_interpretation": "The score is the model's sigmoid output. It is not a clinically calibrated probability.",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def split_hashes() -> dict[str, str]:
    return {name: sha256_file(ROOT / name) for name in EXPECTED_SPLIT_SHA256}


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    """Area under the ROC curve from the Mann-Whitney rank statistic, with tied scores averaged."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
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
    scores = np.asarray(scores, dtype=float).reshape(-1)
    predicted = (scores >= threshold).astype(int)
    tn = int(((y_true == 0) & (predicted == 0)).sum())
    fp = int(((y_true == 0) & (predicted == 1)).sum())
    fn = int(((y_true == 1) & (predicted == 0)).sum())
    tp = int(((y_true == 1) & (predicted == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "decision_rule": f"score >= {threshold} is predicted Parasitized (1)",
        "accuracy": (tp + tn) / len(y_true),
        "precision_parasitized": precision,
        "recall_parasitized": recall,
        "f1_parasitized": f1,
        "roc_auc": roc_auc(y_true, scores),
        "confusion_matrix": {
            "labels": ["Uninfected (0)", "Parasitized (1)"],
            "rows": "actual class",
            "columns": "predicted class",
            "matrix": [[tn, fp], [fn, tp]],
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
            "true_uninfected_predicted_uninfected": tn,
            "true_uninfected_predicted_parasitized": fp,
            "true_parasitized_predicted_uninfected": fn,
            "true_parasitized_predicted_parasitized": tp,
        },
        "samples": int(len(y_true)),
    }


def predict_classes(scores: np.ndarray, threshold: float = THRESHOLD) -> np.ndarray:
    return (np.asarray(scores, dtype=float).reshape(-1) >= threshold).astype(int)


def load_tensorflow():
    import tensorflow as tf

    import data_pipeline as dp

    dp.enable_gpu_memory_growth()
    return tf, dp


def environment_record(tf, device_request: str) -> dict:
    import keras
    import importlib.metadata as metadata

    gpus = tf.config.list_physical_devices("GPU")
    gpu_names = []
    for gpu in gpus:
        try:
            gpu_names.append(tf.config.experimental.get_device_details(gpu).get("device_name"))
        except Exception:
            gpu_names.append(gpu.name)
    logical = [device.name for device in tf.config.list_logical_devices()]
    return {
        "device_request": device_request,
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "numpy": np.__version__,
        "visible_gpu_devices": [gpu.name for gpu in gpus],
        "gpu_names": gpu_names,
        "logical_devices": logical,
        "inference_device": "GPU" if gpus else "CPU",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def dataset_from_rows(tf, dp, rows: list[dict], batch_size: int = 32):
    paths = [str(ROOT / row["relative_path"]) for row in rows]
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.float32)
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    dataset = dataset.map(
        lambda path, label: (dp.decode_and_resize(path), label),
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=True,
    )
    return dataset.batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)


def labels_of(dataset) -> np.ndarray:
    return np.concatenate([labels.numpy() for _, labels in dataset]).astype(np.int32)


def model_structure(model) -> dict:
    names = [layer.name for layer in model.layers]
    classes = [layer.__class__.__name__ for layer in model.layers]
    random_layers = [
        layer.name for layer in model.layers
        if layer.__class__.__name__.startswith("Random")
    ]
    preprocessing_layers = [
        name for name in names
        if name in {"scale_to_0_1", "mobilenetv2_preprocess", "resnet50_preprocess"}
    ]
    scaling = model.get_layer("scale_to_0_1") if "scale_to_0_1" in names else None
    output_layer = model.layers[-1]
    return {
        "model_name": model.name,
        "input_shape": list(model.input_shape),
        "output_shape": list(model.output_shape),
        "input_layer_name": model.layers[0].name,
        "layer_names": names,
        "layer_classes": classes,
        "preprocessing_layers": preprocessing_layers,
        "scaling_factor": float(scaling.scale) if scaling is not None else None,
        "scaling_offset": float(scaling.offset) if scaling is not None else None,
        "random_augmentation_layers": random_layers,
        "dropout_layers": [layer.name for layer in model.layers if layer.__class__.__name__ == "Dropout"],
        "output_layer_name": output_layer.name,
        "output_activation": getattr(getattr(output_layer, "activation", None), "__name__", None),
        "optimizer_present_after_load": getattr(model, "optimizer", None) is not None,
        "total_parameters": int(model.count_params()),
    }


def compare_scores(reference: np.ndarray, candidate: np.ndarray, threshold: float = THRESHOLD) -> dict:
    reference = np.asarray(reference, dtype=float).reshape(-1)
    candidate = np.asarray(candidate, dtype=float).reshape(-1)
    difference = np.abs(reference - candidate)
    changed = np.flatnonzero(predict_classes(reference, threshold) != predict_classes(candidate, threshold))
    changed_half = np.flatnonzero(predict_classes(reference, 0.5) != predict_classes(candidate, 0.5))
    return {
        "samples": int(len(reference)),
        "maximum_absolute_score_difference": float(difference.max()) if len(difference) else None,
        "mean_absolute_score_difference": float(difference.mean()) if len(difference) else None,
        "median_absolute_score_difference": float(np.median(difference)) if len(difference) else None,
        "tolerance": SCORE_TOLERANCE,
        "within_tolerance": bool(difference.max() <= SCORE_TOLERANCE) if len(difference) else False,
        "changed_classes_at_threshold_0_35": int(len(changed)),
        "changed_classes_at_threshold_0_5": int(len(changed_half)),
        "reference_scores_of_changed_classes_at_0_35": [float(reference[index]) for index in changed],
    }


def require_selection() -> dict:
    if not SELECTION_PATH.is_file():
        raise RuntimeError(
            "The fixed model-selection record is missing. Run `python src/phase6.py select` "
            "before the final test evaluation."
        )
    selection = read_json(SELECTION_PATH)
    problems = []
    if selection.get("checkpoint") != SOURCE_CHECKPOINT:
        problems.append("checkpoint path differs from the fixed selection")
    if selection.get("threshold") != THRESHOLD:
        problems.append("threshold differs from 0.35")
    if selection.get("class_mapping") != CLASS_MAPPING:
        problems.append("class mapping differs")
    checkpoint_hash = sha256_file(ROOT / SOURCE_CHECKPOINT)
    if selection.get("checkpoint_sha256") != checkpoint_hash:
        problems.append("checkpoint SHA-256 differs from the selection record")
    if checkpoint_hash != EXPECTED_CHECKPOINT_SHA256:
        problems.append("checkpoint SHA-256 differs from the Phase 5 record")
    current = split_hashes()
    if current != EXPECTED_SPLIT_SHA256 or selection.get("split_sha256") != EXPECTED_SPLIT_SHA256:
        problems.append("split hashes differ from the frozen hashes")
    if selection.get("test_images_loaded_for_model_evaluation_before_this_record") is not False:
        problems.append("selection record does not state that test images were unused before selection")
    if problems:
        raise RuntimeError("Selection record check failed: " + "; ".join(problems))
    return selection


def command_select() -> int:
    if TEST_METRICS_PATH.exists() or TEST_PREDICTIONS_PATH.exists():
        raise RuntimeError("Test evaluation outputs already exist. The selection record is not rewritten after test evaluation.")
    if SELECTION_PATH.exists():
        raise RuntimeError(f"Selection record already exists: {SELECTION_PATH}. It is not overwritten.")

    started = utc_now()
    failures: list[str] = []
    checks: dict = {"started_utc": started}

    hashes = split_hashes()
    checks["split_sha256"] = hashes
    checks["split_hashes_match_frozen"] = hashes == EXPECTED_SPLIT_SHA256
    if hashes != EXPECTED_SPLIT_SHA256:
        failures.append("Split hashes differ from the frozen Phase 4 hashes.")

    import malaria_data as md
    import verify_frozen_split

    inventory = md.inventory_raw_files()
    mappings, _ = md.load_mappings()
    coverage = md.check_mapping_coverage(inventory, mappings)
    checks["mapping_coverage"] = {
        "passed": coverage["passed"],
        "failures": coverage["failures"],
        "classes": {
            name: {
                "local_png_files": item["local_png_files"],
                "local_png_files_mapped_exactly_once": item["local_png_files_mapped_exactly_once"],
                "local_png_files_without_mapping": len(item["local_png_files_without_mapping"]),
                "mapped_filenames_missing_from_disk": len(item["mapped_filenames_missing_from_disk"]),
            }
            for name, item in coverage["classes"].items()
        },
    }
    if not coverage["passed"]:
        failures.append("Mapping coverage failed.")

    splits = md.load_saved_splits()
    manifest = md.read_csv(md.project_path(md.METADATA_DIR / "dataset_manifest.csv"))
    leakage = md.run_leakage_checks(splits, manifest, inventory)
    checks["leakage"] = {
        "passed": leakage["passed"],
        "checks": {item["check"]: item["passed"] for item in leakage["checks"]},
    }
    if not leakage["passed"]:
        failures.append("Leakage checks failed.")

    verification = verify_frozen_split.verify()
    checks["independent_split_verification"] = {
        "passed": verification["passed"],
        "failures": verification["failures"],
        "composition": verification.get("composition"),
        "split_file_sha256": verification.get("split_file_sha256"),
    }
    if not verification["passed"]:
        failures.append("Independent split verification failed.")

    tf, dp = load_tensorflow()
    import malaria_data

    guard = {}
    try:
        dp.load_split_rows("test")
        guard["test_rows_refused"] = False
    except ValueError as error:
        guard["test_rows_refused"] = True
        guard["test_rows_refusal"] = str(error)
    try:
        dp.build_dataset("test", augment=False, use_cache=False)
        guard["test_dataset_refused"] = False
    except ValueError as error:
        guard["test_dataset_refused"] = True
        guard["test_dataset_refusal"] = str(error)
    checks["development_pipeline_test_guard"] = guard
    if not (guard["test_rows_refused"] and guard["test_dataset_refused"]):
        failures.append("The development pipeline did not refuse the test split.")

    checkpoint = ROOT / SOURCE_CHECKPOINT
    checks["checkpoint_exists"] = checkpoint.is_file()
    if not checkpoint.is_file():
        failures.append("Selected checkpoint is missing.")
        write_json(PRECHECK_PATH, {"passed": False, "failures": failures, "checks": checks})
        print("Pre-evaluation checks failed:", failures)
        return 1
    checkpoint_hash = sha256_file(checkpoint)
    checks["checkpoint_sha256"] = checkpoint_hash
    checks["checkpoint_size_bytes"] = checkpoint.stat().st_size
    checks["checkpoint_matches_phase5_hash"] = checkpoint_hash == EXPECTED_CHECKPOINT_SHA256
    if checkpoint_hash != EXPECTED_CHECKPOINT_SHA256:
        failures.append("Selected checkpoint hash differs from the Phase 5 record.")

    model = tf.keras.models.load_model(checkpoint)
    structure = model_structure(model)
    checks["model_loaded"] = True
    checks["model_structure"] = structure
    if structure["preprocessing_layers"] != ["scale_to_0_1"]:
        failures.append("The selected model does not contain exactly one documented preprocessing layer, scale_to_0_1.")
    if structure["scaling_factor"] is None or abs(structure["scaling_factor"] - 1.0 / 255.0) > 1e-9:
        failures.append("The scaling layer factor is not 1/255.")
    if structure["scaling_offset"] not in (0, 0.0):
        failures.append("The scaling layer has a nonzero offset.")
    if structure["random_augmentation_layers"]:
        failures.append("The selected model contains random augmentation layers.")
    if structure["input_shape"] != [None, 224, 224, 3] or structure["output_shape"] != [None, 1]:
        failures.append("Model input or output shape differs from the documented shape.")
    if structure["output_activation"] != "sigmoid" or structure["output_layer_name"] != "parasitized_probability":
        failures.append("Output layer is not the sigmoid parasitized score.")

    validation_rows = dp.load_split_rows("validation")
    validation_data = dp.build_dataset("validation", batch_size=32, augment=False)
    labels = np.asarray([int(row["label"]) for row in validation_rows], dtype=np.int32)
    if not np.array_equal(labels_of(validation_data), labels):
        failures.append("Validation dataset order differs from validation.csv.")

    label_problems = [
        row["relative_path"] for row in validation_rows
        if int(row["label"]) != (0 if row["class_name"] == "Uninfected" else 1)
    ]
    checks["labels"] = {
        "class_labels": malaria_data.CLASS_LABELS,
        "validation_rows_inconsistent_with_class_name": len(label_problems),
        "expected": CLASS_MAPPING,
    }
    if malaria_data.CLASS_LABELS != {"Uninfected": 0, "Parasitized": 1} or label_problems:
        failures.append("Label mapping differs from 0 = Uninfected and 1 = Parasitized.")

    images, _ = next(iter(validation_data))
    processed = model.get_layer("scale_to_0_1")(images).numpy()
    preprocessing_difference = float(np.max(np.abs(processed - images.numpy() / 255.0)))
    input_min = float(tf.reduce_min(images))
    input_max = float(tf.reduce_max(images))
    checks["preprocessing"] = {
        "validation_input_minimum": input_min,
        "validation_input_maximum": input_max,
        "maximum_difference_between_layer_output_and_input_divided_by_255": preprocessing_difference,
        "processed_minimum": float(processed.min()),
        "processed_maximum": float(processed.max()),
        "preprocessing_layer_count": len(structure["preprocessing_layers"]),
    }
    if preprocessing_difference > 1e-6 or input_min < 0 or input_max > 255:
        failures.append("Embedded preprocessing does not match division by 255 on inputs in 0 to 255.")

    inference_a = model(images, training=False).numpy().reshape(-1)
    inference_b = model(images, training=False).numpy().reshape(-1)
    predicted_batch = model.predict(images, verbose=0).reshape(-1)
    dropout_difference = float(np.max(np.abs(inference_a - inference_b)))
    predict_difference = float(np.max(np.abs(inference_a - predicted_batch)))
    checks["deterministic_inference"] = {
        "repeated_call_training_false_maximum_difference": dropout_difference,
        "call_training_false_vs_predict_maximum_difference": predict_difference,
        "random_augmentation_layers_in_model": structure["random_augmentation_layers"],
        "dropout_layers": structure["dropout_layers"],
        "validation_dataset_augmentation": False,
    }
    if dropout_difference != 0.0 or predict_difference > SCORE_TOLERANCE:
        failures.append("Inference on validation images was not deterministic.")

    scores = model.predict(validation_data, verbose=0).reshape(-1)
    repeated = model.predict(validation_data, verbose=0).reshape(-1)
    saved = np.load(ROOT / SOURCE_VALIDATION_SCORES).reshape(-1)
    reproduction = compare_scores(saved, scores, THRESHOLD)
    reproduction["repeated_prediction_maximum_difference"] = float(np.max(np.abs(scores - repeated)))
    reproduction["saved_scores_file"] = SOURCE_VALIDATION_SCORES
    reproduction["saved_validation_metrics_at_0_35"] = binary_metrics(labels, saved, THRESHOLD)
    reproduction["reloaded_validation_metrics_at_0_35"] = binary_metrics(labels, scores, THRESHOLD)
    checks["validation_reproduction"] = reproduction
    if not reproduction["within_tolerance"]:
        failures.append("Validation predictions differ from the saved scores beyond the tolerance of 0.01.")
    if reproduction["changed_classes_at_threshold_0_35"]:
        failures.append("Reloaded validation class decisions at threshold 0.35 differ from the saved validation scores.")

    mean_uninfected = float(scores[labels == 0].mean())
    mean_parasitized = float(scores[labels == 1].mean())
    checks["threshold_direction"] = {
        "mean_score_uninfected_validation": mean_uninfected,
        "mean_score_parasitized_validation": mean_parasitized,
        "higher_score_associated_with_parasitized": mean_parasitized > mean_uninfected,
        "rule": "score >= 0.35 is classified as Parasitized (1)",
    }
    if mean_parasitized <= mean_uninfected:
        failures.append("Higher scores are not associated with the parasitized class on validation data.")

    recommendation = read_json(ROOT / "outputs/experiments/phase5/candidate_recommendation.json")
    threshold_rows = read_csv(ROOT / "outputs/experiments/phase5/threshold_analysis.csv")
    recorded = next(
        row for row in threshold_rows
        if row["model"] == "custom_cnn" and abs(float(row["threshold"]) - 0.35) < 1e-12
    )
    checks["phase5_record_verification"] = {
        "recommended_candidate": recommendation["recommended_candidate"],
        "recommended_checkpoint": recommendation["recommended_checkpoint"],
        "proposed_threshold": recommendation["proposed_threshold"],
        "phase5_test_split_used": recommendation["test_split_used"],
        "validation_at_0_35": {
            "accuracy": float(recorded["accuracy"]),
            "precision_parasitized": float(recorded["precision_parasitized"]),
            "recall_parasitized": float(recorded["recall_parasitized"]),
            "f1_parasitized": float(recorded["f1_parasitized"]),
        },
    }
    if (
        recommendation["recommended_candidate"] != "custom_cnn"
        or recommendation["recommended_checkpoint"] != SOURCE_CHECKPOINT
        or float(recommendation["proposed_threshold"]) != THRESHOLD
    ):
        failures.append("Phase 5 recommendation differs from the requested selection.")

    checks["environment"] = environment_record(tf, "default")
    checks["finished_utc"] = utc_now()
    passed = not failures
    write_json(PRECHECK_PATH, {
        "phase": 6,
        "passed": passed,
        "failures": failures,
        "test_images_loaded_for_model_evaluation": False,
        "checks": checks,
    })
    if not passed:
        print("Pre-evaluation checks failed. Selection record was not written.")
        for failure in failures:
            print("-", failure)
        return 1

    validation_metrics = reproduction["saved_validation_metrics_at_0_35"]
    selection = {
        "phase": 6,
        "record": "Fixed model selection, written before final test evaluation",
        "selection_timestamp_utc": utc_now(),
        "model": "custom_cnn",
        "architecture": "Phase 4 custom CNN trained with baseline augmentation, with embedded preprocessing layer scale_to_0_1",
        "checkpoint": SOURCE_CHECKPOINT,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_size_bytes": checkpoint.stat().st_size,
        "threshold": THRESHOLD,
        "decision_rule": "score >= 0.35 means Parasitized (1); score < 0.35 means Uninfected (0)",
        "class_mapping": CLASS_MAPPING,
        "split_sha256": hashes,
        "preprocessing_contract": PREPROCESSING_CONTRACT,
        "input": {
            "color": "RGB",
            "height": 224,
            "width": 224,
            "channels": 3,
            "pixel_range": "0 to 255",
            "dtype": "float32",
        },
        "selection_rationale": [
            "On validation data at threshold 0.35, the custom CNN achieved accuracy "
            f"{validation_metrics['accuracy']:.4f}, parasitized recall {validation_metrics['recall_parasitized']:.4f}, "
            f"and parasitized F1 {validation_metrics['f1_parasitized']:.4f}.",
            f"Its checkpoint is {checkpoint.stat().st_size:,} bytes, approximately 2.95 MiB.",
            "It is relatively simple to explain and suitable for a lightweight deployment.",
            "Fine-tuned ResNet50 had higher validation accuracy at threshold 0.5, 96.40%, but lower parasitized recall at that threshold, 94.34%, and a checkpoint of 214,678,648 bytes containing optimizer state.",
            "The threshold was chosen using validation data by the Phase 5 selection rule and may overfit that set.",
        ],
        "validation_results_used_for_selection": {
            "split": "validation",
            "threshold": THRESHOLD,
            "accuracy": validation_metrics["accuracy"],
            "precision_parasitized": validation_metrics["precision_parasitized"],
            "recall_parasitized": validation_metrics["recall_parasitized"],
            "f1_parasitized": validation_metrics["f1_parasitized"],
            "roc_auc": validation_metrics["roc_auc"],
            "source": "outputs/experiments/phase5/threshold_analysis.csv and outputs/experiments/custom_cnn/validation_scores.npy",
        },
        "phase5_recommendation": "outputs/experiments/phase5/candidate_recommendation.json",
        "pre_evaluation_checks": "outputs/experiments/phase6/pre_evaluation_checks.json",
        "score_tolerance_for_validation_reproduction": SCORE_TOLERANCE,
        "test_images_loaded_for_model_evaluation_before_this_record": False,
        "change_policy": "After test results are seen, the model, threshold, preprocessing, and test split are not changed in response to those results.",
    }
    write_json(SELECTION_PATH, selection)
    selection_hash = sha256_file(SELECTION_PATH)
    print("Pre-evaluation checks passed.")
    print("Selection record:", SELECTION_PATH.relative_to(ROOT).as_posix())
    print("Selection record SHA-256:", selection_hash)
    print("Selection timestamp UTC:", selection["selection_timestamp_utc"])
    print("Checkpoint SHA-256:", checkpoint_hash)
    print(json.dumps(reproduction["reloaded_validation_metrics_at_0_35"], indent=2))
    print("Validation reproduction maximum absolute difference:", reproduction["maximum_absolute_score_difference"])
    return 0


def command_evaluate() -> int:
    selection = require_selection()
    if TEST_METRICS_PATH.exists() or TEST_PREDICTIONS_PATH.exists() or TEST_SCORES_PATH.exists():
        raise RuntimeError(
            "Final test evaluation outputs already exist. They are not overwritten, "
            "so the test set is not evaluated again."
        )

    evaluation_started = utc_now()
    selection_hash = sha256_file(SELECTION_PATH)
    tf, dp = load_tensorflow()

    # Read the frozen test manifest only here, after the selection record has been verified.
    test_rows = read_csv(ROOT / "data/splits/test.csv")
    if any(row["split"] != "test" for row in test_rows):
        raise RuntimeError("data/splits/test.csv contains rows from another split.")
    for row in test_rows:
        expected = 0 if row["class_name"] == "Uninfected" else 1
        if int(row["label"]) != expected:
            raise RuntimeError(f"Unexpected label for {row['relative_path']}")

    model = tf.keras.models.load_model(ROOT / SOURCE_CHECKPOINT)
    if sha256_file(ROOT / SOURCE_CHECKPOINT) != selection["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint changed after selection.")

    dataset = dataset_from_rows(tf, dp, test_rows, batch_size=32)
    labels = np.asarray([int(row["label"]) for row in test_rows], dtype=np.int32)
    if not np.array_equal(labels_of(dataset), labels):
        raise RuntimeError("Test dataset order differs from test.csv.")

    inference_started = time.perf_counter()
    scores = model.predict(dataset, verbose=0).reshape(-1)
    inference_seconds = time.perf_counter() - inference_started
    if len(scores) != len(test_rows):
        raise RuntimeError("The number of test scores differs from the number of test rows.")
    if not np.all(np.isfinite(scores)):
        raise RuntimeError("Test scores contain non-finite values.")

    predictions = predict_classes(scores, THRESHOLD)
    metrics = binary_metrics(labels, scores, THRESHOLD)
    evaluation_finished = utc_now()

    PHASE6.mkdir(parents=True, exist_ok=True)
    np.save(TEST_SCORES_PATH, scores.astype(np.float32))
    with TEST_PREDICTIONS_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "row_index", "relative_path", "filename", "class_name", "label",
            "mapping_key", "patient_group_id", "score", "prediction", "predicted_class", "correct",
        ])
        for index, (row, score, prediction) in enumerate(zip(test_rows, scores, predictions)):
            writer.writerow([
                index,
                row["relative_path"],
                row["filename"],
                row["class_name"],
                int(row["label"]),
                row["mapping_key"],
                row["patient_group_id"],
                repr(float(score)),
                int(prediction),
                CLASS_MAPPING[str(int(prediction))],
                bool(int(prediction) == int(row["label"])),
            ])

    mapping_groups = sorted({row["mapping_key"] for row in test_rows})
    patient_groups = sorted({row["patient_group_id"] for row in test_rows})
    result = {
        "phase": 6,
        "evaluation_split": "test",
        "evaluation_count": 1,
        "model": "custom_cnn",
        "checkpoint": SOURCE_CHECKPOINT,
        "checkpoint_sha256": selection["checkpoint_sha256"],
        "selection_record": "outputs/experiments/phase6/model_selection.json",
        "selection_record_sha256": selection_hash,
        "selection_timestamp_utc": selection["selection_timestamp_utc"],
        "evaluation_started_utc": evaluation_started,
        "evaluation_finished_utc": evaluation_finished,
        "selection_recorded_before_evaluation": selection["selection_timestamp_utc"] < evaluation_started,
        "threshold": THRESHOLD,
        "decision_rule": selection["decision_rule"],
        "class_mapping": CLASS_MAPPING,
        "preprocessing_contract": PREPROCESSING_CONTRACT,
        "augmentation": "none",
        "row_order": "data/splits/test.csv file order",
        "batch_size": 32,
        "split_sha256": split_hashes(),
        "test_images": len(test_rows),
        "uninfected_images": int((labels == 0).sum()),
        "parasitized_images": int((labels == 1).sum()),
        "verified_mapping_groups": {
            "canonical_patient_groups": len(patient_groups),
            "original_mapping_keys": len(mapping_groups),
        },
        "metrics": metrics,
        "inference_seconds": inference_seconds,
        "inference_timing_scope": "Time for model.predict over the test dataset, including reading and resizing the test images. Model loading is excluded.",
        "environment": environment_record(tf, "default"),
        "predictions_file": "outputs/experiments/phase6/test_predictions.csv",
        "scores_file": "outputs/experiments/phase6/test_scores.npy",
        "predictions_file_sha256": sha256_file(TEST_PREDICTIONS_PATH),
        "scores_file_sha256": sha256_file(TEST_SCORES_PATH),
        "privacy": "Individual prediction records and group identifiers are stored locally for reproducibility. They are not intended for public display on the website.",
        "test_set_role": "This is the single final evaluation of the fixed model and threshold. These results are not used to change the model, threshold, preprocessing, or test split.",
    }
    write_json(TEST_METRICS_PATH, result)
    plot_confusion_matrix(metrics)
    print(json.dumps({
        "metrics": metrics,
        "test_images": len(test_rows),
        "groups": result["verified_mapping_groups"],
        "inference_seconds": inference_seconds,
        "device": result["environment"]["inference_device"],
        "selection_timestamp_utc": selection["selection_timestamp_utc"],
        "evaluation_started_utc": evaluation_started,
    }, indent=2))
    return 0


def plot_confusion_matrix(metrics: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = np.asarray(metrics["confusion_matrix"]["matrix"])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    image = ax.imshow(matrix, cmap="Blues")
    labels = ["Uninfected (0)", "Parasitized (1)"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Final test confusion matrix\nCustom CNN, threshold {THRESHOLD}")
    names = [["True negative", "False positive"], ["False negative", "True positive"]]
    threshold_color = matrix.max() / 2
    for row in range(2):
        for column in range(2):
            ax.text(
                column,
                row,
                f"{names[row][column]}\n{matrix[row, column]:,}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold_color else "black",
            )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(ROOT / "outputs/figures/phase6_test_confusion_matrix.png", dpi=150)
    plt.close(fig)


def ratio(numerator: int, denominator: int):
    if denominator == 0:
        return None
    return numerator / denominator


def distribution(values) -> dict:
    values = np.asarray([value for value in values if value is not None], dtype=float)
    if values.size == 0:
        return {"groups": 0}
    quantiles = np.quantile(values, [0.25, 0.5, 0.75])
    return {
        "groups": int(values.size),
        "mean": float(values.mean()),
        "minimum": float(values.min()),
        "first_quartile": float(quantiles[0]),
        "median": float(quantiles[1]),
        "third_quartile": float(quantiles[2]),
        "maximum": float(values.max()),
    }


def cluster_bootstrap(frame_groups: list[dict]) -> dict:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    count = len(frame_groups)
    samples = {"accuracy": [], "recall_parasitized": [], "precision_parasitized": [], "f1_parasitized": [], "specificity_uninfected": []}
    skipped = 0
    for _ in range(BOOTSTRAP_REPLICATES):
        chosen = rng.integers(0, count, size=count)
        tn = sum(frame_groups[index]["tn"] for index in chosen)
        fp = sum(frame_groups[index]["fp"] for index in chosen)
        fn = sum(frame_groups[index]["fn"] for index in chosen)
        tp = sum(frame_groups[index]["tp"] for index in chosen)
        total = tn + fp + fn + tp
        if tp + fn == 0 or tn + fp == 0 or tp + fp == 0:
            skipped += 1
            continue
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        samples["accuracy"].append((tp + tn) / total)
        samples["recall_parasitized"].append(recall)
        samples["precision_parasitized"].append(precision)
        samples["f1_parasitized"].append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
        samples["specificity_uninfected"].append(tn / (tn + fp))
    intervals = {}
    for name, values in samples.items():
        array = np.asarray(values)
        low, high = np.quantile(array, [0.025, 0.975])
        intervals[name] = {"lower_2_5_percent": float(low), "upper_97_5_percent": float(high), "replicates_used": int(array.size)}
    return {
        "method": (
            "Percentile cluster bootstrap. Each replicate samples the test canonical patient groups "
            "with replacement, keeping every image of a sampled group, and recomputes the pooled "
            "image-level metric. Groups are the resampling units, so images from the same group are "
            "not treated as independent patients."
        ),
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "resampling_unit": "canonical patient group",
        "groups": count,
        "replicates_skipped_for_missing_class_or_predictions": skipped,
        "interval": "2.5th and 97.5th percentiles",
        "intervals": intervals,
        "limitation": (
            "The interval describes resampling variation among the groups in this one test split. "
            "It is not clinical validation, and it depends on the grouping assumptions, including "
            "the uncertainty about the uninfected-only mapping keys."
        ),
    }


def command_groups() -> int:
    require_selection()
    if not TEST_PREDICTIONS_PATH.is_file() or not TEST_METRICS_PATH.is_file():
        raise RuntimeError("Saved test predictions are missing.")
    rows = read_csv(TEST_PREDICTIONS_PATH)
    test_metrics = read_json(TEST_METRICS_PATH)
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["patient_group_id"], []).append(row)

    records = []
    bootstrap_groups = []
    total = len(rows)
    for group in sorted(groups):
        part = groups[group]
        labels = np.asarray([int(row["label"]) for row in part])
        predictions = np.asarray([int(row["prediction"]) for row in part])
        uninfected = int((labels == 0).sum())
        parasitized = int((labels == 1).sum())
        tn = int(((labels == 0) & (predictions == 0)).sum())
        fp = int(((labels == 0) & (predictions == 1)).sum())
        fn = int(((labels == 1) & (predictions == 0)).sum())
        tp = int(((labels == 1) & (predictions == 1)).sum())
        mapping_keys = sorted({row["mapping_key"] for row in part})
        records.append({
            "patient_group_id": group,
            "mapping_keys": len(mapping_keys),
            "images": len(part),
            "share_of_test_images": len(part) / total,
            "uninfected_images": uninfected,
            "parasitized_images": parasitized,
            "accuracy": (tn + tp) / len(part),
            "parasitized_recall": ratio(tp, parasitized),
            "parasitized_recall_status": "applicable" if parasitized else "not applicable: no parasitized images",
            "uninfected_specificity": ratio(tn, uninfected),
            "uninfected_specificity_status": "applicable" if uninfected else "not applicable: no uninfected images",
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
            "errors": fp + fn,
        })
        bootstrap_groups.append({"tn": tn, "fp": fp, "fn": fn, "tp": tp})

    records.sort(key=lambda item: (-item["images"], item["patient_group_id"]))
    with GROUP_METRICS_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        for record in records:
            output = dict(record)
            for key in ("parasitized_recall", "uninfected_specificity"):
                if output[key] is None:
                    output[key] = "not applicable"
            writer.writerow(output)

    sizes = np.asarray([record["images"] for record in records])
    parasitized_total = sum(record["parasitized_images"] for record in records)
    by_parasitized = sorted(records, key=lambda item: (-item["parasitized_images"], item["patient_group_id"]))
    errors = sum(record["errors"] for record in records)
    by_errors = sorted(records, key=lambda item: (-item["errors"], item["patient_group_id"]))
    mapping_keys = {row["mapping_key"] for row in rows}

    def share(items, count, field):
        return sum(item[field] for item in items[:count]) / sum(item[field] for item in items)

    summary = {
        "evaluation_split": "test",
        "source_predictions": "outputs/experiments/phase6/test_predictions.csv",
        "source_predictions_sha256": sha256_file(TEST_PREDICTIONS_PATH),
        "threshold": THRESHOLD,
        "test_images": total,
        "canonical_patient_groups": len(records),
        "original_mapping_keys": len(mapping_keys),
        "groups_with_both_classes": sum(1 for record in records if record["uninfected_images"] and record["parasitized_images"]),
        "groups_with_only_uninfected_images": sum(1 for record in records if record["parasitized_images"] == 0),
        "groups_with_only_parasitized_images": sum(1 for record in records if record["uninfected_images"] == 0),
        "group_image_counts": distribution(sizes),
        "largest_group": {
            "patient_group_id": records[0]["patient_group_id"],
            "images": records[0]["images"],
            "share_of_test_images": records[0]["share_of_test_images"],
            "uninfected_images": records[0]["uninfected_images"],
            "parasitized_images": records[0]["parasitized_images"],
            "accuracy": records[0]["accuracy"],
        },
        "largest_three_groups_share_of_test_images": share(records, 3, "images"),
        "largest_five_groups_share_of_test_images": share(records, 5, "images"),
        "largest_group_share_of_parasitized_test_images": by_parasitized[0]["parasitized_images"] / parasitized_total,
        "largest_three_groups_share_of_parasitized_test_images": share(by_parasitized, 3, "parasitized_images"),
        "largest_group_by_parasitized_images": {
            "patient_group_id": by_parasitized[0]["patient_group_id"],
            "parasitized_images": by_parasitized[0]["parasitized_images"],
        },
        "group_accuracy": distribution([record["accuracy"] for record in records]),
        "image_weighted_mean_of_group_accuracies": float(np.average(
            [record["accuracy"] for record in records], weights=sizes
        )),
        "group_parasitized_recall": {
            **distribution([record["parasitized_recall"] for record in records]),
            "not_applicable_groups": sum(record["parasitized_recall"] is None for record in records),
            "support": "Computed only for groups that contain parasitized images.",
        },
        "group_uninfected_specificity": {
            **distribution([record["uninfected_specificity"] for record in records]),
            "not_applicable_groups": sum(record["uninfected_specificity"] is None for record in records),
            "support": "Computed only for groups that contain uninfected images.",
        },
        "pooled_image_level": {
            "accuracy": test_metrics["metrics"]["accuracy"],
            "recall_parasitized": test_metrics["metrics"]["recall_parasitized"],
            "precision_parasitized": test_metrics["metrics"]["precision_parasitized"],
        },
        "errors": errors,
        "groups_with_most_errors": [
            {
                "patient_group_id": record["patient_group_id"],
                "images": record["images"],
                "errors": record["errors"],
                "share_of_errors": record["errors"] / errors if errors else None,
            }
            for record in by_errors[:3]
        ],
        "groups": [
            {
                key: record[key]
                for key in (
                    "patient_group_id", "images", "uninfected_images", "parasitized_images",
                    "accuracy", "parasitized_recall", "uninfected_specificity", "errors",
                )
            }
            for record in records
        ],
        "cluster_bootstrap_95_percent_intervals": cluster_bootstrap(bootstrap_groups),
        "limitations": [
            "This is cell-level classification on one grouped test split. It is not patient-level diagnosis or clinical validation.",
            "Group metrics with few images of a class are unstable. Support counts are listed with each group.",
            "Group parasitized recall is not applicable to groups without parasitized images. Group uninfected specificity is not applicable to groups without uninfected images.",
            "The 50 uninfected-only mapping keys have no patient token and are grouped by their full mapping keys. The mapping files do not independently prove that those keys are separate people.",
            "Test images are concentrated within a few groups, so pooled image-level results can be influenced by those groups.",
            "The group-level report is descriptive and is not used to change the selected model or threshold.",
        ],
        "used_to_change_model_or_threshold": False,
    }
    write_json(GROUP_SUMMARY_PATH, summary)
    plot_groups(records)
    print(json.dumps({key: value for key, value in summary.items() if key != "groups"}, indent=2))
    return 0


def plot_groups(records: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = list(reversed(records))
    names = [record["patient_group_id"] for record in ordered]
    fig, axes = plt.subplots(1, 2, figsize=(13, max(5, 0.32 * len(ordered) + 1.5)))
    positions = np.arange(len(ordered))
    axes[0].barh(positions - 0.2, [record["uninfected_images"] for record in ordered], height=0.4, label="Uninfected", color="#3b7ea1")
    axes[0].barh(positions + 0.2, [record["parasitized_images"] for record in ordered], height=0.4, label="Parasitized", color="#c05a3c")
    axes[0].set_yticks(positions, names)
    axes[0].set_xlabel("Test images")
    axes[0].set_title("Test images per canonical group")
    axes[0].legend()

    accuracy = [record["accuracy"] for record in ordered]
    axes[1].scatter(accuracy, positions, label="Accuracy", color="#333333", marker="o")
    recall_x = [record["parasitized_recall"] for record in ordered if record["parasitized_recall"] is not None]
    recall_y = [index for index, record in enumerate(ordered) if record["parasitized_recall"] is not None]
    axes[1].scatter(recall_x, recall_y, label="Parasitized recall", color="#c05a3c", marker="^")
    spec_x = [record["uninfected_specificity"] for record in ordered if record["uninfected_specificity"] is not None]
    spec_y = [index for index, record in enumerate(ordered) if record["uninfected_specificity"] is not None]
    axes[1].scatter(spec_x, spec_y, label="Uninfected specificity", color="#3b7ea1", marker="s", facecolors="none")
    axes[1].set_yticks(positions, [f"{record['patient_group_id']} (n={record['images']})" for record in ordered])
    axes[1].set_xlim(-0.02, 1.02)
    axes[1].set_xlabel("Rate")
    axes[1].set_title("Group-level test rates at threshold 0.35")
    axes[1].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(ROOT / "outputs/figures/phase6_test_group_metrics.png", dpi=150)
    plt.close(fig)


def keras_archive_contents(path: Path) -> dict:
    import io
    import zipfile

    import h5py

    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        config = json.loads(archive.read("config.json"))
        weights = archive.read("model.weights.h5")
    groups = set()
    with h5py.File(io.BytesIO(weights), "r") as handle:
        groups = set(handle.keys())
    return {
        "archive_members": names,
        "weights_top_level_groups": sorted(groups),
        "contains_optimizer_state": "optimizer" in groups,
        "contains_compile_config": "compile_config" in config and config["compile_config"] is not None,
    }


def weight_arrays(model) -> list[np.ndarray]:
    return [np.asarray(weight) for weight in model.get_weights()]


def weights_equal(first, second) -> bool:
    left = weight_arrays(first)
    right = weight_arrays(second)
    return len(left) == len(right) and all(np.array_equal(a, b) for a, b in zip(left, right))


def command_export() -> int:
    selection = require_selection()
    if not TEST_METRICS_PATH.is_file():
        raise RuntimeError("Final test metrics are missing. Export the final model after the single test evaluation.")
    test_metrics = read_json(TEST_METRICS_PATH)
    tf, dp = load_tensorflow()

    import models as model_lib

    source = tf.keras.models.load_model(ROOT / SOURCE_CHECKPOINT)
    FINAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    previous_export = {
        "sha256": "224fe449d10f1d8fecadb8d61c587786b78ffd17bee74f62376cb395d7f99795",
        "size_bytes": 3091587,
        "contains_optimizer_state": True,
        "note": (
            "First export, saved from the compiled checkpoint with include_optimizer=False. "
            "The archive still contained optimizer state. It was replaced by the uncompiled export. "
            "This packaging change did not involve the test set."
        ),
    }
    failed_attempt_log = "outputs/tmp/phase6_export_uncompiled.log"

    # Keras 3.16 kept the optimizer variables in the .keras archive when the
    # compiled checkpoint was saved with include_optimizer=False. Copying the
    # weights into the same architecture without compiling it, and saving that
    # uncompiled model, leaves the optimizer state out of the file.
    architecture = model_lib.build_custom_cnn()
    architecture.set_weights(source.get_weights())
    inference_model = tf.keras.Model(architecture.inputs, architecture.outputs, name=architecture.name)
    inference_model.save(FINAL_MODEL_PATH)
    final = tf.keras.models.load_model(FINAL_MODEL_PATH, compile=False)
    identical_weights = weights_equal(source, final)

    validation_rows = dp.load_split_rows("validation")
    dataset = dp.build_dataset("validation", batch_size=32, augment=False)
    labels = np.asarray([int(row["label"]) for row in validation_rows], dtype=np.int32)
    source_scores = source.predict(dataset, verbose=0).reshape(-1)
    final_scores = final.predict(dataset, verbose=0).reshape(-1)
    saved_scores = np.load(ROOT / SOURCE_VALIDATION_SCORES).reshape(-1)
    comparison = compare_scores(source_scores, final_scores, THRESHOLD)
    comparison_saved = compare_scores(saved_scores, final_scores, THRESHOLD)

    distance = np.abs(source_scores - THRESHOLD)
    close_indices = np.argsort(distance, kind="mergesort")[:50]
    close_match = bool(np.array_equal(
        predict_classes(source_scores[close_indices]),
        predict_classes(final_scores[close_indices]),
    ))
    repeated_a = final(next(iter(dataset))[0], training=False).numpy()
    repeated_b = final(next(iter(dataset))[0], training=False).numpy()

    source_archive = keras_archive_contents(ROOT / SOURCE_CHECKPOINT)
    final_archive = keras_archive_contents(FINAL_MODEL_PATH)
    structure = model_structure(final)

    checks = {
        "created_utc": utc_now(),
        "source_checkpoint": SOURCE_CHECKPOINT,
        "source_checkpoint_sha256": sha256_file(ROOT / SOURCE_CHECKPOINT),
        "source_checkpoint_size_bytes": (ROOT / SOURCE_CHECKPOINT).stat().st_size,
        "source_archive": source_archive,
        "final_model": "model/final_model.keras",
        "final_model_sha256": sha256_file(FINAL_MODEL_PATH),
        "final_model_size_bytes": FINAL_MODEL_PATH.stat().st_size,
        "final_archive": final_archive,
        "saving_method": (
            "The source weights were copied into an uncompiled instance of the same custom CNN architecture, "
            "and that uncompiled model was saved. An earlier save of the compiled checkpoint with "
            "include_optimizer=False retained the optimizer state in Keras 3.16.0, so that method was replaced."
        ),
        "previous_export_replaced_for_optimizer_state": previous_export,
        "technical_error_during_export": (
            "After the uncompiled model was written, the export command stopped with "
            "AttributeError because an uncompiled Keras model has no optimizer attribute. "
            "The same error stopped the first reload-check attempts. The attribute lookup was "
            "changed to getattr, and the export and reload checks were repeated on validation data. "
            f"Log: {failed_attempt_log}. The test evaluation was not repeated."
        ),
        "weights_identical_to_source_checkpoint": identical_weights,
        "final_model_structure": structure,
        "same_process_validation_comparison_with_source": comparison,
        "same_process_validation_comparison_with_saved_validation_scores": comparison_saved,
        "validation_examples_closest_to_threshold": {
            "count": int(len(close_indices)),
            "maximum_distance_from_0_35": float(distance[close_indices].max()),
            "minimum_distance_from_0_35": float(distance[close_indices].min()),
            "class_decisions_match_source": close_match,
        },
        "repeated_inference_maximum_difference": float(np.max(np.abs(repeated_a - repeated_b))),
        "validation_metrics_final_model_at_0_35": binary_metrics(labels, final_scores, THRESHOLD),
        "environment": environment_record(tf, "default"),
        "evaluation_split": "validation",
        "test_split_used_for_reload_checks": False,
    }
    np.save(PHASE6 / "final_model_validation_scores.npy", final_scores.astype(np.float32))
    np.save(PHASE6 / "source_checkpoint_validation_scores.npy", source_scores.astype(np.float32))
    write_json(PHASE6 / "final_model_export.json", checks)

    if not identical_weights or not comparison["within_tolerance"] or comparison["changed_classes_at_threshold_0_35"]:
        print("Final model export check failed.")
        print(json.dumps(checks, indent=2))
        return 1

    write_metadata(selection, test_metrics, checks)
    print(json.dumps({
        "final_model_sha256": checks["final_model_sha256"],
        "final_model_size_bytes": checks["final_model_size_bytes"],
        "source_contains_optimizer_state": source_archive["contains_optimizer_state"],
        "final_contains_optimizer_state": final_archive["contains_optimizer_state"],
        "weights_identical": identical_weights,
        "comparison": comparison,
        "close_match": close_match,
    }, indent=2))
    return 0


def write_metadata(selection: dict, test_metrics: dict, checks: dict) -> None:
    import keras
    import tensorflow as tf

    validation = selection["validation_results_used_for_selection"]
    metrics = test_metrics["metrics"]
    reload_checks = read_json(RELOAD_PATH) if RELOAD_PATH.is_file() else None
    metadata = {
        "model_name": "custom_cnn",
        "model_version": "phase6-final-1",
        "architecture": (
            "Custom CNN: input 224 x 224 x 3; Rescaling by 1/255; four blocks of "
            "Conv2D (32, 64, 128, 128 filters, 3 x 3, same padding, no bias), "
            "BatchNormalization, ReLU, and 2 x 2 max pooling; global average pooling; "
            "dropout 0.4; dense layer with 64 ReLU units; dropout 0.3; one sigmoid output."
        ),
        "architecture_source": "Phase 4 custom CNN baseline trained with baseline augmentation",
        "model_file": "model/final_model.keras",
        "format": "Keras v3 .keras archive",
        "source_checkpoint": selection["checkpoint"],
        "source_checkpoint_sha256": selection["checkpoint_sha256"],
        "source_checkpoint_size_bytes": checks["source_checkpoint_size_bytes"],
        "final_model_sha256": checks["final_model_sha256"],
        "final_model_size_bytes": checks["final_model_size_bytes"],
        "optimizer_state_included": checks["final_archive"]["contains_optimizer_state"],
        "weights_identical_to_source_checkpoint": checks["weights_identical_to_source_checkpoint"],
        "custom_loading_requirements": "None. The model uses standard Keras layers and loads with tf.keras.models.load_model without custom objects. Load it with compile=False for inference; the file does not contain optimizer state.",
        "input_dimensions": [224, 224, 3],
        "input_color": "RGB",
        "expected_input_pixel_range": "0 to 255, float32",
        "resizing": {
            "size": [224, 224],
            "interpolation": "bilinear",
            "implementation": "tensorflow.image.resize",
            "antialias": False,
            "aspect_ratio": "Non-square images are resized to a square, which changes their aspect ratio.",
        },
        "embedded_preprocessing": "The layer scale_to_0_1 applies Rescaling(1/255) once, mapping pixel values from 0-255 to 0-1. Do not divide the input by 255 before passing it to the model.",
        "preprocessing_contract": PREPROCESSING_CONTRACT,
        "augmentation_during_inference": False,
        "output": "One sigmoid score named parasitized_probability, between 0 and 1.",
        "score_interpretation": "The score is the model output used for the decision. It is not a clinically calibrated probability.",
        "class_mapping": CLASS_MAPPING,
        "threshold": THRESHOLD,
        "decision_rule": "score >= 0.35: Parasitized (1). score < 0.35: Uninfected (0).",
        "framework_versions": {
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "keras": keras.__version__,
            "numpy": np.__version__,
            "environment": "/home/elzok/.venvs/malaria-prediction-tf",
        },
        "selection_date_utc": selection["selection_timestamp_utc"],
        "test_evaluation_date_utc": test_metrics["evaluation_finished_utc"],
        "split_sha256": selection["split_sha256"],
        "validation_results": {
            "split": "validation",
            "note": "Validation results were used for checkpoint selection and threshold selection. They are separate from the final test results.",
            "threshold": THRESHOLD,
            "accuracy": validation["accuracy"],
            "precision_parasitized": validation["precision_parasitized"],
            "recall_parasitized": validation["recall_parasitized"],
            "f1_parasitized": validation["f1_parasitized"],
            "roc_auc": validation["roc_auc"],
            "images": 4134,
        },
        "test_results": {
            "split": "test",
            "note": "Final evaluation of the fixed model and threshold, performed once after the selection record was written.",
            "threshold": THRESHOLD,
            "accuracy": metrics["accuracy"],
            "precision_parasitized": metrics["precision_parasitized"],
            "recall_parasitized": metrics["recall_parasitized"],
            "f1_parasitized": metrics["f1_parasitized"],
            "roc_auc": metrics["roc_auc"],
            "confusion_matrix": metrics["confusion_matrix"],
            "images": test_metrics["test_images"],
            "canonical_patient_groups": test_metrics["verified_mapping_groups"]["canonical_patient_groups"],
        },
        "reload_checks": "outputs/experiments/phase6/final_model_reload_checks.json" if reload_checks else "pending",
        "input_validation_limitation": (
            "The model classifies the image it receives. It does not determine whether an arbitrary uploaded image is a valid microscopic blood-cell image. "
            "Checking file format and dimensions is separate from checking that the image content is a blood cell."
        ),
        "intended_use": "Educational and research demonstration of cell-level image classification.",
        "limitation": (
            "This model is for educational and research use. It is not a medical diagnostic tool, "
            "and it has not been clinically validated. It classifies individual cell images from the "
            "NLM malaria dataset and does not provide a patient-level diagnosis."
        ),
    }
    write_json(METADATA_PATH, metadata)


def command_check_reload(model_path: str, device: str, output_name: str) -> int:
    """Run in a fresh process. Uses validation images only."""
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    tf, dp = load_tensorflow()
    if device == "cpu":
        tf.config.set_visible_devices([], "GPU")
    path = ROOT / model_path
    model = tf.keras.models.load_model(path, compile=False)
    rows = dp.load_split_rows("validation")
    dataset = dp.build_dataset("validation", batch_size=32, augment=False)
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int32)
    scores = model.predict(dataset, verbose=0).reshape(-1)
    output = PHASE6 / "reload" / f"{output_name}.npy"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, scores.astype(np.float32))
    batch = next(iter(dataset))[0]
    first = model(batch, training=False).numpy()
    second = model(batch, training=False).numpy()
    info = {
        "model": model_path,
        "model_sha256": sha256_file(path),
        "device_request": device,
        "scores_file": output.relative_to(ROOT).as_posix(),
        "validation_images": int(len(scores)),
        "validation_metrics_at_0_35": binary_metrics(labels, scores, THRESHOLD),
        "repeated_inference_maximum_difference": float(np.max(np.abs(first - second))),
        "structure": model_structure(model),
        "compiled": model.compiled if hasattr(model, "compiled") else None,
        "environment": environment_record(tf, device),
        "process_id": os.getpid(),
        "checked_utc": utc_now(),
    }
    write_json(PHASE6 / "reload" / f"{output_name}.json", info)
    print(json.dumps({
        "output": output_name,
        "device": info["environment"]["inference_device"],
        "visible_gpus": info["environment"]["visible_gpu_devices"],
        "accuracy": info["validation_metrics_at_0_35"]["accuracy"],
        "sha256": info["model_sha256"],
    }))
    return 0


def command_summarize_reload() -> int:
    selection = require_selection()
    reload_dir = PHASE6 / "reload"
    saved = np.load(ROOT / SOURCE_VALIDATION_SCORES).reshape(-1)
    source_same = np.load(PHASE6 / "source_checkpoint_validation_scores.npy").reshape(-1)
    labels = np.asarray(
        [int(row["label"]) for row in read_csv(ROOT / "data/splits/validation.csv")], dtype=np.int32
    )
    runs = {}
    for path in sorted(reload_dir.glob("*.npy")):
        scores = np.load(path).reshape(-1)
        info = read_json(path.with_suffix(".json"))
        runs[path.stem] = {
            "model": info["model"],
            "model_sha256": info["model_sha256"],
            "device_request": info["device_request"],
            "inference_device": info["environment"]["inference_device"],
            "visible_gpu_devices": info["environment"]["visible_gpu_devices"],
            "process_id": info["process_id"],
            "loaded_without_compile": True,
            "comparison_with_saved_source_validation_scores": compare_scores(saved, scores),
            "comparison_with_source_checkpoint_same_process_scores": compare_scores(source_same, scores),
            "validation_metrics_at_0_35": binary_metrics(labels, scores, THRESHOLD),
            "repeated_inference_maximum_difference": info["repeated_inference_maximum_difference"],
            "preprocessing_layers": info["structure"]["preprocessing_layers"],
            "random_augmentation_layers": info["structure"]["random_augmentation_layers"],
            "optimizer_present_after_load": info["structure"]["optimizer_present_after_load"],
        }

    final_scores = {name: np.load(reload_dir / f"{name}.npy").reshape(-1) for name in runs if name.startswith("final_")}
    pairwise = {}
    names = sorted(final_scores)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            pairwise[f"{left} vs {right}"] = compare_scores(final_scores[left], final_scores[right])

    near = {}
    reference = source_same
    close = np.argsort(np.abs(reference - THRESHOLD), kind="mergesort")[:50]
    for name, scores in final_scores.items():
        near[name] = {
            "count": int(len(close)),
            "class_decisions_match_source_checkpoint": bool(np.array_equal(
                predict_classes(reference[close]), predict_classes(scores[close])
            )),
            "maximum_absolute_score_difference": float(np.max(np.abs(reference[close] - scores[close]))),
        }

    export = read_json(PHASE6 / "final_model_export.json")
    report = {
        "evaluation_split": "validation",
        "test_split_used_for_reload_checks": False,
        "threshold": THRESHOLD,
        "score_tolerance": SCORE_TOLERANCE,
        "selection_checkpoint_sha256": selection["checkpoint_sha256"],
        "export": {
            "source_checkpoint_size_bytes": export["source_checkpoint_size_bytes"],
            "final_model_size_bytes": export["final_model_size_bytes"],
            "final_model_sha256": export["final_model_sha256"],
            "source_contains_optimizer_state": export["source_archive"]["contains_optimizer_state"],
            "final_contains_optimizer_state": export["final_archive"]["contains_optimizer_state"],
            "weights_identical_to_source_checkpoint": export["weights_identical_to_source_checkpoint"],
        },
        "fresh_process_runs": runs,
        "pairwise_final_model_runs": pairwise,
        "validation_examples_closest_to_threshold_0_35": near,
        "threshold_changed_to_hide_differences": False,
    }
    all_within = all(
        item["comparison_with_saved_source_validation_scores"]["within_tolerance"]
        for item in runs.values()
    )
    report["all_runs_within_tolerance"] = all_within
    write_json(RELOAD_PATH, report)
    test_metrics = read_json(TEST_METRICS_PATH)
    write_metadata(selection, test_metrics, export)
    print(json.dumps({
        name: {
            "device": item["inference_device"],
            "max_difference": item["comparison_with_saved_source_validation_scores"]["maximum_absolute_score_difference"],
            "changed_at_0_35": item["comparison_with_saved_source_validation_scores"]["changed_classes_at_threshold_0_35"],
            "accuracy": item["validation_metrics_at_0_35"]["accuracy"],
        }
        for name, item in runs.items()
    }, indent=2))
    print("all within tolerance:", all_within)
    return 0 if all_within else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("select")
    sub.add_parser("evaluate")
    sub.add_parser("groups")
    sub.add_parser("export")
    reload_parser = sub.add_parser("check-reload")
    reload_parser.add_argument("--model", required=True)
    reload_parser.add_argument("--device", choices=("gpu", "cpu"), required=True)
    reload_parser.add_argument("--output-name", required=True)
    sub.add_parser("summarize-reload")
    args = parser.parse_args()
    if args.command == "select":
        return command_select()
    if args.command == "evaluate":
        return command_evaluate()
    if args.command == "groups":
        return command_groups()
    if args.command == "export":
        return command_export()
    if args.command == "check-reload":
        return command_check_reload(args.model, args.device, args.output_name)
    if args.command == "summarize-reload":
        return command_summarize_reload()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
