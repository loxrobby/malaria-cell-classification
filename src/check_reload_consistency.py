"""Check MobileNetV2 checkpoint reload consistency on validation data.

The test split is not loaded for predictions.

Usage:
    python src/check_reload_consistency.py
    python src/check_reload_consistency.py --worker gpu --output path.npy
    CUDA_VISIBLE_DEVICES=-1 python src/check_reload_consistency.py --worker cpu --output path.npy
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data_pipeline as dp

dp.enable_gpu_memory_growth()

import numpy as np
import tensorflow as tf

import models as model_lib
from train_baselines import binary_metrics

ROOT = dp.PROJECT_ROOT
CHECKPOINT = ROOT / "outputs/checkpoints/mobilenetv2/best.keras"
SAVED_SCORES = ROOT / "outputs/experiments/mobilenetv2/validation_scores.npy"
OUTPUT_DIR = ROOT / "outputs/experiments/phase5/reload_consistency"
THRESHOLD = 0.5
SCORE_TOLERANCE = 0.01


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model():
    return tf.keras.models.load_model(
        CHECKPOINT,
        custom_objects={"ResNet50Preprocess": model_lib.ResNet50Preprocess},
    )


def validation_dataset(batch_size: int = 32):
    dataset = dp.build_dataset("validation", batch_size=batch_size, augment=False)
    expected = dp.validation_labels()
    observed = dp.labels_from_dataset(dataset)
    if not np.array_equal(expected, observed):
        raise RuntimeError("Validation labels differ from validation.csv order.")
    return dataset


def predict_scores(model, dataset) -> np.ndarray:
    return np.asarray(model.predict(dataset, verbose=0)).reshape(-1)


def call_scores(model, dataset, training: bool) -> np.ndarray:
    parts = []
    for images, _ in dataset:
        parts.append(np.asarray(model(images, training=training)).reshape(-1))
    return np.concatenate(parts)


def compare(reference: np.ndarray, candidate: np.ndarray, rows: list[dict]) -> dict:
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    candidate = np.asarray(candidate, dtype=np.float64).reshape(-1)
    difference = np.abs(candidate - reference)
    changed = np.flatnonzero((candidate >= THRESHOLD) != (reference >= THRESHOLD))
    details = []
    for index in changed:
        row = rows[int(index)]
        details.append({
            "validation_row_index": int(index),
            "relative_path": row["relative_path"],
            "label": int(row["label"]),
            "patient_group_id": row["patient_group_id"],
            "reference_score": float(reference[index]),
            "candidate_score": float(candidate[index]),
            "reference_distance_to_0_5": float(abs(reference[index] - THRESHOLD)),
            "candidate_distance_to_0_5": float(abs(candidate[index] - THRESHOLD)),
        })
    labels = np.asarray([int(row["label"]) for row in rows])
    return {
        "samples": int(len(reference)),
        "maximum_absolute_score_difference": float(difference.max()),
        "mean_absolute_score_difference": float(difference.mean()),
        "median_absolute_score_difference": float(np.median(difference)),
        "percentile_99_absolute_score_difference": float(np.percentile(difference, 99)),
        "scores_differing_by_more_than_tolerance": int((difference > SCORE_TOLERANCE).sum()),
        "score_tolerance": SCORE_TOLERANCE,
        "changed_classes_at_threshold_0_5": int(len(changed)),
        "changed_class_details": details,
        "candidate_accuracy": binary_metrics(labels, candidate)["accuracy"],
        "reference_accuracy": binary_metrics(labels, reference)["accuracy"],
        "exactly_equal": bool(np.array_equal(reference, candidate)),
    }


def layer_state(model) -> dict:
    preprocessing = [
        layer.name for layer in model.layers
        if layer.name in {"scale_to_0_1", "mobilenetv2_preprocess", "resnet50_preprocess"}
    ]
    base = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model))
    bn_layers = [layer for layer in base.layers if isinstance(layer, tf.keras.layers.BatchNormalization)]
    dropout = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dropout)]
    nested_dropout = [
        layer for layer in base.layers if isinstance(layer, tf.keras.layers.Dropout)
    ]
    preprocess_layer = next(layer for layer in model.layers if layer.name == "mobilenetv2_preprocess")
    return {
        "model_name": model.name,
        "input_shape": list(model.input_shape),
        "output_shape": list(model.output_shape),
        "preprocessing_layers": preprocessing,
        "preprocessing_scale": float(preprocess_layer.scale),
        "preprocessing_offset": float(preprocess_layer.offset),
        "base_name": base.name,
        "base_trainable": bool(base.trainable),
        "batch_normalization_layers": len(bn_layers),
        "batch_normalization_layers_trainable": sum(bool(layer.trainable) for layer in bn_layers),
        "dropout_layers": [
            {"name": layer.name, "rate": float(layer.rate), "trainable": bool(layer.trainable)}
            for layer in dropout + nested_dropout
        ],
        "top_level_layers": [
            {"name": layer.name, "type": type(layer).__name__, "trainable": bool(layer.trainable)}
            for layer in model.layers
        ],
    }


def worker(device: str, output: Path, batch_size: int, training: bool) -> None:
    if device == "cpu":
        tf.config.set_visible_devices([], "GPU")
    model = load_model()
    dataset = validation_dataset(batch_size)
    if training:
        scores = call_scores(model, dataset, training=True)
    else:
        scores = predict_scores(model, dataset)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, scores)
    devices = [device.name for device in tf.config.list_logical_devices()]
    metadata = {
        "requested_device": device,
        "logical_devices": devices,
        "batch_size": batch_size,
        "training_flag_for_direct_call": training if training else None,
        "method": "direct call with training=True" if training else "model.predict",
        "checkpoint_sha256": sha256(CHECKPOINT),
        "validation_csv_sha256": dp.split_file_hash("validation"),
        "tensorflow": tf.__version__,
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def run_fresh(name: str, device: str, batch_size: int = 32, training: bool = False) -> Path:
    output = OUTPUT_DIR / "scores" / f"{name}.npy"
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker", device,
        "--output", str(output),
        "--batch-size", str(batch_size),
    ]
    if training:
        command.append("--training-call")
    environment = os.environ.copy()
    if device == "cpu":
        environment["CUDA_VISIBLE_DEVICES"] = "-1"
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    (OUTPUT_DIR / "scores" / f"{name}.log").write_text(
        completed.stdout + "\n" + completed.stderr, encoding="utf-8"
    )
    if completed.returncode != 0:
        raise RuntimeError(f"Fresh process {name} failed:\n{completed.stderr[-3000:]}")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=["gpu", "cpu"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--training-call", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.output, args.batch_size, args.training_call)
        return 0

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "scores").mkdir(parents=True, exist_ok=True)
    rows = dp.load_split_rows("validation")
    saved = np.load(SAVED_SCORES).reshape(-1)
    labels = dp.validation_labels()

    report = {
        "evaluation_split": "validation",
        "test_split_used": False,
        "checkpoint": CHECKPOINT.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "checkpoint_size_bytes": CHECKPOINT.stat().st_size,
        "saved_scores": SAVED_SCORES.relative_to(ROOT).as_posix(),
        "saved_scores_sha256": sha256(SAVED_SCORES),
        "saved_score_count": int(len(saved)),
        "validation_rows": len(rows),
        "validation_csv_sha256": dp.split_file_hash("validation"),
        "validation_labels_match_csv": bool(np.array_equal(
            labels, np.asarray([int(row["label"]) for row in rows])
        )),
        "label_mapping": {"0": "Uninfected", "1": "Parasitized"},
        "validation_augmentation": False,
        "threshold": THRESHOLD,
        "score_tolerance": SCORE_TOLERANCE,
        "tensorflow": tf.__version__,
        "comparisons_with_saved_scores": {},
    }

    dataset = validation_dataset(32)
    model = load_model()
    report["loaded_model"] = layer_state(model)

    images = np.concatenate([batch.numpy() for batch, _ in dataset])
    processed = model_lib.model_preprocessing(model, tf.constant(images[:64])).numpy()
    expected = tf.keras.applications.mobilenet_v2.preprocess_input(images[:64].copy())
    report["preprocessing"] = {
        "input_minimum": float(images.min()),
        "input_maximum": float(images.max()),
        "processed_minimum": float(processed.min()),
        "processed_maximum": float(processed.max()),
        "maximum_difference_from_keras_mobilenet_v2_preprocess_input": float(
            np.max(np.abs(processed - expected))
        ),
    }

    repeated = []
    for index in range(3):
        scores = predict_scores(model, dataset)
        np.save(OUTPUT_DIR / "scores" / f"same_process_predict_{index + 1}.npy", scores)
        repeated.append(scores)
        report["comparisons_with_saved_scores"][f"same_process_predict_{index + 1}"] = compare(saved, scores, rows)

    inference_call = call_scores(model, dataset, training=False)
    np.save(OUTPUT_DIR / "scores" / "same_process_call_training_false.npy", inference_call)
    report["comparisons_with_saved_scores"]["same_process_call_training_false"] = compare(saved, inference_call, rows)

    training_call = call_scores(model, dataset, training=True)
    np.save(OUTPUT_DIR / "scores" / "same_process_call_training_true.npy", training_call)
    report["comparisons_with_saved_scores"]["same_process_call_training_true_dropout_active"] = compare(
        saved, training_call, rows
    )

    report["same_process_repeat_differences"] = {
        "predict_2_vs_predict_1": compare(repeated[0], repeated[1], rows),
        "predict_3_vs_predict_1": compare(repeated[0], repeated[2], rows),
    }

    # Deliberately wrong preprocessing: divide by 255 instead of MobileNetV2 scaling.
    wrong_input_model = tf.keras.Model(
        model.input,
        model.get_layer("mobilenetv2_preprocess").output,
    )
    base = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model))
    head_input = tf.keras.Input(shape=base.output.shape[1:])
    # Apply base and head to images scaled to 0..1.
    wrong_parts = []
    wrong_images = images / 255.0
    for start in range(0, len(wrong_images), 32):
        wrong_features = base(tf.constant(wrong_images[start:start + 32]), training=False)
        pooled = model.get_layer("mobilenetv2_global_average_pool")(wrong_features)
        dropped = model.get_layer("mobilenetv2_dropout")(pooled, training=False)
        wrong_parts.append(np.asarray(model.get_layer("parasitized_probability")(dropped)).reshape(-1))
    wrong_scores = np.concatenate(wrong_parts)
    report["deliberately_wrong_preprocessing_0_to_1"] = compare(saved, wrong_scores, rows)
    del wrong_input_model, head_input

    reloaded = load_model()
    second_load = predict_scores(reloaded, dataset)
    np.save(OUTPUT_DIR / "scores" / "same_process_second_load.npy", second_load)
    report["comparisons_with_saved_scores"]["same_process_second_load"] = compare(saved, second_load, rows)

    copy_path = OUTPUT_DIR / "mobilenetv2_resaved_copy.keras"
    model.save(copy_path)
    copied = tf.keras.models.load_model(copy_path)
    copied_scores = predict_scores(copied, dataset)
    np.save(OUTPUT_DIR / "scores" / "resaved_copy_reload.npy", copied_scores)
    report["comparisons_with_saved_scores"]["save_again_and_reload"] = compare(saved, copied_scores, rows)
    report["resaved_copy_sha256"] = sha256(copy_path)

    del model, reloaded, copied
    tf.keras.backend.clear_session()

    fresh_runs = [
        ("fresh_gpu_1", "gpu", 32, False),
        ("fresh_gpu_2", "gpu", 32, False),
        ("fresh_gpu_3", "gpu", 32, False),
        ("fresh_gpu_batch_1", "gpu", 1, False),
        ("fresh_gpu_batch_64", "gpu", 64, False),
        ("fresh_cpu_1", "cpu", 32, False),
        ("fresh_cpu_2", "cpu", 32, False),
    ]
    for name, device, batch_size, training in fresh_runs:
        path = run_fresh(name, device, batch_size, training)
        scores = np.load(path).reshape(-1)
        comparison = compare(saved, scores, rows)
        comparison["process_metadata"] = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        report["comparisons_with_saved_scores"][name] = comparison
        print(name, "max diff", comparison["maximum_absolute_score_difference"],
              "changed", comparison["changed_classes_at_threshold_0_5"], flush=True)

    cpu_scores = np.load(OUTPUT_DIR / "scores" / "fresh_cpu_1.npy")
    gpu_scores = np.load(OUTPUT_DIR / "scores" / "fresh_gpu_1.npy")
    report["cpu_vs_gpu_fresh_processes"] = compare(gpu_scores, cpu_scores, rows)

    near = np.abs(saved - THRESHOLD)
    report["saved_scores_near_threshold"] = {
        "within_0.001": int((near <= 0.001).sum()),
        "within_0.005": int((near <= 0.005).sum()),
        "within_0.01": int((near <= 0.01).sum()),
    }
    report["checkpoint_sha256_after_checks"] = sha256(CHECKPOINT)
    report["checkpoint_unchanged"] = report["checkpoint_sha256_after_checks"] == report["checkpoint_sha256"]

    (OUTPUT_DIR / "mobilenetv2_reload_consistency.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    for name, item in report["comparisons_with_saved_scores"].items():
        print(
            f"{name}: max={item['maximum_absolute_score_difference']:.6g} "
            f"median={item['median_absolute_score_difference']:.6g} "
            f"changed={item['changed_classes_at_threshold_0_5']} "
            f"accuracy={item['candidate_accuracy']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
