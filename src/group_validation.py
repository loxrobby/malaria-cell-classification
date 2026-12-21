"""Patient-group analysis of validation predictions.

Predictions are joined to data/splits/validation.csv in file order.
The test split is not loaded for model predictions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data_pipeline as dp
from train_baselines import binary_metrics


def validation_frame(scores: np.ndarray, threshold: float = 0.5) -> pd.DataFrame:
    rows = pd.DataFrame(dp.load_split_rows("validation"))
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if len(scores) != len(rows):
        raise ValueError(
            f"There are {len(scores)} validation scores and {len(rows)} validation rows."
        )
    if set(rows["split"]) != {"validation"}:
        raise ValueError("The validation manifest contains rows from another split.")
    frame = rows[["relative_path", "filename", "class_name", "label", "mapping_key", "patient_group_id"]].copy()
    frame["label"] = frame["label"].astype(int)
    frame["score"] = scores
    frame["prediction"] = (scores >= threshold).astype(int)
    frame["correct"] = frame["prediction"] == frame["label"]
    return frame


def ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def group_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    records = []
    total = len(frame)
    for group, part in frame.groupby("patient_group_id", sort=True):
        labels = part["label"].to_numpy()
        predictions = part["prediction"].to_numpy()
        uninfected = int((labels == 0).sum())
        parasitized = int((labels == 1).sum())
        tn = int(((labels == 0) & (predictions == 0)).sum())
        fp = int(((labels == 0) & (predictions == 1)).sum())
        fn = int(((labels == 1) & (predictions == 0)).sum())
        tp = int(((labels == 1) & (predictions == 1)).sum())
        records.append({
            "patient_group_id": group,
            "images": int(len(part)),
            "share_of_validation_images": len(part) / total,
            "uninfected_images": uninfected,
            "parasitized_images": parasitized,
            "accuracy": float((part["correct"]).mean()),
            "parasitized_recall": ratio(tp, parasitized),
            "uninfected_specificity": ratio(tn, uninfected),
            "true_uninfected_predicted_uninfected": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_parasitized_predicted_parasitized": tp,
            "errors": int((~part["correct"]).sum()),
        })
    result = pd.DataFrame(records).sort_values(
        ["images", "patient_group_id"], ascending=[False, True]
    ).reset_index(drop=True)
    return result


def summarize_groups(frame: pd.DataFrame, groups: pd.DataFrame) -> dict:
    labels = frame["label"].to_numpy()
    scores = frame["score"].to_numpy()
    pooled = binary_metrics(labels, scores, 0.5)
    ranked = groups.sort_values(["images", "patient_group_id"], ascending=[False, True])
    both = groups[(groups["uninfected_images"] > 0) & (groups["parasitized_images"] > 0)]

    def describe(series: pd.Series) -> dict:
        values = series.dropna().astype(float)
        if values.empty:
            return {"groups": 0, "mean": None, "median": None, "minimum": None, "maximum": None}
        return {
            "groups": int(len(values)),
            "mean": float(values.mean()),
            "median": float(values.median()),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
        }

    weighted_accuracy = float(
        np.average(groups["accuracy"], weights=groups["images"])
    )
    errors = int(groups["errors"].sum())
    error_ranked = groups.sort_values(["errors", "patient_group_id"], ascending=[False, True])
    return {
        "validation_images": int(len(frame)),
        "patient_groups": int(len(groups)),
        "pooled_image_level": {
            "accuracy": pooled["accuracy"],
            "precision_parasitized": pooled["precision_parasitized"],
            "recall_parasitized": pooled["recall_parasitized"],
            "f1_parasitized": pooled["f1_parasitized"],
            "roc_auc": pooled["roc_auc"],
            "confusion_matrix": pooled["confusion_matrix"]["matrix"],
        },
        "largest_group": {
            "patient_group_id": str(ranked.iloc[0]["patient_group_id"]),
            "images": int(ranked.iloc[0]["images"]),
            "share_of_validation_images": float(ranked.iloc[0]["share_of_validation_images"]),
        },
        "largest_three_groups_share_of_validation_images": float(
            ranked.head(3)["images"].sum() / len(frame)
        ),
        "largest_five_groups_share_of_validation_images": float(
            ranked.head(5)["images"].sum() / len(frame)
        ),
        "groups_with_both_classes": int(len(both)),
        "groups_with_only_uninfected_images": int((groups["parasitized_images"] == 0).sum()),
        "groups_with_only_parasitized_images": int((groups["uninfected_images"] == 0).sum()),
        "unweighted_mean_of_group_accuracies": describe(groups["accuracy"]),
        "image_weighted_mean_of_group_accuracies": weighted_accuracy,
        "group_parasitized_recall": describe(groups["parasitized_recall"]),
        "group_uninfected_specificity": describe(groups["uninfected_specificity"]),
        "errors": errors,
        "groups_with_most_errors": [
            {
                "patient_group_id": str(row["patient_group_id"]),
                "images": int(row["images"]),
                "errors": int(row["errors"]),
                "share_of_errors": float(row["errors"] / errors) if errors else None,
            }
            for _, row in error_ranked.head(3).iterrows()
        ],
        "interpretation": (
            "The unweighted mean gives each patient group equal weight. "
            "The image-weighted mean equals pooled image-level accuracy. "
            "These summaries describe the validation groups in this split. "
            "They are not independent clinical estimates."
        ),
    }
