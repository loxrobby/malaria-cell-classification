"""Group-level validation analysis and threshold analysis for Phase 5.

Uses saved validation scores. The test split is not used for predictions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data_pipeline as dp
from group_validation import group_metrics, summarize_groups, validation_frame
from train_baselines import binary_metrics

ROOT = dp.PROJECT_ROOT
OUT = ROOT / "outputs/experiments/phase5"
FIGURES = ROOT / "outputs/figures"

MODELS = {
    "custom_cnn": {
        "label": "Custom CNN baseline",
        "scores": ROOT / "outputs/experiments/custom_cnn/validation_scores.npy",
    },
    "mobilenetv2": {
        "label": "MobileNetV2 frozen baseline",
        "scores": ROOT / "outputs/experiments/mobilenetv2/validation_scores.npy",
    },
    "resnet50": {
        "label": "ResNet50 frozen baseline",
        "scores": ROOT / "outputs/experiments/resnet50/validation_scores.npy",
    },
    "mobilenetv2_finetune": {
        "label": "A: MobileNetV2 fine-tuned",
        "scores": OUT / "mobilenetv2_finetune/validation_scores.npy",
    },
    "resnet50_finetune": {
        "label": "B: ResNet50 fine-tuned",
        "scores": OUT / "resnet50_finetune/validation_scores.npy",
    },
    "custom_cnn_no_augmentation": {
        "label": "C: Custom CNN without augmentation",
        "scores": OUT / "custom_cnn_no_augmentation/validation_scores.npy",
    },
}


def available_models() -> dict:
    return {name: item for name, item in MODELS.items() if item["scores"].is_file()}


def analyze_groups(models: dict) -> dict:
    group_dir = OUT / "group_analysis"
    group_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    tables = {}
    for name, item in models.items():
        scores = np.load(item["scores"]).reshape(-1)
        frame = validation_frame(scores)
        frame.to_csv(group_dir / f"{name}_validation_predictions.csv", index=False)
        groups = group_metrics(frame)
        groups.to_csv(group_dir / f"{name}_group_metrics.csv", index=False)
        summary = summarize_groups(frame, groups)
        summary["model"] = name
        summary["label"] = item["label"]
        summary["scores_file"] = item["scores"].relative_to(ROOT).as_posix()
        summaries[name] = summary
        tables[name] = groups
    (group_dir / "group_summary.json").write_text(
        json.dumps({
            "evaluation_split": "validation",
            "test_split_used": False,
            "threshold": 0.5,
            "models": summaries,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    plot_groups(models, tables)
    return summaries


def plot_groups(models: dict, tables: dict) -> None:
    baseline = tables["custom_cnn"].sort_values(["images", "patient_group_id"], ascending=[False, True])
    order = baseline["patient_group_id"].tolist()

    fig, axes = plt.subplots(2, 1, figsize=(16, 12), sharex=True)
    positions = np.arange(len(order))
    markers = ["o", "s", "^", "D", "v", "P"]
    for index, (name, groups) in enumerate(tables.items()):
        indexed = groups.set_index("patient_group_id").loc[order]
        recall = indexed["parasitized_recall"].to_numpy(dtype=float)
        specificity = indexed["uninfected_specificity"].to_numpy(dtype=float)
        marker = markers[index % len(markers)]
        axes[0].plot(positions, recall, marker=marker, linestyle="-", linewidth=1, markersize=5, label=models[name]["label"])
        axes[1].plot(positions, specificity, marker=marker, linestyle="-", linewidth=1, markersize=5, label=models[name]["label"])
    labels = []
    for _, row in baseline.iterrows():
        labels.append(
            f"{row['patient_group_id']}\n{int(row['images'])} images\n"
            f"U {int(row['uninfected_images'])}, P {int(row['parasitized_images'])}"
        )
    unavailable = [
        index for index, (_, row) in enumerate(baseline.iterrows())
        if int(row["parasitized_images"]) == 0
    ]
    if unavailable:
        axes[0].axvspan(min(unavailable) - 0.5, max(unavailable) + 0.5, color="0.92", zorder=0)
        axes[0].text(
            (min(unavailable) + max(unavailable)) / 2,
            0.12,
            "Parasitized recall is not applicable:\nthese groups have no parasitized images",
            ha="center",
            va="bottom",
            fontsize=8,
            color="dimgray",
        )
    axes[0].set_ylabel("Parasitized recall")
    axes[0].set_title("Validation parasitized recall by patient group, threshold 0.5")
    axes[1].set_ylabel("Uninfected specificity")
    axes[1].set_title("Validation uninfected specificity by patient group, threshold 0.5")
    axes[1].set_xticks(positions, labels, rotation=90, fontsize=7)
    axes[1].set_xlabel(
        "Patient group, ordered by number of validation images. U = uninfected images, P = parasitized images. "
        "Recall is not applicable for groups with no parasitized images."
    )
    for ax in axes:
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, fontsize=9, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.subplots_adjust(hspace=0.25)
    fig.savefig(FIGURES / "phase5_group_recall_specificity.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    shares = baseline["share_of_validation_images"].to_numpy()
    axes[0].bar(positions, baseline["images"], color="#3b7ea1")
    axes[0].set_xticks(positions, order, rotation=90, fontsize=7)
    axes[0].set_ylabel("Validation images")
    axes[0].set_title("Validation images per patient group")
    cumulative = np.cumsum(shares)
    axes[1].plot(np.arange(1, len(order) + 1), cumulative, marker="o", color="#c05a3c")
    axes[1].axhline(0.5, color="gray", linestyle="--")
    axes[1].set_xlabel("Number of largest patient groups included")
    axes[1].set_ylabel("Cumulative share of validation images")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("Contribution of the largest validation groups")
    for count in (1, 3, 5):
        axes[1].annotate(
            f"{count}: {cumulative[count - 1]:.1%}",
            (count, cumulative[count - 1]),
            textcoords="offset points",
            xytext=(6, -12),
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(FIGURES / "phase5_group_sizes.png", dpi=150)
    plt.close(fig)


def threshold_analysis(models: dict, plan: dict) -> dict:
    thresholds = plan["threshold_analysis"]["thresholds"]
    rule = plan["threshold_analysis"]["selection_rule"]
    labels = dp.validation_labels()
    output = {
        "evaluation_split": "validation",
        "test_split_used": False,
        "thresholds": thresholds,
        "default_comparison_threshold": 0.5,
        "selection_rule": rule,
        "limitation": plan["threshold_analysis"]["limitation"],
        "models": {},
    }
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    # Strongest candidates: plot all available models so the comparison is visible.
    for name, item in models.items():
        scores = np.load(item["scores"]).reshape(-1)
        table = []
        for threshold in thresholds:
            metrics = binary_metrics(labels, scores, threshold)
            matrix = metrics["confusion_matrix"]
            entry = {
                "model": name,
                "threshold": threshold,
                "accuracy": metrics["accuracy"],
                "precision_parasitized": metrics["precision_parasitized"],
                "recall_parasitized": metrics["recall_parasitized"],
                "f1_parasitized": metrics["f1_parasitized"],
                "false_positives": matrix["true_uninfected_predicted_parasitized"],
                "false_negatives": matrix["true_parasitized_predicted_uninfected"],
            }
            table.append(entry)
            rows.append(entry)
        default = next(entry for entry in table if entry["threshold"] == 0.5)
        eligible = [
            entry for entry in table
            if entry["threshold"] != 0.5
            and entry["recall_parasitized"] > default["recall_parasitized"]
            and entry["f1_parasitized"] >= default["f1_parasitized"]
        ]
        if eligible:
            best_f1 = max(entry["f1_parasitized"] for entry in eligible)
            tied = [entry for entry in eligible if entry["f1_parasitized"] == best_f1]
            chosen = min(tied, key=lambda entry: abs(entry["threshold"] - 0.5))
            proposed = chosen["threshold"]
        else:
            proposed = 0.5
        output["models"][name] = {
            "label": item["label"],
            "metrics_by_threshold": table,
            "proposed_threshold": proposed,
            "eligible_alternative_thresholds": [entry["threshold"] for entry in eligible],
        }
        frame = pd.DataFrame(table)
        axes[0].plot(frame["threshold"], frame["accuracy"], marker="o", label=item["label"])
        axes[1].plot(frame["threshold"], frame["recall_parasitized"], marker="o", label=item["label"])
    for ax, title in zip(axes, ["Validation accuracy", "Validation parasitized recall"]):
        ax.axvline(0.5, color="gray", linestyle="--", label="Default threshold 0.5")
        ax.set_xlabel("Decision threshold")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "phase5_threshold_analysis.png", dpi=150)
    plt.close(fig)

    pd.DataFrame(rows).to_csv(OUT / "threshold_analysis.csv", index=False)
    (OUT / "threshold_analysis.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return output


def plot_phase5_curves() -> None:
    runs = [
        ("mobilenetv2_finetune", "A: MobileNetV2 fine-tuned"),
        ("resnet50_finetune", "B: ResNet50 fine-tuned"),
        ("custom_cnn_no_augmentation", "C: Custom CNN without augmentation"),
    ]
    available = [(name, title) for name, title in runs if (OUT / name / "history.json").is_file()]
    if not available:
        return
    fig, axes = plt.subplots(2, len(available), figsize=(5 * len(available), 7), squeeze=False)
    for column, (name, title) in enumerate(available):
        history = json.loads((OUT / name / "history.json").read_text(encoding="utf-8"))
        result = json.loads((OUT / name / "result.json").read_text(encoding="utf-8"))
        epochs = range(1, len(history["loss"]) + 1)
        best = result["best_epoch_by_val_loss"]
        axes[0, column].plot(epochs, history["accuracy"], label="Training")
        axes[0, column].plot(epochs, history["val_accuracy"], label="Validation")
        axes[0, column].axvline(best, color="gray", linestyle="--", label="Best validation loss")
        axes[0, column].set_title(f"{title}: accuracy")
        axes[1, column].plot(epochs, history["loss"], label="Training")
        axes[1, column].plot(epochs, history["val_loss"], label="Validation")
        axes[1, column].axvline(best, color="gray", linestyle="--", label="Best validation loss")
        axes[1, column].set_title(f"{title}: loss")
        for row in (0, 1):
            axes[row, column].set_xlabel("Epoch")
            axes[row, column].legend(fontsize=8)
            axes[row, column].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "phase5_training_curves.png", dpi=150)
    plt.close(fig)


def main() -> int:
    plan = json.loads((OUT / "experiment_plan.json").read_text(encoding="utf-8"))
    models = available_models()
    summaries = analyze_groups(models)
    thresholds = threshold_analysis(models, plan)
    plot_phase5_curves()
    for name, summary in summaries.items():
        pooled = summary["pooled_image_level"]
        print(
            name,
            "pooled accuracy", round(pooled["accuracy"], 4),
            "groups", summary["patient_groups"],
            "unweighted group accuracy", round(summary["unweighted_mean_of_group_accuracies"]["mean"], 4),
            "proposed threshold", thresholds["models"][name]["proposed_threshold"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
