from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from preprocess import build_tf_dataset
from utils import CLASS_NAMES, ensure_dir, load_config, resolve_path, save_json


def save_confusion_matrix(
    matrix: np.ndarray,
    class_names: list[str],
    output_path: Path,
    title: str,
    normalize: bool = False,
) -> None:
    """Save a confusion matrix heatmap."""

    plt.figure(figsize=(8, 7))
    fmt = ".2f" if normalize else "d"
    sns.heatmap(
        matrix,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=False,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_class_distribution(test_df: pd.DataFrame, output_path: Path, class_names: list[str]) -> None:
    """Save the test split class distribution."""

    counts = test_df["label"].value_counts().reindex(range(len(class_names)), fill_value=0)
    plt.figure(figsize=(8, 5))
    sns.barplot(x=class_names, y=counts.values, color="#2f6f73")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.title("Test Class Distribution")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained DR model.")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    training = config["training"]
    test_csv = resolve_path(config["dataset"]["processed_dir"]) / "test.csv"
    model_path = resolve_path(config["paths"]["best_model"])
    metrics_dir = ensure_dir(resolve_path("outputs/metrics"))
    plots_dir = ensure_dir(resolve_path("outputs/plots"))

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Run training first.")
    if not test_csv.exists():
        raise FileNotFoundError(f"Test split not found: {test_csv}. Run training first.")

    class_names = [config["classes"][idx] for idx in sorted(config["classes"])]
    test_df = pd.read_csv(test_csv)
    test_ds = build_tf_dataset(
        test_df,
        image_size=int(training["image_size"]),
        batch_size=int(training["batch_size"]),
        shuffle=False,
        use_circular_crop=bool(training["use_circular_crop"]),
        use_clahe=bool(training["use_clahe"]),
    )

    model = tf.keras.models.load_model(model_path, compile=False)
    probabilities = model.predict(test_ds)
    y_pred = probabilities.argmax(axis=1)
    y_true = test_df["label"].astype(int).to_numpy()

    metrics = {
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    print("\nTest metrics")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0,
    )
    print("\nClassification report")
    print(report)

    (metrics_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    save_json(metrics, metrics_dir / "test_metrics.json")

    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float), where=row_sums != 0)

    save_confusion_matrix(
        matrix,
        class_names,
        metrics_dir / "confusion_matrix.png",
        "Confusion Matrix",
        normalize=False,
    )
    save_confusion_matrix(
        normalized,
        class_names,
        metrics_dir / "normalized_confusion_matrix.png",
        "Normalized Confusion Matrix",
        normalize=True,
    )
    save_class_distribution(test_df, plots_dir / "class_distribution.png", class_names)
    print("Saved evaluation outputs to outputs/metrics and outputs/plots.")


if __name__ == "__main__":
    main()

