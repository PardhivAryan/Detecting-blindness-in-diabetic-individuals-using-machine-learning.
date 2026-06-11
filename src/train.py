from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

from model import build_resnet50_model, unfreeze_for_finetuning
from preprocess import build_tf_dataset, save_preprocessing_samples
from utils import ensure_dir, load_config, resolve_path, set_global_seed


def safe_stratified_split(
    df: pd.DataFrame,
    train_size: float,
    seed: int,
    label_column: str = "label",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use stratified split when every class has enough samples."""

    stratify = df[label_column]
    if stratify.value_counts().min() < 2:
        print("Warning: at least one class has fewer than 2 samples; using non-stratified split.")
        stratify = None
    train_df, other_df = train_test_split(
        df,
        train_size=train_size,
        random_state=seed,
        shuffle=True,
        stratify=stratify,
    )
    return train_df.reset_index(drop=True), other_df.reset_index(drop=True)


def create_splits(
    labels_df: pd.DataFrame,
    train_split: float,
    val_split: float,
    test_split: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create 70/15/15 train, validation, and test splits."""

    total = train_split + val_split + test_split
    if abs(total - 1.0) > 1e-6:
        raise ValueError("train_split + val_split + test_split must equal 1.0")

    train_df, temp_df = safe_stratified_split(labels_df, train_split, seed)
    relative_val = val_split / (val_split + test_split)
    val_df, test_df = safe_stratified_split(temp_df, relative_val, seed)
    return train_df, val_df, test_df


def build_augmentation(image_size: int) -> tf.keras.Sequential:
    """Create lightweight augmentation for training only."""

    return tf.keras.Sequential(
        [
            tf.keras.Input(shape=(image_size, image_size, 3)),
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.10),
            tf.keras.layers.RandomContrast(0.10),
        ],
        name="training_augmentation",
    )


def callbacks(best_model_path: Path, log_path: Path) -> list[tf.keras.callbacks.Callback]:
    """Training callbacks shared by both phases."""

    ensure_dir(best_model_path.parent)
    ensure_dir(log_path.parent)
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=best_model_path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(log_path, append=True),
    ]


def history_to_frame(history: tf.keras.callbacks.History, phase: str, epoch_offset: int) -> pd.DataFrame:
    """Convert a Keras History object into a dataframe."""

    frame = pd.DataFrame(history.history)
    frame.insert(0, "phase", phase)
    frame.insert(1, "epoch", range(epoch_offset + 1, epoch_offset + len(frame) + 1))
    return frame


def save_training_plots(history_df: pd.DataFrame, plots_dir: Path) -> None:
    """Save accuracy and loss curves."""

    ensure_dir(plots_dir)

    plt.figure(figsize=(8, 5))
    plt.plot(history_df["epoch"], history_df["accuracy"], label="train accuracy")
    if "val_accuracy" in history_df:
        plt.plot(history_df["epoch"], history_df["val_accuracy"], label="validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(plots_dir / "accuracy_curve.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history_df["epoch"], history_df["loss"], label="train loss")
    if "val_loss" in history_df:
        plt.plot(history_df["epoch"], history_df["val_loss"], label="validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(plots_dir / "loss_curve.png", dpi=150)
    plt.close()


def compute_balanced_class_weights(train_df: pd.DataFrame) -> dict[int, float]:
    """Compute class weights to reduce the impact of class imbalance."""

    classes = np.array(sorted(train_df["label"].unique()))
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_df["label"].to_numpy(),
    )
    return {int(label): float(weight) for label, weight in zip(classes, weights)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ResNet50 for diabetic retinopathy grading.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    training = config["training"]
    dataset_config = config["dataset"]
    paths = config["paths"]

    seed = int(training["random_seed"])
    set_global_seed(seed)

    labels_csv = resolve_path(dataset_config["labels_csv"])
    if not labels_csv.exists():
        raise FileNotFoundError(
            f"{labels_csv} not found. Run python src/prepare_dataset.py --config config.yaml first."
        )

    labels_df = pd.read_csv(labels_csv)
    train_df, val_df, test_df = create_splits(
        labels_df,
        float(training["train_split"]),
        float(training["val_split"]),
        float(training["test_split"]),
        seed,
    )

    processed_dir = resolve_path(dataset_config["processed_dir"])
    train_df.to_csv(processed_dir / "train.csv", index=False)
    val_df.to_csv(processed_dir / "val.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)
    print(f"Saved split CSVs to {processed_dir}")
    print(f"Train/val/test sizes: {len(train_df)}/{len(val_df)}/{len(test_df)}")

    image_size = int(training["image_size"])
    batch_size = int(training["batch_size"])
    use_clahe = bool(training["use_clahe"])
    use_circular_crop = bool(training["use_circular_crop"])

    save_preprocessing_samples(
        labels_csv=labels_csv,
        output_dir=resolve_path("outputs/preprocessing_samples"),
        image_size=image_size,
        count=8,
        use_circular_crop=use_circular_crop,
        use_clahe=use_clahe,
    )

    augmentation = build_augmentation(image_size)
    train_ds = build_tf_dataset(
        train_df,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=True,
        augment_model=augmentation,
        use_circular_crop=use_circular_crop,
        use_clahe=use_clahe,
    )
    val_ds = build_tf_dataset(
        val_df,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
        use_circular_crop=use_circular_crop,
        use_clahe=use_clahe,
    )

    best_model_path = resolve_path(paths["best_model"])
    final_model_path = resolve_path(paths["final_model"])
    metrics_dir = resolve_path("outputs/metrics")
    plots_dir = resolve_path("outputs/plots")
    log_path = metrics_dir / "training_log.csv"
    if log_path.exists():
        log_path.unlink()

    class_weight = compute_balanced_class_weights(train_df)
    print(f"Class weights: {class_weight}")

    model = build_resnet50_model(
        input_shape=(image_size, image_size, 3),
        num_classes=len(config["classes"]),
        learning_rate=float(training["learning_rate_top"]),
    )

    print("\nPhase 1: training classification head")
    history_top = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=int(training["epochs_top"]),
        callbacks=callbacks(best_model_path, log_path),
        class_weight=class_weight,
    )

    print("\nPhase 2: fine-tuning last ResNet layers")
    model = unfreeze_for_finetuning(
        model,
        learning_rate=float(training["learning_rate_finetune"]),
        train_last_n=30,
        num_classes=len(config["classes"]),
    )
    history_finetune = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=int(training["epochs_finetune"]),
        callbacks=callbacks(best_model_path, log_path),
        class_weight=class_weight,
    )

    history_df = pd.concat(
        [
            history_to_frame(history_top, "top", 0),
            history_to_frame(history_finetune, "finetune", len(history_top.history["loss"])),
        ],
        ignore_index=True,
    )
    ensure_dir(metrics_dir)
    history_df.to_csv(metrics_dir / "training_history.csv", index=False)
    save_training_plots(history_df, plots_dir)

    ensure_dir(final_model_path.parent)
    model.save(final_model_path)
    print(f"\nSaved best model to: {best_model_path}")
    print(f"Saved final model to: {final_model_path}")
    print("Saved training history and plots to outputs/")


if __name__ == "__main__":
    main()
