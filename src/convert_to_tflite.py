from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

from utils import ensure_dir, load_config, resolve_path


def file_size_mb(path: Path) -> float:
    """Return file size in megabytes."""

    return path.stat().st_size / (1024 * 1024)


def write_labels(labels_path: Path, class_names: list[str]) -> None:
    """Write one class label per line for TensorFlow Lite consumers."""

    labels_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path.write_text("\n".join(class_names) + "\n", encoding="utf-8")


def convert_model(model_path: Path, tflite_path: Path, quantized_path: Path) -> None:
    """Convert a Keras model to standard and dynamically quantized TFLite."""

    model = tf.keras.models.load_model(model_path, compile=False)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    tflite_path.write_bytes(tflite_model)

    quant_converter = tf.lite.TFLiteConverter.from_keras_model(model)
    quant_converter.optimizations = [tf.lite.Optimize.DEFAULT]
    quantized_model = quant_converter.convert()
    quantized_path.write_bytes(quantized_model)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Keras DR model to TensorFlow Lite.")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    model_path = resolve_path(config["paths"]["best_model"])
    tflite_path = resolve_path(config["paths"]["tflite_model"])
    quantized_path = resolve_path(config["paths"]["quantized_tflite_model"])
    labels_path = resolve_path("models/labels.txt")

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Run training first.")

    ensure_dir(tflite_path.parent)
    class_names = [config["classes"][index] for index in sorted(config["classes"])]
    write_labels(labels_path, class_names)
    convert_model(model_path, tflite_path, quantized_path)

    print("Model size comparison:")
    print(f"  Keras model: {file_size_mb(model_path):.2f} MB")
    print(f"  TFLite model: {file_size_mb(tflite_path):.2f} MB")
    print(f"  Quantized TFLite model: {file_size_mb(quantized_path):.2f} MB")
    print(f"Saved labels to: {labels_path}")


if __name__ == "__main__":
    main()
