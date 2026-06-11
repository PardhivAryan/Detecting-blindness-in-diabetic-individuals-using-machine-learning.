from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from preprocess import preprocess_for_prediction
from utils import CLASS_NAMES, load_config


def load_class_names(config_path: str | None = None) -> list[str]:
    """Load class names from config when available, otherwise use defaults."""

    if config_path is None:
        return [CLASS_NAMES[index] for index in sorted(CLASS_NAMES)]
    config = load_config(config_path)
    return [config["classes"][index] for index in sorted(config["classes"])]


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict DR stage for one fundus image.")
    parser.add_argument("--image", required=True, help="Path to an input image")
    parser.add_argument("--model", default="models/dr_resnet50_best.keras", help="Path to Keras model")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--no-circular-crop", action="store_true", help="Disable circular crop")
    parser.add_argument("--use-clahe", action="store_true", help="Enable CLAHE preprocessing")
    args = parser.parse_args()

    image_path = Path(args.image)
    model_path = Path(args.model)
    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    config = load_config(args.config)
    image_size = int(config["training"]["image_size"])
    class_names = load_class_names(args.config)

    image = preprocess_for_prediction(
        image_path,
        image_size=image_size,
        use_circular_crop=not args.no_circular_crop,
        use_clahe=args.use_clahe,
    )
    batch = np.expand_dims(image, axis=0)

    model = tf.keras.models.load_model(model_path, compile=False)
    probabilities = model.predict(batch, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_index])

    print(f"Predicted class: {predicted_index} = {class_names[predicted_index]}")
    print(f"Confidence: {confidence * 100:.2f}%")
    print("All class probabilities:")
    for index, probability in enumerate(probabilities):
        print(f"  {index} = {class_names[index]}: {float(probability) * 100:.2f}%")


if __name__ == "__main__":
    main()

