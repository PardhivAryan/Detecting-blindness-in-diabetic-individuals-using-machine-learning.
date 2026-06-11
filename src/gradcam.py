from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from preprocess import load_image, preprocess_for_prediction, resize_to_224
from utils import CLASS_NAMES, ensure_dir, load_config


def find_last_conv_layer(model: tf.keras.Model, preferred_name: str | None = None) -> tf.keras.layers.Layer:
    """Find the last Conv2D layer, searching nested models too."""

    if preferred_name:
        for layer in model.layers:
            if layer.name == preferred_name:
                return layer
            if isinstance(layer, tf.keras.Model):
                try:
                    return layer.get_layer(preferred_name)
                except ValueError:
                    pass

    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer
        if isinstance(layer, tf.keras.Model):
            for nested in reversed(layer.layers):
                if isinstance(nested, tf.keras.layers.Conv2D):
                    return nested
    raise ValueError("Could not find a Conv2D layer for Grad-CAM.")


def build_grad_model(model: tf.keras.Model, conv_layer: tf.keras.layers.Layer) -> tf.keras.Model:
    """Create a model that returns convolution activations and predictions."""

    return tf.keras.Model(model.inputs, [conv_layer.output, model.output])


def build_nested_resnet_grad_models(
    model: tf.keras.Model,
    last_conv_layer_name: str,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Fallback for models where ResNet50 is nested as resnet50_base."""

    base_model = model.get_layer("resnet50_base")
    conv_layer = base_model.get_layer(last_conv_layer_name)
    conv_model = tf.keras.Model(
        base_model.inputs,
        [conv_layer.output, base_model.output],
        name="resnet50_gradcam_features",
    )

    classifier_input = tf.keras.Input(shape=base_model.output_shape[1:])
    x = classifier_input
    use_layers = False
    for layer in model.layers:
        if layer.name == "resnet50_base":
            use_layers = True
            continue
        if not use_layers or isinstance(layer, tf.keras.layers.InputLayer):
            continue
        x = layer(x)
    classifier_model = tf.keras.Model(classifier_input, x, name="gradcam_classifier_head")
    return conv_model, classifier_model


def generate_gradcam(
    model: tf.keras.Model,
    image_batch: np.ndarray,
    class_index: int | None = None,
    last_conv_layer_name: str | None = "conv5_block3_out",
) -> tuple[np.ndarray, int, np.ndarray]:
    """Generate a normalized Grad-CAM heatmap."""

    # The training model nests ResNet50 inside an outer classifier model.
    # Keras 3 can fail when an inner-layer output is wired directly to the
    # outer model output, so handle that architecture explicitly.
    try:
        model.get_layer("resnet50_base")
        conv_model, classifier_model = build_nested_resnet_grad_models(
            model, last_conv_layer_name or "conv5_block3_out"
        )
        with tf.GradientTape() as tape:
            conv_outputs, base_outputs = conv_model(image_batch)
            predictions = classifier_model(base_outputs)
            if class_index is None:
                class_index = int(tf.argmax(predictions[0]))
            class_score = predictions[:, class_index]
    except ValueError:
        conv_layer = find_last_conv_layer(model, preferred_name=last_conv_layer_name)
        grad_model = build_grad_model(model, conv_layer)
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(image_batch)
            if class_index is None:
                class_index = int(tf.argmax(predictions[0]))
            class_score = predictions[:, class_index]

    gradients = tape.gradient(class_score, conv_outputs)
    if gradients is None:
        raise RuntimeError(
            "Could not compute Grad-CAM gradients. Check that the selected "
            "last convolution layer belongs to the model used for prediction."
        )

    pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_gradients[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + tf.keras.backend.epsilon())
    return heatmap.numpy(), class_index, predictions[0].numpy()


def generate_gradcam_legacy(
    model: tf.keras.Model,
    image_batch: np.ndarray,
    class_index: int | None = None,
    last_conv_layer_name: str | None = "conv5_block3_out",
) -> tuple[np.ndarray, int, np.ndarray]:
    """Legacy implementation kept for reference."""

    try:
        conv_layer = find_last_conv_layer(model, preferred_name=last_conv_layer_name)
        grad_model = build_grad_model(model, conv_layer)
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(image_batch)
            if class_index is None:
                class_index = int(tf.argmax(predictions[0]))
            class_score = predictions[:, class_index]
    except ValueError:
        conv_model, classifier_model = build_nested_resnet_grad_models(
            model, last_conv_layer_name or "conv5_block3_out"
        )
        with tf.GradientTape() as tape:
            conv_outputs, base_outputs = conv_model(image_batch)
            predictions = classifier_model(base_outputs)
            if class_index is None:
                class_index = int(tf.argmax(predictions[0]))
            class_score = predictions[:, class_index]

    gradients = tape.gradient(class_score, conv_outputs)
    pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_gradients[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + tf.keras.backend.epsilon())
    return heatmap.numpy(), class_index, predictions[0].numpy()


def overlay_heatmap(original_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Overlay a Grad-CAM heatmap on an RGB image."""

    heatmap_resized = cv2.resize(heatmap, (original_rgb.shape[1], original_rgb.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(original_rgb, 1 - alpha, heatmap_color, alpha, 0)
    return overlay


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM for a fundus image.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", default="models/dr_resnet50_best.keras")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--class-index", type=int, default=None)
    parser.add_argument("--last-conv-layer", default="conv5_block3_out")
    args = parser.parse_args()

    image_path = Path(args.image)
    model_path = Path(args.model)
    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    config = load_config(args.config)
    image_size = int(config["training"]["image_size"])
    class_names = [config["classes"][index] for index in sorted(config["classes"])]

    model = tf.keras.models.load_model(model_path, compile=False)
    preprocessed = preprocess_for_prediction(
        image_path,
        image_size=image_size,
        use_circular_crop=bool(config["training"]["use_circular_crop"]),
        use_clahe=bool(config["training"]["use_clahe"]),
    )
    image_batch = np.expand_dims(preprocessed, axis=0)
    heatmap, predicted_index, probabilities = generate_gradcam(
        model,
        image_batch,
        class_index=args.class_index,
        last_conv_layer_name=args.last_conv_layer,
    )

    original = resize_to_224(load_image(image_path), image_size=image_size)
    overlay = overlay_heatmap(original, heatmap)
    output_dir = ensure_dir("outputs/gradcam")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"gradcam_{image_path.stem}_{timestamp}.png"
    cv2.imwrite(str(output_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    print(f"Predicted class: {predicted_index} = {class_names[predicted_index]}")
    print(f"Confidence: {float(probabilities[predicted_index]) * 100:.2f}%")
    print(f"Saved Grad-CAM overlay to: {output_path}")


if __name__ == "__main__":
    main()
