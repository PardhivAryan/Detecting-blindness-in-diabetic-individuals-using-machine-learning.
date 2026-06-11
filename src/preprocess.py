from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

from utils import ensure_dir, load_config, resolve_path


def convert_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert grayscale, BGRA, or RGBA images to RGB."""

    if image is None:
        raise ValueError("Image array is None")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[-1] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    if image.shape[-1] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    raise ValueError(f"Unsupported image shape: {image.shape}")


def load_image(path: str | Path) -> np.ndarray:
    """Load an image from disk as RGB uint8."""

    path = Path(path)
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return convert_to_rgb(image)


def resize_to_224(image: np.ndarray, image_size: int = 224) -> np.ndarray:
    """Resize an image to the model input size."""

    return cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)


def circular_crop(image: np.ndarray) -> np.ndarray:
    """Mask the image outside the circular fundus region."""

    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    radius = min(center[0], center[1], width - center[0], height - center[1])
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(mask, center, radius, 255, thickness=-1)
    return cv2.bitwise_and(image, image, mask=mask)


def clahe_preprocess(image: np.ndarray) -> np.ndarray:
    """Apply CLAHE to improve local contrast in the fundus image."""

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    enhanced_lab = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)


def resnet50_preprocess(image: np.ndarray) -> np.ndarray:
    """Apply the same preprocessing used by Keras ResNet50."""

    return preprocess_input(image.astype(np.float32))


def preprocess_for_prediction(
    image_path: str | Path,
    image_size: int = 224,
    use_circular_crop: bool = True,
    use_clahe: bool = False,
) -> np.ndarray:
    """Load and preprocess a single image for Keras prediction."""

    image = load_image(image_path)
    image = resize_to_224(image, image_size=image_size)
    if use_circular_crop:
        image = circular_crop(image)
    if use_clahe:
        image = clahe_preprocess(image)
    return resnet50_preprocess(image)


def _tf_circular_crop(image: tf.Tensor) -> tf.Tensor:
    """TensorFlow implementation of circular crop for tf.data."""

    shape = tf.shape(image)
    height = shape[0]
    width = shape[1]
    yy, xx = tf.meshgrid(tf.range(height), tf.range(width), indexing="ij")
    center_y = height // 2
    center_x = width // 2
    radius = tf.minimum(center_y, center_x)
    dist = tf.square(yy - center_y) + tf.square(xx - center_x)
    mask = tf.cast(dist <= tf.square(radius), image.dtype)
    mask = tf.expand_dims(mask, axis=-1)
    return image * mask


def _clahe_py_function(image: tf.Tensor) -> tf.Tensor:
    """Run OpenCV CLAHE from a TensorFlow pipeline."""

    def _apply(np_image: np.ndarray) -> np.ndarray:
        np_image = np_image.astype(np.uint8)
        return clahe_preprocess(np_image).astype(np.float32)

    enhanced = tf.py_function(_apply, [image], Tout=tf.float32)
    enhanced.set_shape(image.shape)
    return enhanced


def build_tf_dataset(
    dataframe: pd.DataFrame,
    image_size: int = 224,
    batch_size: int = 32,
    shuffle: bool = False,
    augment_model: tf.keras.Model | None = None,
    use_circular_crop: bool = True,
    use_clahe: bool = False,
) -> tf.data.Dataset:
    """Build a TensorFlow dataset from a dataframe with image_path and label."""

    paths = dataframe["image_path"].astype(str).to_numpy()
    labels = dataframe["label"].astype("int32").to_numpy()
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(dataframe), reshuffle_each_iteration=True)

    def _load(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image_bytes = tf.io.read_file(path)
        image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
        image = tf.image.resize(image, (image_size, image_size))
        image = tf.cast(image, tf.float32)
        image.set_shape((image_size, image_size, 3))
        if use_circular_crop:
            image = _tf_circular_crop(image)
        if use_clahe:
            image = _clahe_py_function(image)
        if augment_model is not None:
            # Keras 3 preprocessing layers expect batched input inside tf.data.
            image = tf.expand_dims(image, axis=0)
            image = augment_model(image, training=True)
            image = tf.squeeze(image, axis=0)
        image = preprocess_input(image)
        return image, label

    dataset = dataset.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset


def save_preprocessing_samples(
    labels_csv: Path,
    output_dir: Path,
    image_size: int = 224,
    count: int = 8,
    use_circular_crop: bool = True,
    use_clahe: bool = False,
) -> None:
    """Save before/after samples for quick visual inspection."""

    output_dir = ensure_dir(output_dir)
    df = pd.read_csv(labels_csv).head(count)
    for index, row in df.iterrows():
        original = load_image(row["image_path"])
        resized = resize_to_224(original, image_size=image_size)
        processed = resized.copy()
        if use_circular_crop:
            processed = circular_crop(processed)
        if use_clahe:
            processed = clahe_preprocess(processed)

        fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
        axes[0].imshow(resized)
        axes[0].set_title("Original resized")
        axes[0].axis("off")
        axes[1].imshow(processed)
        axes[1].set_title("Preprocessed")
        axes[1].axis("off")
        fig.tight_layout()
        fig.savefig(output_dir / f"sample_{index + 1:02d}.png", dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Save preprocessing sample images.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()

    config = load_config(args.config)
    save_preprocessing_samples(
        labels_csv=resolve_path(config["dataset"]["labels_csv"]),
        output_dir=resolve_path("outputs/preprocessing_samples"),
        image_size=int(config["training"]["image_size"]),
        count=args.count,
        use_circular_crop=bool(config["training"]["use_circular_crop"]),
        use_clahe=bool(config["training"]["use_clahe"]),
    )
    print("Saved preprocessing samples to outputs/preprocessing_samples/")


if __name__ == "__main__":
    main()
