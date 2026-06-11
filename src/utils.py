from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


CLASS_NAMES: dict[int, str] = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def project_root() -> Path:
    """Return the current project root.

    All scripts are intended to be run from the repository root, as shown in
    the README command flow.
    """

    return Path.cwd()


def resolve_path(path: str | Path, root: Path | None = None) -> Path:
    """Resolve a config path relative to the project root."""

    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return (root or project_root()) / candidate


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load YAML config with a helpful error if it is missing."""

    path = resolve_path(config_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Config file not found: {path}. Run from project root or pass --config."
        )
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if needed and return it as a Path."""

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_parent(path: str | Path) -> Path:
    """Create the parent folder for a file path."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def set_global_seed(seed: int) -> None:
    """Set common random seeds for reproducible splits and sampling."""

    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
    except Exception:
        # TensorFlow may not be installed when only preparing data.
        pass


def save_json(data: dict[str, Any], path: str | Path) -> None:
    """Save a JSON file with consistent formatting."""

    path = ensure_parent(path)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def rel_posix(path: str | Path, root: Path | None = None) -> str:
    """Return a stable POSIX-style relative path when possible."""

    path = Path(path)
    root = root or project_root()
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def find_existing_dataset_dir(preferred: str = "datasets") -> Path:
    """Find datasets/ even if a local filesystem used a different case."""

    direct = Path(preferred)
    if direct.exists():
        return direct

    for path in Path.cwd().iterdir():
        if path.is_dir() and path.name.lower() == preferred.lower():
            return path

    raise FileNotFoundError(
        "Dataset directory not found. Expected a folder named datasets/ "
        "containing the downloaded ZIP files."
    )


def print_distribution(title: str, counts: Any) -> None:
    """Print a compact distribution table from a Series or mapping."""

    print(f"\n{title}")
    if hasattr(counts, "items"):
        iterator = counts.items()
    else:
        iterator = counts
    for key, value in iterator:
        print(f"  {key}: {value}")

