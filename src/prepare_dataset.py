from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

from utils import (
    CLASS_NAMES,
    IMAGE_EXTENSIONS,
    ensure_dir,
    load_config,
    print_distribution,
    rel_posix,
    resolve_path,
    set_global_seed,
)


TEXT_LABELS = {
    "no dr": 0,
    "normal": 0,
    "healthy": 0,
    "mild": 1,
    "moderate": 2,
    "severe": 3,
    "proliferative": 4,
    "pdr": 4,
}


def normalize_column_name(name: object) -> str:
    """Normalize column names from CSV/XLSX files."""

    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def normalize_label(value: object) -> int | None:
    """Map labels from supported datasets into 0..4 DR severity classes."""

    if pd.isna(value):
        return None

    if isinstance(value, str):
        text = value.strip().lower()
        if text == "":
            return None
        try:
            numeric = int(float(text))
            if numeric in CLASS_NAMES:
                return numeric
        except ValueError:
            pass

        for key, label in TEXT_LABELS.items():
            if key in text:
                return label
        return None

    try:
        numeric = int(value)
        if numeric in CLASS_NAMES:
            return numeric
    except (TypeError, ValueError):
        return None

    return None


def clean_stem(path_or_name: str | Path) -> str:
    """Create a loose image id used for matching label rows to files."""

    stem = Path(str(path_or_name)).stem.lower()
    # Common EyePACS resized copies append hints such as -600 or -GF.
    stem = re.sub(r"-(600|gf)$", "", stem)
    return stem


def find_images(root: Path) -> list[Path]:
    """Find image files recursively."""

    return [
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and not path.name.startswith("._")
    ]


def build_image_index(images: list[Path]) -> dict[str, dict[str, list[Path]]]:
    """Build several indexes because each dataset names images differently."""

    index: dict[str, dict[str, list[Path]]] = {
        "name": defaultdict(list),
        "stem": defaultdict(list),
        "clean_stem": defaultdict(list),
    }
    for path in images:
        index["name"][path.name.lower()].append(path)
        index["stem"][path.stem.lower()].append(path)
        index["clean_stem"][clean_stem(path)].append(path)
    return index


def candidate_preference(path: Path, label_file: Path | None = None) -> tuple[int, int]:
    """Prefer the candidate that best matches the current label file."""

    text = path.as_posix().lower()
    score = 0
    if "augmented" in text:
        score -= 4
    if "-gf" in path.stem.lower():
        score -= 2
    if label_file is not None:
        label_text = label_file.as_posix().lower()
        if "training" in label_text and "training" in text:
            score += 5
        if "testing" in label_text and "testing" in text:
            score += 5
        if "train" in label_text and "train" in text:
            score += 2
        if "valid" in label_text and ("valid" in text or "val" in text):
            score += 2
    return (-score, len(text))


def match_image(identifier: object, index: dict[str, dict[str, list[Path]]], label_file: Path | None) -> Path | None:
    """Find the image file for a label row."""

    if pd.isna(identifier):
        return None
    raw = str(identifier).strip()
    if raw == "":
        return None

    candidates: list[Path] = []
    key_name = Path(raw).name.lower()
    key_stem = Path(raw).stem.lower()
    for key, value in [
        ("name", key_name),
        ("stem", key_stem),
        ("clean_stem", clean_stem(raw)),
    ]:
        candidates.extend(index[key].get(value, []))

    # If the label id has no suffix, try all known image suffixes.
    if not Path(raw).suffix:
        for ext in IMAGE_EXTENSIONS:
            candidates.extend(index["name"].get(f"{key_name}{ext}", []))

    if not candidates:
        return None

    unique_candidates = sorted(set(candidates), key=lambda path: candidate_preference(path, label_file))
    return unique_candidates[0]


def find_label_files(root: Path) -> list[Path]:
    """Find CSV/XLSX label files recursively."""

    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".csv", ".xlsx", ".xls"}
        and not path.name.startswith("._")
    )


def read_label_file(path: Path) -> pd.DataFrame | None:
    """Read a CSV or spreadsheet label file."""

    try:
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path)
        return pd.read_excel(path)
    except Exception as exc:
        print(f"Warning: could not read label file {path}: {exc}")
        return None


def choose_image_column(df: pd.DataFrame) -> str | None:
    """Choose the most likely image identifier column."""

    columns = {normalize_column_name(col): col for col in df.columns}
    preferred = [
        "image",
        "image_name",
        "image_id",
        "id_code",
        "id",
        "filename",
        "file_name",
        "file",
    ]
    for name in preferred:
        if name in columns:
            return columns[name]

    object_columns = [col for col in df.columns if df[col].dtype == "object"]
    return object_columns[0] if object_columns else None


def choose_label_column(df: pd.DataFrame, image_column: str | None) -> str | None:
    """Choose the column that looks like a 0..4 DR grade."""

    best_column: str | None = None
    best_score = -1
    for column in df.columns:
        if column == image_column:
            continue
        normalized = normalize_column_name(column)
        labels = df[column].map(normalize_label)
        valid_count = int(labels.notna().sum())
        if valid_count == 0:
            continue

        score = valid_count
        if normalized in {"diagnosis", "level", "label", "class", "target"}:
            score += 1000
        if "retinopathy" in normalized and "grade" in normalized:
            score += 1000
        if "dr" in normalized and "grade" in normalized:
            score += 500
        if "risk" in normalized or "macular" in normalized:
            score -= 1000

        if score > best_score:
            best_column = column
            best_score = score
    return best_column


def records_from_label_files(source: str, root: Path, images: list[Path]) -> pd.DataFrame:
    """Build records using explicit CSV/XLSX labels."""

    index = build_image_index(images)
    records: list[dict[str, object]] = []
    missing_refs = 0

    for label_file in find_label_files(root):
        df = read_label_file(label_file)
        if df is None or df.empty:
            continue

        image_column = choose_image_column(df)
        label_column = choose_label_column(df, image_column)
        if image_column is None or label_column is None:
            print(f"Skipping label file without usable image/label columns: {label_file}")
            continue

        print(
            f"{source}: using labels from {label_file} "
            f"(image column={image_column}, label column={label_column})"
        )
        for _, row in df.iterrows():
            label = normalize_label(row[label_column])
            if label is None:
                continue
            image_path = match_image(row[image_column], index, label_file)
            if image_path is None:
                missing_refs += 1
                continue
            records.append(
                {
                    "path": image_path,
                    "label": label,
                    "source": source,
                    "original_filename": image_path.name,
                    "label_source": rel_posix(label_file),
                }
            )

    if missing_refs:
        print(f"{source}: warning: {missing_refs} label rows did not match an image file")

    return pd.DataFrame(records)


def records_from_class_folders(source: str, images: list[Path]) -> pd.DataFrame:
    """Use class folder names 0..4 as labels when CSV labels are unavailable."""

    records: list[dict[str, object]] = []
    for image_path in images:
        label = None
        for parent in image_path.parents:
            if parent.name in {"0", "1", "2", "3", "4"}:
                label = int(parent.name)
                break
        if label is None:
            continue
        records.append(
            {
                "path": image_path,
                "label": label,
                "source": source,
                "original_filename": image_path.name,
                "label_source": "class_folder",
            }
        )
    if records:
        print(f"{source}: found {len(records)} images labeled by class folders")
    return pd.DataFrame(records)


def deduplicate_records(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Remove duplicate records while preferring explicit labels and originals."""

    if df.empty:
        return df

    def preference(row: pd.Series) -> tuple[int, int]:
        path = Path(row["path"])
        source_score = 10 if row.get("label_source") != "class_folder" else 0
        if "augmented" in path.as_posix().lower():
            source_score -= 4
        if "-gf" in path.stem.lower():
            source_score -= 2
        return (-source_score, len(path.as_posix()))

    df = df.copy()
    df["_dedupe_key"] = df["path"].map(lambda path: clean_stem(path))
    df["_pref"] = df.apply(preference, axis=1)
    df = df.sort_values("_pref").drop_duplicates("_dedupe_key", keep="first")
    df = df.drop(columns=["_dedupe_key", "_pref"])
    print(f"{source}: {len(df)} labeled images after de-duplication")
    return df


def collect_source_records(source: str, root: Path) -> pd.DataFrame:
    """Collect all usable image-label records for one raw dataset."""

    if not root.exists():
        raise FileNotFoundError(f"Raw dataset folder not found for {source}: {root}")

    images = find_images(root)
    if not images:
        raise FileNotFoundError(
            f"No images found for {source} in {root}. Run src/extract_datasets.py first."
        )

    label_records = records_from_label_files(source, root, images)
    folder_records = records_from_class_folders(source, images)
    combined = pd.concat([label_records, folder_records], ignore_index=True)
    if combined.empty:
        raise FileNotFoundError(
            f"No labels found for {source}. Expected CSV/XLSX labels such as "
            "train.csv, trainLabels.csv, IDRiD Disease Grading labels, or "
            "class folders named 0..4."
        )

    combined = combined[combined["label"].isin(CLASS_NAMES.keys())]
    return deduplicate_records(combined, source)


def stratified_sample(df: pd.DataFrame, target_count: int, seed: int, source: str) -> pd.DataFrame:
    """Sample approximately proportionally by label without inventing data."""

    if len(df) <= target_count:
        print(
            f"{source}: warning: requested {target_count} images but only "
            f"{len(df)} labeled images are available. Using all available images."
        )
        return df.sample(frac=1, random_state=seed).reset_index(drop=True)

    counts = df["label"].value_counts().sort_index()
    total = int(counts.sum())
    raw_alloc = counts / total * target_count
    allocation = raw_alloc.astype(int)

    # Keep rare classes represented when possible.
    for label in counts.index:
        if allocation[label] == 0 and counts[label] > 0 and allocation.sum() < target_count:
            allocation[label] = 1

    while allocation.sum() < target_count:
        remainders = (raw_alloc - allocation).sort_values(ascending=False)
        added = False
        for label in remainders.index:
            if allocation[label] < counts[label]:
                allocation[label] += 1
                added = True
                break
        if not added:
            break

    while allocation.sum() > target_count:
        label = allocation.sort_values(ascending=False).index[0]
        allocation[label] -= 1

    sampled_frames: list[pd.DataFrame] = []
    for label, n_rows in allocation.items():
        available = df[df["label"] == label]
        if n_rows > len(available):
            print(
                f"{source}: warning: class {label} requested {n_rows} images but "
                f"only {len(available)} are available. Using all available."
            )
            n_rows = len(available)
        sampled_frames.append(available.sample(n=int(n_rows), random_state=seed))

    sampled = pd.concat(sampled_frames, ignore_index=True)
    return sampled.sample(frac=1, random_state=seed).reset_index(drop=True)


def save_as_clean_jpeg(source_path: Path, destination: Path) -> bool:
    """Validate an image and save it as RGB JPEG for consistent downstream use."""

    try:
        with Image.open(source_path) as image:
            image.verify()
        with Image.open(source_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            destination.parent.mkdir(parents=True, exist_ok=True)
            image.save(destination, format="JPEG", quality=95)
        return True
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        print(f"Warning: corrupted or unreadable image skipped: {source_path} ({exc})")
        return False


def write_processed_dataset(selected: pd.DataFrame, image_dir: Path, labels_csv: Path) -> int:
    """Copy validated selected images into data/processed/images and write labels."""

    ensure_dir(image_dir)
    if image_dir.exists():
        for old_image in image_dir.glob("*"):
            if old_image.is_file():
                old_image.unlink()

    processed_records: list[dict[str, object]] = []
    corrupted = 0
    counters = defaultdict(int)

    for _, row in selected.iterrows():
        source = str(row["source"])
        counters[source] += 1
        new_name = f"{source}_{counters[source]:06d}.jpg"
        destination = image_dir / new_name
        if not save_as_clean_jpeg(Path(row["path"]), destination):
            corrupted += 1
            continue
        processed_records.append(
            {
                "image_path": rel_posix(destination),
                "label": int(row["label"]),
                "source": source,
                "original_filename": row["original_filename"],
            }
        )

    labels_df = pd.DataFrame(processed_records)
    labels_csv.parent.mkdir(parents=True, exist_ok=True)
    labels_df.to_csv(labels_csv, index=False)
    return corrupted


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the 3500-image DR dataset.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config["training"]["random_seed"])
    set_global_seed(seed)

    raw_dir = resolve_path(config["dataset"]["raw_dir"])
    image_dir = resolve_path(config["dataset"]["image_dir"])
    labels_csv = resolve_path(config["dataset"]["labels_csv"])
    target_counts = config["dataset"]["target_counts"]

    selected_frames: list[pd.DataFrame] = []
    for source, target_count in target_counts.items():
        source_root = raw_dir / source
        source_records = collect_source_records(source, source_root)
        print_distribution(
            f"{source} available class distribution",
            source_records["label"].value_counts().sort_index(),
        )
        sampled = stratified_sample(source_records, int(target_count), seed, source)
        selected_frames.append(sampled)

    selected = pd.concat(selected_frames, ignore_index=True)
    corrupted = write_processed_dataset(selected, image_dir, labels_csv)
    labels_df = pd.read_csv(labels_csv)

    print("\nPrepared dataset summary")
    print(f"  total selected images: {len(labels_df)}")
    print(f"  corrupted/skipped image count: {corrupted}")
    print_distribution("Source distribution", labels_df["source"].value_counts())
    print_distribution("Class distribution", labels_df["label"].value_counts().sort_index())
    print(f"\nSaved labels to: {labels_csv}")


if __name__ == "__main__":
    main()
