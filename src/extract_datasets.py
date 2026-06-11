from __future__ import annotations

import argparse
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

from utils import ensure_dir, find_existing_dataset_dir


RAW_TARGETS = {
    "eyepacs": Path("data/raw/eyepacs"),
    "aptos2019": Path("data/raw/aptos2019"),
    "idrid": Path("data/raw/idrid"),
}


@dataclass
class ZipDetection:
    source: str
    zip_path: Path
    score: int
    matched_terms: list[str]


def safe_members(zip_file: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    """Return members that cannot escape the extraction directory."""

    members: list[zipfile.ZipInfo] = []
    for info in zip_file.infolist():
        member_path = Path(info.filename)
        if member_path.is_absolute() or ".." in member_path.parts:
            print(f"Skipping unsafe ZIP member: {info.filename}")
            continue
        members.append(info)
    return members


def safe_extract(zip_path: Path, destination: Path) -> None:
    """Extract a ZIP file while preventing path traversal."""

    ensure_dir(destination)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(destination, members=safe_members(archive))


def preview_zip_names(zip_path: Path, limit: int = 5000) -> list[str]:
    """Read ZIP member names without extracting the dataset."""

    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
    if len(names) > limit:
        return names[:limit] + names[-limit:]
    return names


def score_zip(zip_path: Path) -> list[ZipDetection]:
    """Score a ZIP against each supported dataset using filename and members."""

    lower_name = zip_path.name.lower()
    try:
        members = [name.lower() for name in preview_zip_names(zip_path)]
    except zipfile.BadZipFile:
        print(f"Skipping invalid ZIP file: {zip_path}")
        return []

    blob = "\n".join([lower_name, *members])
    rules = {
        "eyepacs": [
            "eyepacs",
            "trainlabels",
            "trainlabels.csv",
            "train.zip",
            "augmented_resized",
            "dr_unified",
        ],
        "aptos2019": [
            "aptos",
            "aptos2019",
            "train.csv",
            "train_images",
            "valid.csv",
            "val_images",
        ],
        "idrid": [
            "idrid",
            "disease grading",
            "groundtruth",
            "groundtruths",
            "original images",
            "retinopathy grade",
        ],
    }

    detections: list[ZipDetection] = []
    for source, terms in rules.items():
        matched = [term for term in terms if term in blob]
        score = len(matched)
        # Dataset names in the ZIP filename are strong evidence.
        if source.replace("2019", "") in lower_name:
            score += 3
        if source == "idrid" and "disease grading" in lower_name:
            score += 3
        if score > 0:
            detections.append(ZipDetection(source, zip_path, score, matched))
    return detections


def choose_best_zips(zip_paths: list[Path]) -> dict[str, ZipDetection]:
    """Choose the highest scoring ZIP for each dataset source."""

    best: dict[str, ZipDetection] = {}
    print("Scanning ZIP files:")
    for zip_path in zip_paths:
        detections = score_zip(zip_path)
        if not detections:
            print(f"  {zip_path}: no known dataset pattern detected")
            continue
        for detection in detections:
            print(
                f"  {zip_path} -> {detection.source} "
                f"(score={detection.score}, matched={detection.matched_terms})"
            )
            current = best.get(detection.source)
            if current is None or detection.score > current.score:
                best[detection.source] = detection
    return best


def has_extracted_content(path: Path) -> bool:
    """Check whether an extraction target already contains files."""

    return path.exists() and any(path.iterdir())


def extract_nested_zips(root: Path, force: bool = False, max_depth: int = 2) -> None:
    """Extract nested ZIPs such as EyePACS train.zip or trainLabels.csv.zip."""

    for depth in range(max_depth):
        nested_zips = sorted(root.rglob("*.zip"))
        if not nested_zips:
            return
        extracted_any = False
        for nested in nested_zips:
            target = nested.with_suffix("")
            if target.exists() and target.is_file():
                target = nested.parent / f"{nested.stem}_extracted"
            marker = target / ".extracted_from_nested_zip"
            if marker.exists() and not force:
                continue
            if target.exists() and any(target.iterdir()) and not force:
                continue
            if force and target.exists():
                shutil.rmtree(target)
            print(f"  Extracting nested ZIP: {nested} -> {target}")
            try:
                safe_extract(nested, target)
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(f"Extracted from {nested.name}\n", encoding="utf-8")
                extracted_any = True
            except zipfile.BadZipFile:
                print(f"  Warning: nested ZIP is invalid and was skipped: {nested}")
        if not extracted_any:
            return
        print(f"  Nested extraction pass {depth + 1} complete")


def extract_dataset(detection: ZipDetection, destination: Path, force: bool) -> None:
    """Extract one detected dataset ZIP into the configured raw folder."""

    if has_extracted_content(destination) and not force:
        print(f"{detection.source}: already extracted at {destination}; skipping")
        extract_nested_zips(destination, force=False)
        return

    if force and destination.exists():
        print(f"{detection.source}: --force enabled; clearing {destination}")
        shutil.rmtree(destination)

    print(f"{detection.source}: extracting {detection.zip_path} -> {destination}")
    safe_extract(detection.zip_path, destination)
    extract_nested_zips(destination, force=force)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract local DR dataset ZIP files.")
    parser.add_argument("--datasets-dir", default="datasets", help="Folder containing ZIP files")
    parser.add_argument("--force", action="store_true", help="Re-extract even if raw folders exist")
    args = parser.parse_args()

    datasets_dir = find_existing_dataset_dir(args.datasets_dir)
    zip_paths = sorted(datasets_dir.rglob("*.zip"))
    if not zip_paths:
        raise FileNotFoundError(
            f"No ZIP files found in {datasets_dir}. Place EyePACS, APTOS 2019, "
            "and IDRiD Disease Grading ZIP files there."
        )

    best = choose_best_zips(zip_paths)
    print("\nDetected dataset ZIPs:")
    for source in RAW_TARGETS:
        detection = best.get(source)
        if detection is None:
            print(f"  {source}: NOT FOUND")
        else:
            print(f"  {source}: {detection.zip_path} (score={detection.score})")

    missing = [source for source in RAW_TARGETS if source not in best]
    if missing:
        raise FileNotFoundError(
            "Could not detect required dataset ZIP(s): "
            f"{', '.join(missing)}. Rename is not required, but the ZIP must contain "
            "recognizable labels/folders such as train.csv, trainLabels.csv, "
            "or IDRiD Groundtruths."
        )

    for source, destination in RAW_TARGETS.items():
        extract_dataset(best[source], destination, force=args.force)

    print("\nExtraction complete.")


if __name__ == "__main__":
    main()
