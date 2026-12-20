"""Safe extraction of the curated scientific data and checkpoint ZIP archives."""
from __future__ import annotations

from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("stability_constants", "bigsoldb_v2_2", "liu_extraction")


def safe_extract(archive_path: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            target = Path(info.filename)
            if target.is_absolute() or ".." in target.parts:
                raise ValueError(f"Unsafe archive member: {info.filename}")
        if archive.testzip() is not None:
            raise ValueError(f"Archive CRC check failed: {archive_path}")
        archive.extractall(destination)


def ensure_dataset(dataset: str) -> Path:
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")
    target = ROOT / "data" / dataset
    marker = target / "processed"
    if not marker.exists():
        safe_extract(ROOT / "data" / f"{dataset}.zip", ROOT / "data")
    if not marker.exists():
        raise FileNotFoundError(f"Dataset archive did not restore {marker}")
    return target


def ensure_checkpoints(dataset: str) -> Path:
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")
    target = ROOT / "checkpoints" / dataset
    if not target.exists():
        safe_extract(ROOT / "checkpoints" / f"{dataset}.zip", ROOT / "checkpoints")
    return target
