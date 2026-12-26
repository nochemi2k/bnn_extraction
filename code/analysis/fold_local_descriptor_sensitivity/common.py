"""Paths, schemas, and fixed protocol for the descriptor sensitivity analysis."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
ANALYSIS = "fold_local_descriptor_sensitivity"
RESULTS = ROOT / "results" / "stability_constants" / ANALYSIS
PREDICTIONS = ROOT / "predictions" / "stability_constants" / ANALYSIS
ORIGINAL_PREDICTIONS = ROOT / "predictions" / "stability_constants"
PROCESSED = ROOT / "data" / "stability_constants" / "processed"
SPLITS = ROOT / "data" / "stability_constants" / "splits" / "ds2_project_folds.json"
DEFAULT_OUTPUT = ROOT / "results" / "reproduction" / ANALYSIS
DEFAULT_CHECKPOINTS = ROOT / "checkpoints" / "retraining" / ANALYSIS

for path in (ROOT / "code", ROOT / "code" / "analysis"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

FOLDS = tuple(f"fold{i}" for i in range(5))
CANDIDATE = "DS2_RDKIT_MLPENS5_HETERO"
EXPECTED_RDKIT_COUNTS = dict(zip(FOLDS, (181, 179, 179, 181, 180)))
ENSEMBLE_SIZE = 5
MODEL_OFFSET = 20
BASE_SEED = 42
HIDDEN_DIMS = [512, 512, 256]
DROPOUT = 0.2
MC_PASSES = 30
MC_VALIDATION_PASSES = 30


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def schema_hash(names: list[str]) -> str:
    payload = json.dumps(list(names), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_schema(fold: str) -> dict:
    return read_json(RESULTS / "descriptor_selection" / f"{fold}.json")


def load_preprocessor(fold: str) -> dict:
    return read_json(RESULTS / "preprocessing" / f"{fold}_preprocessor.json")


def load_predictions(fold: str) -> pd.DataFrame:
    return pd.read_csv(PREDICTIONS / f"{fold}.csv.gz", low_memory=False)


def load_original_predictions(fold: str) -> pd.DataFrame:
    return pd.read_csv(ORIGINAL_PREDICTIONS / f"{fold}.csv.gz", low_memory=False)


def load_cohort() -> pd.DataFrame:
    path = PROCESSED / "ds2.csv"
    if not path.exists():
        raise FileNotFoundError(
            "Extract the stability-constant data first: "
            "python code/prepare_data.py --dataset stability_constants"
        )
    return pd.read_csv(path, low_memory=False)


def load_splits() -> dict:
    if not SPLITS.exists():
        raise FileNotFoundError(
            "Extract the stability-constant data first: "
            "python code/prepare_data.py --dataset stability_constants"
        )
    return read_json(SPLITS)


def validate_schema_and_preprocessor(fold: str) -> dict:
    schema = load_schema(fold)
    names = list(schema["selected_names"])
    canonical = read_json(RESULTS / "descriptor_selection" / "canonical_reproduction.json")
    canonical_names = set(canonical["selected_names"])
    if len(names) != EXPECTED_RDKIT_COUNTS[fold]:
        raise ValueError(f"{fold}: unexpected RDKit descriptor count")
    if len(names) != len(set(names)) or not set(names).issubset(canonical_names):
        raise ValueError(f"{fold}: descriptors are duplicated or outside the canonical schema")
    if len(schema["full_names"]) != 210 or len(set(schema["full_names"])) != 210:
        raise ValueError(f"{fold}: full RDKit descriptor inventory differs")
    if schema_hash(names) != schema["schema_hash"]:
        raise ValueError(f"{fold}: RDKit schema hash mismatch")
    feature_names = list(schema["feature_columns"])
    if feature_names[:len(names)] != [f"rdkit_{name}" for name in names]:
        raise ValueError(f"{fold}: feature order mismatch")
    if len(schema["non_rdkit_columns"]) != 27 or len(feature_names) != len(names) + 27:
        raise ValueError(f"{fold}: non-RDKit feature block mismatch")
    if schema_hash(feature_names) != schema["feature_columns_sha256"]:
        raise ValueError(f"{fold}: full feature hash mismatch")

    prep = load_preprocessor(fold)
    if prep["imputation"] is not False or prep["imputation_medians"] is not None:
        raise ValueError(f"{fold}: imputation must be disabled")
    mean = np.asarray(prep["scaler_mean"], dtype=float)
    scale = np.asarray(prep["scaler_scale"], dtype=float)
    if mean.shape != (len(feature_names),) or scale.shape != mean.shape:
        raise ValueError(f"{fold}: scaler width mismatch")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError(f"{fold}: invalid scaler")
    return {
        "selected_rdkit_n": len(names),
        "input_dim": len(feature_names),
        "schema_hash": schema["schema_hash"],
        "feature_columns_sha256": schema["feature_columns_sha256"],
        "strict_canonical_subset": True,
        "preprocessor_valid": True,
    }
