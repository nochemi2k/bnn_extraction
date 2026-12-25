"""Recompute and verify reported scientific metrics from fixed held-out predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "external_validation"))
from uq_remake.metrics.fold_metrics import evaluate_one_fold
from evaluate import evaluate_all
from verify import compare_file


def verify_prediction_checksums() -> dict:
    """Verify every distributed prediction against its immutable SHA-256 record."""
    root = ROOT / "predictions"
    entries = []
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if line.strip():
            expected, relative = line.split(maxsplit=1)
            entries.append((expected, relative.strip()))
    if not entries:
        raise ValueError("Prediction checksum inventory is empty")
    listed = {relative for _, relative in entries}
    if len(listed) != len(entries):
        raise ValueError("Duplicate path in prediction checksum inventory")
    observed = {str(path.relative_to(root)).replace("\\", "/")
                for path in root.rglob("*.csv.gz")}
    if observed != listed:
        raise ValueError(f"Prediction inventory mismatch: missing={sorted(listed - observed)}, "
                         f"unlisted={sorted(observed - listed)}")
    for expected, relative in entries:
        digest = hashlib.sha256()
        with (root / relative).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Prediction checksum mismatch: {relative}")
    return {"prediction_checksums_verified": len(entries), "algorithm": "SHA-256"}


def evaluate_stability() -> dict:
    prediction_root = ROOT / "predictions" / "stability_constants"
    reference = pd.read_csv(ROOT / "results" / "stability_constants" / "cv_metrics" / "fold_metrics.csv")
    checked = 0
    maximum = 0.0
    for fold_number in range(5):
        fold = f"fold{fold_number}"
        frame = pd.read_csv(prediction_root / f"{fold}.csv.gz")
        if "fold_id" not in frame:
            frame["fold_id"] = fold
        if "model_id" not in frame:
            frame["model_id"] = "DS2_RDKIT_MLPENS5_HETERO"
        frame["evaluation_partition"] = "heldout_fold"
        rows = evaluate_one_fold(frame, "DS2", "DS2_RDKIT_MLPENS5_HETERO")["fold_metrics"]
        for row in rows:
            match = reference[
                (reference["dataset"] == row["dataset"])
                & (reference["model_id"] == row["model_id"])
                & (reference["fold_id"] == row["fold_id"])
                & (reference["scope"] == row["scope"])
                & (reference["metric_name"] == row["metric_name"])
            ]
            if len(match) != 1:
                raise ValueError(f"Reference metric not uniquely identified: {row}")
            observed = float(row["value"])
            expected = float(match.iloc[0]["value"])
            if np.isfinite(observed) and np.isfinite(expected):
                maximum = max(maximum, abs(observed - expected))
                if not np.isclose(observed, expected, rtol=0, atol=1e-8):
                    raise ValueError(f"Metric mismatch: {row}: {observed} != {expected}")
            checked += 1
    return {"dataset": "stability_constants", "metrics_checked": checked, "max_absolute_difference": maximum}


def evaluate_external(dataset: str) -> dict:
    internal = {"bigsoldb_v2_2": "bigsoldb", "liu_extraction": "lanthanide"}[dataset]
    with tempfile.TemporaryDirectory(prefix=".metric_check_", dir=ROOT) as temporary:
        candidate = Path(temporary) / internal
        evaluate_all(Path(temporary), internal)
        reference = ROOT / "results" / dataset
        candidate_files = sorted(path.relative_to(candidate) for path in candidate.rglob("*") if path.is_file())
        reference_files = sorted(path.relative_to(reference) for path in reference.rglob("*") if path.is_file())
        if candidate_files != reference_files:
            raise ValueError(f"{dataset}: regenerated and canonical file inventories differ")
        for relative in reference_files:
            compare_file(candidate / relative, reference / relative)
    return {
        "dataset": dataset,
        "reference_files_matched": len(reference_files),
        "absolute_tolerance": 1e-12,
        "bootstrap_replicates": 2000,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["stability_constants", "bigsoldb_v2_2", "liu_extraction", "all"], default="all")
    parser.add_argument("--from-predictions", action="store_true", help="explicitly select fixed-prediction evaluation")
    parser.add_argument("--verify-prediction-checksums", action="store_true",
                        help="verify all 20 distributed prediction files before metric evaluation")
    args = parser.parse_args()
    reports = []
    if args.verify_prediction_checksums:
        reports.append(verify_prediction_checksums())
    if args.dataset in ("stability_constants", "all"):
        reports.append(evaluate_stability())
    if args.dataset in ("bigsoldb_v2_2", "liu_extraction"):
        reports.append(evaluate_external(args.dataset))
    elif args.dataset == "all":
        reports.extend(evaluate_external(dataset) for dataset in ("bigsoldb_v2_2", "liu_extraction"))
    print(json.dumps({"status": "passed", "results": reports}, indent=2))


if __name__ == "__main__":
    main()
