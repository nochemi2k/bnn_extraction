"""Shared, prediction-only definitions for the applicability analyses."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FOLDS = [f"fold{i}" for i in range(5)]
Z90 = NormalDist().inv_cdf(0.95)
DATASETS = {
    "stability_constants": {
        "group": "metal_species_pair", "entity": "ligand_smiles",
        "target": "selectivity_logK", "index": "table_idx",
        "support": "n_training_ligands_for_pair", "cohort": "ds2.csv",
    },
    "liu_extraction": {
        "group": "metal_pair", "entity": "ligand_id",
        "target": "y_true", "index": "cohort_index",
        "support": "metal_pair_training_ligands", "cohort": "pairs.csv.gz",
    },
    "bigsoldb_v2_2": {
        "group": "solvent_smiles", "entity": "solute_smiles",
        "target": "y_true", "index": "cohort_index",
        "support": "training_solute_support", "cohort": "cohort.csv",
    },
}


def read_json_gz(path: Path) -> dict:
    return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))


def load_cohort(dataset: str, root: Path = ROOT) -> pd.DataFrame:
    folder = root / "data" / dataset / "processed"
    return pd.read_csv(folder / DATASETS[dataset]["cohort"], low_memory=False)


def load_splits(dataset: str, root: Path = ROOT) -> dict:
    path = (root / "data" / "stability_constants" / "splits" / "ds2_project_folds.json"
            if dataset == "stability_constants"
            else root / "data" / dataset / "metadata" / "splits.json")
    return json.loads(path.read_text(encoding="utf-8"))


def load_predictions(dataset: str, outer: int, applicability: bool = False,
                     root: Path = ROOT) -> pd.DataFrame:
    folder = root / "predictions" / dataset
    if applicability:
        folder = folder / "applicability"
    return pd.read_csv(folder / f"fold{outer}.csv.gz", low_memory=False)


def load_test_with_scores(dataset: str, outer: int, root: Path = ROOT) -> pd.DataFrame:
    frame = load_predictions(dataset, outer, root=root)
    spec = DATASETS[dataset]
    if dataset == "stability_constants":
        extra = load_predictions(dataset, outer, applicability=True, root=root)
        columns = ["record_id", "tanimoto_nn_distance", "mahalanobis_feature_centroid",
                   "n_training_ligands_for_pair"]
        frame = frame.merge(extra[columns].rename(columns={"record_id": "pair_id"}),
                            on="pair_id", how="left", validate="one_to_one")
    required = ["tanimoto_nn_distance", "mahalanobis_feature_centroid", spec["support"]]
    if frame[required].isna().any().any():
        raise ValueError(f"{dataset} fold{outer}: missing applicability scores")
    return frame


def group_table(frame: pd.DataFrame, group_col: str, minimum: int = 3) -> pd.DataFrame:
    rows = []
    for group, sub in frame.groupby(group_col, sort=True):
        if len(sub) < minimum:
            continue
        error = sub["y_pred"].to_numpy(float) - sub["y_true"].to_numpy(float)
        sigma = sub["sigma_total"].to_numpy(float)
        multiplicative = np.power(10.0, np.abs(error))
        rows.append({
            "task_value": str(group), "n_rows": len(sub),
            "task_rmse": float(np.sqrt(np.mean(error ** 2))),
            "uncertainty_mean": float(np.mean(sigma)),
            "uncertainty_rms": float(np.sqrt(np.mean(sigma ** 2))),
            "multiplicative_error_median": float(np.median(multiplicative)),
            "factor_two_compliant": bool(np.median(multiplicative) <= 2.0),
        })
    return pd.DataFrame(rows)


def coverage_metrics(frame: pd.DataFrame) -> dict[str, float]:
    y = frame["y_true"].to_numpy(float)
    pred = frame["y_pred"].to_numpy(float)
    sigma = frame["sigma_total"].to_numpy(float)
    if not (np.isfinite(y).all() and np.isfinite(pred).all()
            and np.isfinite(sigma).all() and (sigma > 0).all()):
        raise ValueError("Non-finite prediction or uncertainty")
    levels = np.arange(0.1, 1.0, 0.1)
    observed = []
    for level in levels:
        z = NormalDist().inv_cdf(0.5 + 0.5 * level)
        observed.append(float(np.mean(np.abs(y - pred) <= z * sigma)))
    return {
        "row_rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "row_mae": float(np.mean(np.abs(y - pred))),
        "picp90": observed[-1], "signed_coverage_error_90": observed[-1] - 0.9,
        "ace_nine_level": float(np.mean(np.abs(np.asarray(observed) - levels))),
        "mean_width90": float(np.mean(2 * Z90 * sigma)),
    }


def retained_count(n: int, retention: float) -> int:
    return n if retention == 1.0 else max(1, int(math.floor(retention * n)))


def retention_values(tasks: pd.DataFrame, score: str, coverage: float, seed: int,
                     random_repeats: int = 500) -> dict[str, float]:
    n = len(tasks)
    keep = retained_count(n, coverage)
    ordered = tasks.sort_values([score, "task_value"], ascending=[True, True], kind="stable")
    retained = ordered.iloc[:keep]
    rng = np.random.default_rng(seed)
    random_rmse, random_compliance = [], []
    for _ in range(random_repeats):
        sample = tasks.iloc[rng.choice(n, size=keep, replace=False)]
        random_rmse.append(float(sample["task_rmse"].mean()))
        random_compliance.append(float(100 * sample["factor_two_compliant"].mean()))
    return {
        "n_groups": n, "n_retained": keep,
        "uncertainty_rmse": float(retained["task_rmse"].mean()),
        "random_rmse": float(np.mean(random_rmse)),
        "uncertainty_factor_two_pct": float(100 * retained["factor_two_compliant"].mean()),
        "random_factor_two_pct": float(np.mean(random_compliance)),
    }


def assert_frame_close(observed: pd.DataFrame, expected: pd.DataFrame, keys: list[str],
                       atol: float = 1e-10) -> float:
    """Compare keyed tables and return the maximum absolute numerical difference."""
    if list(observed.columns) != list(expected.columns):
        raise ValueError(f"Column mismatch: {list(observed.columns)} != {list(expected.columns)}")
    merged = observed.merge(expected, on=keys, how="outer", suffixes=("_observed", "_expected"),
                            indicator=True, validate="one_to_one")
    if not (merged["_merge"] == "both").all():
        raise ValueError(f"Row mismatch on keys {keys}")
    maximum = 0.0
    for column in observed.columns:
        if column in keys:
            continue
        left, right = merged[f"{column}_observed"], merged[f"{column}_expected"]
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            a, b = left.to_numpy(float), right.to_numpy(float)
            finite = np.isfinite(a) & np.isfinite(b)
            if finite.any():
                maximum = max(maximum, float(np.max(np.abs(a[finite] - b[finite]))))
            if not np.array_equal(np.isnan(a), np.isnan(b)):
                raise ValueError(f"NaN mismatch in {column}")
            if finite.any() and not np.allclose(a[finite], b[finite], rtol=0, atol=atol):
                raise ValueError(f"Numerical mismatch in {column}: tolerance {atol}")
        else:
            left_text = left.replace("", np.nan).fillna("<NA>").astype(str).reset_index(drop=True)
            right_text = right.replace("", np.nan).fillna("<NA>").astype(str).reset_index(drop=True)
            if not left_text.equals(right_text):
                raise ValueError(f"Value mismatch in {column}")
    return maximum


def bootstrap_row(dataset: str, contrast: str, observed: float, differences: np.ndarray) -> dict:
    return {
        "dataset": dataset, "contrast": contrast, "retention": 0.5,
        "observed_difference": observed,
        "bootstrap_ci_low": float(np.percentile(differences, 2.5)),
        "bootstrap_ci_high": float(np.percentile(differences, 97.5)),
        "bootstrap_two_sided_p": float(min(1.0, 2.0 * min(
            (np.count_nonzero(differences <= 0) + 1) / (len(differences) + 1),
            (np.count_nonzero(differences >= 0) + 1) / (len(differences) + 1)))),
        "n_folds": 5, "bootstrap_replicates": int(len(differences)),
    }
