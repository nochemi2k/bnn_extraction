"""Cross-fit task-level error-tolerance cutoffs using saved group scores.

For every held-out fold, deterministic score cutoffs and random retained
fractions are selected using only the other four folds. The selected rule is
then evaluated on the untouched fold. No model is trained and no canonical
result file is modified.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results" / "cross_study" / "task_level_decision_value"
OUT = SOURCE / "crossfitted_coverage"
FOLDS = [f"fold{i}" for i in range(5)]
METHODS = ("uncertainty_mean", "uncertainty_rms", "tanimoto", "mahalanobis", "random")
ABSOLUTE_TOLERANCES = (0.5, 1.0, 1.5)
MULTIPLICATIVE_ERROR_TOLERANCES = (2.0,)
FRACTION_GRID = np.linspace(0.01, 1.0, 100)
N_RANDOM = 500
N_CALIBRATION_RANDOM = 200


def load_tasks() -> pd.DataFrame:
    tasks = pd.read_csv(SOURCE / "task_scores.csv")
    big = pd.read_csv(SOURCE / "bigsoldb_original_scale_task_scores.csv")
    columns = [
        "fold_id", "task_value", "multiplicative_error_median",
        "relative_factor_mae", "relative_factor_median", "factor_two_error_rate",
    ]
    big = big[columns].set_index(["fold_id", "task_value"])
    mask = tasks["dataset"] == "bigsoldb"
    for column in columns[2:]:
        tasks.loc[mask, column] = tasks.loc[mask].set_index(["fold_id", "task_value"]).index.map(big[column])
    if not np.isfinite(tasks[["task_rmse", "multiplicative_error_median"]].to_numpy(dtype=float)).all():
        raise ValueError("Missing task-level endpoint values")
    return tasks


def random_curves(group: pd.DataFrame, metric: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return random-replicate errors and coverages on the retained-fraction grid."""
    rng = np.random.default_rng(seed)
    values = group[metric].to_numpy(dtype=float)
    n_tasks = len(group)
    errors = np.empty((N_RANDOM, len(FRACTION_GRID)))
    coverages = np.empty_like(errors)
    for repeat in range(N_RANDOM):
        ordered = values[rng.permutation(n_tasks)]
        cumulative = np.cumsum(ordered)
        for j, fraction in enumerate(FRACTION_GRID):
            count = max(1, int(np.floor(fraction * n_tasks)))
            errors[repeat, j] = cumulative[count - 1] / count
            coverages[repeat, j] = count / n_tasks
    return errors, coverages


def deterministic_calibration(
    calibration: pd.DataFrame,
    method: str,
    metric: str,
    tolerance: float,
) -> float | None:
    """Select the largest safest-first rank fraction meeting calibration tolerance."""
    fold_errors = []
    for _, group in calibration.groupby("fold_id", sort=True):
        ordered = group.sort_values([method, "task_value"], kind="stable")
        values = ordered[metric].to_numpy(dtype=float)
        counts = np.maximum(1, np.floor(FRACTION_GRID * len(group)).astype(int))
        cumulative = np.cumsum(values)
        fold_errors.append(cumulative[counts - 1] / counts)
    mean_error = np.asarray(fold_errors).mean(axis=0)
    eligible = np.flatnonzero(mean_error <= tolerance)
    return None if len(eligible) == 0 else float(FRACTION_GRID[eligible[-1]])


def random_calibration(
    calibration_errors: list[np.ndarray],
    tolerance: float,
) -> float | None:
    mean_error = np.mean([array[:N_CALIBRATION_RANDOM].mean(axis=0) for array in calibration_errors], axis=0)
    eligible = np.flatnonzero(mean_error <= tolerance)
    return None if len(eligible) == 0 else float(FRACTION_GRID[eligible[-1]])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks()
    rows = []
    endpoints = [
        ("absolute_rmse", "task_rmse", ABSOLUTE_TOLERANCES),
        ("multiplicative_error_median", "multiplicative_error_median", MULTIPLICATIVE_ERROR_TOLERANCES),
    ]
    for dataset, dataset_frame in tasks.groupby("dataset", sort=True):
        for endpoint, metric, tolerances in endpoints:
            random_by_fold = {}
            for fold, group in dataset_frame.groupby("fold_id", sort=True):
                random_by_fold[fold] = random_curves(group, metric, 20261122 + int(fold[-1]))
            for test_fold in FOLDS:
                calibration = dataset_frame[dataset_frame["fold_id"] != test_fold]
                test = dataset_frame[dataset_frame["fold_id"] == test_fold]
                for tolerance in tolerances:
                    for method in METHODS:
                        if method == "random":
                            cutoff = random_calibration(
                                [random_by_fold[fold][0] for fold in FOLDS if fold != test_fold], tolerance
                            )
                            if cutoff is None:
                                coverage = 0.0
                                achieved = coverage_sd = achieved_sd = np.nan
                                accepted = 0.0
                            else:
                                grid_index = int(np.flatnonzero(np.isclose(FRACTION_GRID, cutoff))[0])
                                errors, coverages = random_by_fold[test_fold]
                                achieved_values = errors[:, grid_index]
                                coverage_values = coverages[:, grid_index]
                                achieved = float(achieved_values.mean())
                                coverage = float(coverage_values.mean())
                                achieved_sd = float(achieved_values.std(ddof=1))
                                coverage_sd = float(coverage_values.std(ddof=1))
                                accepted = coverage * len(test)
                        else:
                            cutoff = deterministic_calibration(calibration, method, metric, tolerance)
                            if cutoff is None:
                                retained = test.iloc[0:0]
                            else:
                                count = max(1, int(np.floor(cutoff * len(test))))
                                retained = test.sort_values([method, "task_value"], kind="stable").iloc[:count]
                            accepted = float(len(retained))
                            coverage = accepted / len(test)
                            achieved = float(retained[metric].mean()) if len(retained) else np.nan
                            coverage_sd = achieved_sd = np.nan
                        rows.append({
                            "dataset": dataset,
                            "endpoint": endpoint,
                            "metric": metric,
                            "tolerance": tolerance,
                            "test_fold": test_fold,
                            "method": method,
                            "cutoff": cutoff,
                            "n_tasks_total": len(test),
                            "n_tasks_retained": accepted,
                            "coverage": coverage,
                            "achieved_error": achieved,
                            "coverage_random_sd": coverage_sd,
                            "achieved_error_random_sd": achieved_sd,
                            "meets_tolerance": bool(np.isfinite(achieved) and achieved <= tolerance),
                        })
    fold_results = pd.DataFrame(rows)
    fold_results.to_csv(OUT / "fold_results.csv", index=False)
    summary_rows = []
    for keys, group in fold_results.groupby(["dataset", "endpoint", "tolerance", "method"], sort=True):
        row = dict(zip(["dataset", "endpoint", "tolerance", "method"], keys))
        for column in ("coverage", "achieved_error"):
            values = group[column].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            row[column] = float(finite.mean()) if len(finite) else np.nan
            row[f"{column}_fold_sd"] = float(finite.std(ddof=1)) if len(finite) > 1 else np.nan
            row[f"{column}_n_valid_folds"] = int(len(finite))
        row["fraction_folds_meeting_tolerance"] = float(group["meets_tolerance"].mean())
        row["n_folds_with_retention"] = int((group["n_tasks_retained"] > 0).sum())
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    spec = {
        "status": "complete",
        "source": "saved group scores from five outer folds; no retraining",
        "calibration": "leave-one-outer-fold-out; no test-fold outcomes enter cutoff selection",
        "deterministic_rule": "highest safest-first rank fraction on a 0.01-grid whose fold-equal calibration error meets tolerance",
        "random_rule": "highest fraction on a 0.01-grid whose mean error over four calibration folds and 200 permutations meets tolerance",
        "test_random_replicates": N_RANDOM,
        "endpoints": {
            "absolute_rmse": "mean of per-task RMSE; tolerances 0.5, 1.0, 1.5 log-target units",
            "multiplicative_error_median": "mean of per-task median symmetric error factors 10^abs(y_pred-y_true); tolerance 2.0",
        },
        "deprecated_endpoints": "asymmetric relative_factor_median is no longer evaluated in the cross-fitted analysis",
        "reported_test_quantities": "coverage, realized error, fold variation, and fraction of folds meeting calibration tolerance",
        "canonical_results_modified": False,
    }
    (OUT / "protocol.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    selected = summary[
        ((summary["endpoint"] == "absolute_rmse") &
         (((summary["dataset"] == "stability_constants") & (summary["tolerance"] == 1.5)) |
          ((summary["dataset"] != "stability_constants") & (summary["tolerance"] == 0.5)))) |
        (summary["endpoint"] == "multiplicative_error_median")
    ]
    print(selected.to_string(index=False))


if __name__ == "__main__":
    main()
