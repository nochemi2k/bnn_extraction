"""Evaluate task-level domain value with matched coverage and error-tolerance protocols.

Uses all saved held-out predictions. Liu extraction distance scores are recomputed with the
validated protocol; no model is trained and no earlier result file is modified.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "cross_study" / "task_level_decision_value"
FOLDS = [f"fold{i}" for i in range(5)]
COVERAGES = (0.25, 0.5, 0.75, 1.0)
ABSOLUTE_TOLERANCES = (0.5, 1.0, 1.5)
RELATIVE_FACTOR_TOLERANCES = (0.5, 1.0)
RANDOM_REPEATS = 500
BOOTSTRAP_REPEATS = 2000
METHODS = ("uncertainty_mean", "uncertainty_rms", "tanimoto", "mahalanobis", "random")


def read_external(dataset: str, required: set[str]) -> pd.DataFrame:
    """Read canonical enriched predictions from the external-validation release."""
    frames = []
    folder = ROOT / "predictions" / ({"bigsoldb": "bigsoldb_v2_2", "liu_extraction": "liu_extraction"}[dataset])
    for fold in FOLDS:
        path = folder / f"{fold}.csv.gz"
        frame = pd.read_csv(path)
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path}: missing {sorted(missing)}")
        if frame["fold_id"].astype(str).unique().tolist() != [fold]:
            raise ValueError(f"{path}: fold identifier mismatch")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def load_primary() -> pd.DataFrame:
    folder = ROOT / "predictions" / "stability_constants" / "applicability"
    frames = [pd.read_csv(folder / f"{fold}.csv.gz") for fold in FOLDS]
    return pd.concat(frames, ignore_index=True)


def load_bigsoldb() -> pd.DataFrame:
    return read_external(
        "bigsoldb",
        {
            "record_id", "solvent_smiles", "y_true", "y_pred", "sigma_total",
            "tanimoto_nn_distance", "mahalanobis_feature_centroid",
        },
    )


def load_liu_extraction() -> pd.DataFrame:
    return read_external(
        "liu_extraction",
        {
            "pair_id", "metal_pair", "y_true", "y_pred", "sigma_total",
            "tanimoto_nn_distance", "mahalanobis_feature_centroid",
        },
    )


def make_task_table(frame: pd.DataFrame, dataset: str, task_col: str, separation: bool) -> pd.DataFrame:
    required = {
        "fold_id", task_col, "y_true", "y_pred", "sigma_total",
        "tanimoto_nn_distance", "mahalanobis_feature_centroid",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{dataset}: missing columns {sorted(missing)}")
    rows = []
    for (fold, task_value), group in frame.groupby(["fold_id", task_col], sort=True):
        if len(group) < 3:
            continue
        y = group["y_true"].to_numpy(dtype=float)
        pred = group["y_pred"].to_numpy(dtype=float)
        error = y - pred
        absolute_error = np.abs(error)
        multiplicative_error_factor = np.power(10.0, absolute_error)
        row = {
            "dataset": dataset,
            "fold_id": fold,
            "task_value": task_value,
            "n_rows": int(len(group)),
            "task_rmse": float(np.sqrt(np.mean(error ** 2))),
            "absolute_severe_error_rate": float(np.mean(absolute_error > 1.0)),
            "uncertainty_mean": float(group["sigma_total"].mean()),
            "uncertainty_rms": float(np.sqrt(np.mean(group["sigma_total"].to_numpy(dtype=float) ** 2))),
            "task_bias": float(np.mean(pred - y)),
            "absolute_bias": abs(float(np.mean(error))),
            "centered_rmse": float(np.sqrt(np.mean((error - error.mean()) ** 2))),
            "uncertainty_within_sd": float(group["sigma_total"].std(ddof=0)),
            "tanimoto": float(group["tanimoto_nn_distance"].mean()),
            "mahalanobis": float(group["mahalanobis_feature_centroid"].mean()),
            "multiplicative_error_median": float(np.median(multiplicative_error_factor)),
        }
        if separation:
            # Legacy asymmetric ratio errors are retained only for backward-compatible outputs.
            relative_factor_error = np.abs(np.power(10.0, pred - y) - 1.0)
            row["relative_factor_mae"] = float(np.mean(relative_factor_error))
            row["relative_factor_median"] = float(np.median(relative_factor_error))
            row["factor_two_error_rate"] = float(np.mean(absolute_error > math.log10(2.0)))
        else:
            row["relative_factor_mae"] = math.nan
            row["relative_factor_median"] = math.nan
            row["factor_two_error_rate"] = math.nan
        rows.append(row)
    tasks = pd.DataFrame(rows)
    numeric = [
        "task_rmse", "absolute_severe_error_rate", "uncertainty_mean", "uncertainty_rms",
        "task_bias", "absolute_bias", "centered_rmse", "uncertainty_within_sd",
        "tanimoto", "mahalanobis", "multiplicative_error_median",
    ]
    if separation:
        numeric += ["relative_factor_mae", "relative_factor_median", "factor_two_error_rate"]
    if not np.isfinite(tasks[numeric].to_numpy(dtype=float)).all():
        raise ValueError(f"{dataset}: non-finite task-level metrics or domain scores")
    return tasks


def subset_metrics(subset: pd.DataFrame, separation: bool) -> dict:
    n = subset["n_rows"].to_numpy(dtype=float)
    result = {
        "n_tasks_retained": int(len(subset)),
        "n_rows_retained": int(n.sum()),
        "task_equal_rmse": float(subset["task_rmse"].mean()),
        "task_equal_absolute_severe_rate": float(subset["absolute_severe_error_rate"].mean()),
        "row_pooled_absolute_severe_rate": float(np.average(subset["absolute_severe_error_rate"], weights=n)),
        "task_equal_multiplicative_error_median": float(subset["multiplicative_error_median"].mean()),
    }
    if separation:
        result.update({
            "task_equal_relative_factor_mae": float(subset["relative_factor_mae"].mean()),
            "task_equal_relative_factor_median": float(subset["relative_factor_median"].mean()),
            "task_equal_factor_two_error_rate": float(subset["factor_two_error_rate"].mean()),
            "row_pooled_factor_two_error_rate": float(np.average(subset["factor_two_error_rate"], weights=n)),
        })
    return result


def ordered_tasks(group: pd.DataFrame, method: str) -> pd.DataFrame:
    return group.sort_values([method, "task_value"], ascending=[True, True], kind="stable")


def fixed_coverage(tasks: pd.DataFrame, dataset: str, separation: bool) -> pd.DataFrame:
    rng = np.random.default_rng(20261121)
    rows = []
    for fold, group in tasks.groupby("fold_id", sort=True):
        n_tasks = len(group)
        for coverage in COVERAGES:
            n_retain = n_tasks if coverage == 1.0 else max(1, int(math.floor(coverage * n_tasks)))
            for method in METHODS:
                if method == "random":
                    replicates = []
                    for _ in range(RANDOM_REPEATS):
                        indices = rng.choice(n_tasks, size=n_retain, replace=False)
                        replicates.append(subset_metrics(group.iloc[indices], separation))
                    metric_names = replicates[0].keys()
                    metrics = {
                        key: float(np.mean([rep[key] for rep in replicates]))
                        for key in metric_names
                    }
                    random_sds = {
                        f"{key}_random_sd": float(np.std([rep[key] for rep in replicates], ddof=1))
                        for key in metric_names
                    }
                else:
                    retained = ordered_tasks(group, method).iloc[:n_retain]
                    metrics = subset_metrics(retained, separation)
                    random_sds = {f"{key}_random_sd": math.nan for key in metrics}
                rows.append({
                    "dataset": dataset,
                    "fold_id": fold,
                    "coverage": coverage,
                    "method": method,
                    "n_tasks_total": n_tasks,
                    **metrics,
                    **random_sds,
                })
    return pd.DataFrame(rows)


def largest_prefix_coverage(values: np.ndarray, tolerance: float) -> tuple[int, float]:
    """Largest confidence-ordered prefix whose task-equal accepted error meets tolerance."""
    cumulative = np.cumsum(values, dtype=float) / np.arange(1, len(values) + 1)
    eligible = np.flatnonzero(cumulative <= tolerance)
    if len(eligible) == 0:
        return 0, 0.0
    count = int(eligible[-1] + 1)
    return count, count / len(values)


def tolerance_coverage(tasks: pd.DataFrame, dataset: str, separation: bool) -> pd.DataFrame:
    rng = np.random.default_rng(20261121)
    rows = []
    endpoints = [("absolute_rmse", "task_rmse", value) for value in ABSOLUTE_TOLERANCES]
    endpoints += [("multiplicative_error_median", "multiplicative_error_median", 2.0)]
    if separation:
        endpoints += [
            ("relative_factor_median", "relative_factor_median", value)
            for value in RELATIVE_FACTOR_TOLERANCES
        ]
    for fold, group in tasks.groupby("fold_id", sort=True):
        n_tasks = len(group)
        for endpoint, column, tolerance in endpoints:
            for method in METHODS:
                if method == "random":
                    replicate_counts = []
                    for _ in range(RANDOM_REPEATS):
                        order = rng.permutation(n_tasks)
                        count, _ = largest_prefix_coverage(group.iloc[order][column].to_numpy(dtype=float), tolerance)
                        replicate_counts.append(count)
                    count = float(np.mean(replicate_counts))
                    coverage = count / n_tasks
                    coverage_sd = float(np.std(np.asarray(replicate_counts) / n_tasks, ddof=1))
                else:
                    ordered = ordered_tasks(group, method)
                    integer_count, coverage = largest_prefix_coverage(ordered[column].to_numpy(dtype=float), tolerance)
                    count = integer_count
                    coverage_sd = math.nan
                rows.append({
                    "dataset": dataset,
                    "fold_id": fold,
                    "endpoint": endpoint,
                    "tolerance": tolerance,
                    "method": method,
                    "n_tasks_total": n_tasks,
                    "n_tasks_retained": count,
                    "coverage": coverage,
                    "coverage_random_sd": coverage_sd,
                })
    return pd.DataFrame(rows)


def summarize_fixed(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    value_cols = [
        "n_tasks_retained", "n_rows_retained", "task_equal_rmse",
        "task_equal_absolute_severe_rate", "row_pooled_absolute_severe_rate",
        "task_equal_multiplicative_error_median",
        "task_equal_relative_factor_mae", "task_equal_relative_factor_median",
        "task_equal_factor_two_error_rate", "row_pooled_factor_two_error_rate",
    ]
    rows = []
    for keys, group in fold_metrics.groupby(["dataset", "coverage", "method"], sort=True):
        row = dict(zip(["dataset", "coverage", "method"], keys))
        row["n_folds"] = int(group["fold_id"].nunique())
        row["n_tasks_total_mean"] = float(group["n_tasks_total"].mean())
        for column in value_cols:
            if column not in group or group[column].isna().all():
                continue
            values = group[column].to_numpy(dtype=float)
            row[column] = float(np.mean(values))
            row[f"{column}_fold_sd"] = float(np.std(values, ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_tolerance(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["dataset", "endpoint", "tolerance", "method"]
    for key, group in fold_metrics.groupby(keys, sort=True):
        rows.append({
            **dict(zip(keys, key)),
            "n_folds": int(group["fold_id"].nunique()),
            "n_tasks_total_mean": float(group["n_tasks_total"].mean()),
            "n_tasks_retained": float(group["n_tasks_retained"].mean()),
            "n_tasks_retained_fold_sd": float(group["n_tasks_retained"].std(ddof=1)),
            "coverage": float(group["coverage"].mean()),
            "coverage_fold_sd": float(group["coverage"].std(ddof=1)),
        })
    return pd.DataFrame(rows)


def task_diagnostics(tasks: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify bias and heterogeneity contributions without interpreting uncertainty components."""
    rows = []
    groupings = [("fold", ["dataset", "fold_id"]), ("pooled_fold_tasks", ["dataset"])]
    targets = ("task_rmse", "absolute_bias", "centered_rmse")
    for level, keys in groupings:
        for key, group in tasks.groupby(keys, sort=True):
            row = dict(zip(keys, key))
            row["level"] = level
            row["n_tasks"] = int(len(group))
            for target in targets:
                row[f"rms_uncertainty_{target}_spearman"] = group["uncertainty_rms"].corr(
                    group[target], method="spearman"
                )
                row[f"rms_uncertainty_{target}_pearson"] = group["uncertainty_rms"].corr(
                    group[target], method="pearson"
                )
            row["mean_bias_squared_over_rmse_squared"] = float(np.mean(
                group["task_bias"].to_numpy(dtype=float) ** 2
                / group["task_rmse"].to_numpy(dtype=float) ** 2
            ))
            row["mean_within_uncertainty_sd_over_rms"] = float(np.mean(
                group["uncertainty_within_sd"] / group["uncertainty_rms"]
            ))
            rows.append(row)
    detail = pd.DataFrame(rows)
    fold = detail[detail["level"] == "fold"]
    summary_rows = []
    for dataset, group in fold.groupby("dataset", sort=True):
        row = {"dataset": dataset, "n_folds": int(len(group))}
        for column in detail.columns:
            if column in {"dataset", "fold_id", "level", "n_tasks"}:
                continue
            row[column] = float(group[column].mean())
            row[f"{column}_fold_sd"] = float(group[column].std(ddof=1))
        summary_rows.append(row)
    return detail, pd.DataFrame(summary_rows)


def bootstrap_fixed_contrasts(tasks: pd.DataFrame, separation: bool) -> pd.DataFrame:
    """Fold-stratified cluster bootstrap for paired whole-task retention contrasts."""
    dataset = str(tasks["dataset"].iloc[0])
    rng = np.random.default_rng(20261122)
    folds = sorted(tasks["fold_id"].unique())
    metric_names = ["task_equal_rmse", "task_equal_absolute_severe_rate"]
    if separation:
        metric_names.append("task_equal_factor_two_error_rate")
    arrays = {method: {metric: [] for metric in metric_names} for method in METHODS}
    for fold in folds:
        group = tasks[tasks["fold_id"] == fold]
        n_retain = max(1, int(math.floor(0.5 * len(group))))
        for method in METHODS:
            for metric in metric_names:
                values = []
                for repeat in range(RANDOM_REPEATS if method == "random" else 1):
                    if method == "random":
                        retained = group.iloc[rng.choice(len(group), size=n_retain, replace=False)]
                    else:
                        retained = ordered_tasks(group, method).iloc[:n_retain]
                    values.append(subset_metrics(retained, separation)[metric])
                arrays[method][metric].append(np.asarray(values, dtype=float))
    for method in METHODS:
        for metric in metric_names:
            arrays[method][metric] = np.stack(arrays[method][metric], axis=0)
    fold_indices = rng.integers(0, len(folds), size=(BOOTSTRAP_REPEATS, len(folds)))
    random_indices = rng.integers(0, RANDOM_REPEATS, size=(BOOTSTRAP_REPEATS, len(folds)))
    rows = []
    for uncertainty_method in ("uncertainty_mean", "uncertainty_rms"):
        for comparator in ("random", "tanimoto", "mahalanobis"):
            for metric in metric_names:
                uncertainty_array = arrays[uncertainty_method][metric]
                comparator_array = arrays[comparator][metric]
                observed_u = float(uncertainty_array[:, 0].mean())
                observed_c = float(comparator_array.mean(axis=1).mean())
                boot_u = uncertainty_array[fold_indices, np.zeros_like(fold_indices)].mean(axis=1)
                indices = random_indices if comparator == "random" else np.zeros_like(random_indices)
                boot_c = comparator_array[fold_indices, indices].mean(axis=1)
                differences = boot_u - boot_c
                lower, upper = np.percentile(differences, [2.5, 97.5])
                p_value = min(1.0, 2.0 * min(
                    (np.count_nonzero(differences <= 0) + 1) / (BOOTSTRAP_REPEATS + 1),
                    (np.count_nonzero(differences >= 0) + 1) / (BOOTSTRAP_REPEATS + 1),
                ))
                rows.append({
                    "dataset": dataset,
                    "coverage": 0.5,
                    "uncertainty_method": uncertainty_method,
                    "comparator": comparator,
                    "metric": metric,
                    "uncertainty_value": float(observed_u),
                    "comparator_value": float(observed_c),
                    "difference_uncertainty_minus_comparator": float(observed_u - observed_c),
                    "bootstrap_difference_ci_low": float(lower),
                    "bootstrap_difference_ci_high": float(upper),
                    "bootstrap_two_sided_p": float(p_value),
                    "n_folds": len(folds),
                    "bootstrap_repeats": BOOTSTRAP_REPEATS,
                })
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stability_constants = make_task_table(load_primary(), "stability_constants", "metal_species_pair", True)
    liu_extraction = make_task_table(load_liu_extraction(), "liu_extraction", "metal_pair", True)
    bigsoldb = make_task_table(load_bigsoldb(), "bigsoldb", "solvent_smiles", False)
    dataset_frames = {"stability_constants": stability_constants, "liu_extraction": liu_extraction, "bigsoldb": bigsoldb}
    tasks = pd.concat(dataset_frames.values(), ignore_index=True)
    tasks.to_csv(OUT / "task_scores.csv", index=False)

    fixed = pd.concat([
        fixed_coverage(frame, dataset, dataset != "bigsoldb")
        for dataset, frame in dataset_frames.items()
    ], ignore_index=True)
    fixed.to_csv(OUT / "fixed_coverage_fold_metrics.csv", index=False)
    summarize_fixed(fixed).to_csv(OUT / "fixed_coverage_summary.csv", index=False)

    tolerance = pd.concat([
        tolerance_coverage(frame, dataset, dataset != "bigsoldb")
        for dataset, frame in dataset_frames.items()
    ], ignore_index=True)
    tolerance.to_csv(OUT / "tolerance_coverage_fold_metrics.csv", index=False)
    summarize_tolerance(tolerance).to_csv(OUT / "tolerance_coverage_summary.csv", index=False)

    diagnostic_detail, diagnostic_summary = task_diagnostics(tasks)
    diagnostic_detail.to_csv(OUT / "task_diagnostics_by_fold.csv", index=False)
    diagnostic_summary.to_csv(OUT / "task_diagnostics_summary.csv", index=False)
    bootstrap = pd.concat([
        bootstrap_fixed_contrasts(frame, dataset != "bigsoldb")
        for dataset, frame in dataset_frames.items()
    ], ignore_index=True)
    bootstrap.to_csv(OUT / "fixed_50pct_bootstrap_contrasts.csv", index=False)

    spec = {
        "status": "complete",
        "source": "all saved held-out predictions from five folds; no retraining",
        "canonical_results_modified": False,
        "manuscript_modified": False,
        "task_definition": {"stability_constants": "metal_species_pair", "liu_extraction": "metal_pair", "bigsoldb": "solvent_smiles"},
        "minimum_rows_per_task": 3,
        "methods": {
            "uncertainty_mean": "ascending arithmetic task mean of sigma_total",
            "uncertainty_rms": "ascending task root-mean-square sigma_total",
            "tanimoto": "ascending task-mean nearest-training-ligand ECFP distance",
            "mahalanobis": "ascending task-mean training-centroid feature distance",
            "random": f"{RANDOM_REPEATS} random whole-task retentions per fold",
        },
        "fixed_coverage": {
            "coverages": list(COVERAGES),
            "absolute_error": "task-equal RMSE in log target units",
            "absolute_severe_error": "absolute log-target error > 1; task-equal and row-pooled rates",
            "multiplicative_error": "median(10^abs(y_pred-y_true)) per task; symmetric original-scale error factor",
            "legacy_separation_relative_error": "abs(10^(y_pred-y_true)-1); deprecated asymmetric ratio-error output retained for backward compatibility",
            "separation_factor_two_error": "absolute log10 factor error > log10(2), equivalent to predicted/true factor outside [0.5, 2]",
            "bootstrap": f"{BOOTSTRAP_REPEATS} fold-stratified cluster-bootstrap replications at 50% coverage; percentile 95% intervals for uncertainty minus comparator",
        },
        "diagnostics": "fold and pooled correlations of RMS uncertainty with RMSE, absolute bias and centered RMSE; bias-squared/RMSE-squared and within-task uncertainty heterogeneity",
        "coverage_at_tolerance": {
            "rule": "largest confidence-ordered prefix whose task-equal accepted error meets tolerance; zero if first prefix fails",
            "absolute_rmse_tolerances": list(ABSOLUTE_TOLERANCES),
            "multiplicative_error_median_tolerance": 2.0,
            "multiplicative_metric_choice": "symmetric fold error; median within each task and equal weighting across tasks",
            "legacy_relative_factor_median_tolerances_separation_only": list(RELATIVE_FACTOR_TOLERANCES),
        },
        "counts": {dataset: int(len(frame)) for dataset, frame in dataset_frames.items()},
    }
    (OUT / "protocol.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(OUT), **spec["counts"]}, indent=2))


if __name__ == "__main__":
    main()
