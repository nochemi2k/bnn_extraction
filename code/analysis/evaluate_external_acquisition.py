"""Evaluate external candidate acquisition from all saved held-out predictions.

No model fitting is performed and no canonical result or manuscript file is modified.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import shapiro, spearmanr, ttest_rel, wilcoxon

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "cross_study" / "external_acquisition"
FOLDS = [f"fold{i}" for i in range(5)]
K_GRID = (1, 5, 10)
STRATEGIES = ("predicted_value", "lcb_1sigma", "lcb_2sigma", "lcb_3sigma", "standardized_margin", "random")
METRICS = ("event_precision", "any_hit", "regret")
RANDOM_REPEATS = 200
BOOTSTRAP_REPEATS = 5000


def read_fold_predictions(dataset: str, required: set[str]) -> pd.DataFrame:
    """Read the canonical fixed predictions shipped with the release."""
    frames = []
    folder = ROOT / "predictions" / ({"bigsoldb": "bigsoldb_v2_2", "liu_extraction": "liu_extraction"}[dataset])
    for fold in FOLDS:
        path = folder / f"{fold}.csv.gz"
        frame = pd.read_csv(path)
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    numeric = ["y_true", "y_pred", "sigma_total"]
    if not np.isfinite(out[numeric].to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite prediction values in {folder}")
    if (out["sigma_total"] <= 0).any():
        raise ValueError(f"Non-positive predictive sigma in {folder}")
    return out


def load_liu_extraction() -> pd.DataFrame:
    required = {
        "pair_id", "condition_id", "ligand_id", "metal_pair", "y_true", "y_pred", "sigma_total",
    }
    out = read_fold_predictions("liu_extraction", required)
    if out.duplicated(["fold_id", "pair_id"]).any():
        raise ValueError("Duplicate liu_extraction pair_id within fold")
    return out


def load_bigsoldb() -> pd.DataFrame:
    required = {
        "record_id", "solute_smiles", "solvent_smiles", "y_true", "y_pred", "sigma_total",
    }
    out = read_fold_predictions("bigsoldb", required)
    if out.duplicated(["fold_id", "record_id"]).any():
        raise ValueError("Duplicate BigSolDB record_id within fold")
    return out


def aggregate_candidates(
    frame: pd.DataFrame,
    task_col: str,
    candidate_col: str,
    count_col: str,
) -> pd.DataFrame:
    """Median observed target, mean prediction, and law-of-total-variance sigma."""
    keys = ["fold_id", task_col, candidate_col]
    grouped = frame.groupby(keys, sort=True, dropna=False)
    out = grouped.agg(
        y_true=("y_true", "median"),
        y_pred=("y_pred", "mean"),
        mean_predictive_variance=("sigma_total", lambda s: float(np.mean(np.asarray(s, dtype=float) ** 2))),
        n_conditions=(count_col, "size"),
    ).reset_index()
    between = grouped["y_pred"].var(ddof=0).fillna(0.0).rename("between_condition_variance").reset_index()
    out = out.merge(between, on=keys, how="left", validate="one_to_one")
    out["sigma_total"] = np.sqrt(out["mean_predictive_variance"] + out["between_condition_variance"])
    if out.duplicated(keys).any():
        raise AssertionError("Candidate aggregation did not produce unique task/candidate rows")
    values = out[["y_true", "y_pred", "sigma_total"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (out["sigma_total"] <= 0).any():
        raise ValueError("Invalid aggregated candidate predictions")
    return out


def acquisition_score(pool: pd.DataFrame, objective: str, threshold: float, strategy: str) -> np.ndarray:
    mu = pool["y_pred"].to_numpy(dtype=float)
    sigma = pool["sigma_total"].to_numpy(dtype=float)
    if objective == "high":
        if strategy == "predicted_value":
            return mu
        if strategy.startswith("lcb_"):
            n_sigma = float(strategy.removeprefix("lcb_").removesuffix("sigma"))
            return mu - n_sigma * sigma
        if strategy == "standardized_margin":
            return (mu - threshold) / sigma
    elif objective == "near_zero":
        if strategy == "predicted_value":
            return -np.abs(mu)
        if strategy.startswith("lcb_"):
            n_sigma = float(strategy.removeprefix("lcb_").removesuffix("sigma"))
            return -(np.abs(mu) + n_sigma * sigma)
        if strategy == "standardized_margin":
            return (threshold - np.abs(mu)) / sigma
    raise KeyError((objective, strategy))


def event_mask(values: np.ndarray, objective: str, threshold: float) -> np.ndarray:
    if objective == "high":
        return values > threshold
    return np.abs(values) < threshold


def selection_metrics(selected: pd.DataFrame, pool: pd.DataFrame, objective: str, threshold: float) -> dict:
    y_pool = pool["y_true"].to_numpy(dtype=float)
    y_selected = selected["y_true"].to_numpy(dtype=float)
    selected_events = event_mask(y_selected, objective, threshold)
    n_hits = int(selected_events.sum())
    if objective == "high":
        regret = float(np.max(y_pool) - np.max(y_selected))
    else:
        regret = float(np.min(np.abs(y_selected)) - np.min(np.abs(y_pool)))
    return {
        "n_hits": n_hits,
        "event_precision": float(n_hits / len(selected)),
        "any_hit": float(n_hits > 0),
        "regret": regret,
    }


def run_acquisition(
    candidates: pd.DataFrame,
    dataset: str,
    task_col: str,
    candidate_col: str,
    objective: str,
    threshold: float,
    orientations: tuple[str, ...],
) -> pd.DataFrame:
    rng = np.random.default_rng(20261121)
    rows = []
    for (fold, task_value), canonical in candidates.groupby(["fold_id", task_col], sort=True):
        for orientation in orientations:
            pool = canonical.copy()
            if orientation == "reversed":
                if objective != "high":
                    raise ValueError("Reversed orientation is only used for high-value acquisition")
                pool[["y_true", "y_pred"]] *= -1.0
            y = pool["y_true"].to_numpy(dtype=float)
            n_event = int(event_mask(y, objective, threshold).sum())
            if n_event <= 1:
                continue
            task_id = f"{fold}|{task_value}|{orientation}"
            base = {
                "dataset": dataset,
                "objective": objective,
                "threshold": threshold,
                "task_id": task_id,
                "fold_id": fold,
                "task_value": task_value,
                "orientation": orientation,
                "n_candidates": int(len(pool)),
                "n_event": n_event,
                "event_rate": float(n_event / len(pool)),
            }
            for strategy in STRATEGIES:
                if strategy == "random":
                    orders = [rng.permutation(len(pool)) for _ in range(RANDOM_REPEATS)]
                else:
                    scores = acquisition_score(pool, objective, threshold, strategy)
                    orders = [np.argsort(-scores, kind="stable")]
                for k in K_GRID:
                    if len(pool) < k:
                        continue
                    replicate_rows = [
                        selection_metrics(pool.iloc[order[:k]], pool, objective, threshold)
                        for order in orders
                    ]
                    metric = {
                        key: float(np.mean([row[key] for row in replicate_rows]))
                        for key in ("n_hits", *METRICS)
                    }
                    rows.append({**base, "candidate_unit": candidate_col, "strategy": strategy, "k": k, **metric})
    return pd.DataFrame(rows)


def fold_balanced_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["dataset", "objective", "threshold", "strategy", "k"]
    rows = []
    for keys, group in metrics.groupby(group_cols, sort=True):
        fold_means = group.groupby("fold_id").agg(
            n_tasks=("task_id", "nunique"),
            n_candidates=("n_candidates", "mean"),
            n_event=("n_event", "mean"),
            event_rate=("event_rate", "mean"),
            n_hits=("n_hits", "mean"),
            event_precision=("event_precision", "mean"),
            any_hit=("any_hit", "mean"),
            regret=("regret", "mean"),
        )
        row = dict(zip(group_cols, keys))
        row["n_folds"] = int(len(fold_means))
        row["n_tasks_total"] = int(group["task_id"].nunique())
        for metric in fold_means.columns:
            values = fold_means[metric].to_numpy(dtype=float)
            row[metric] = float(np.mean(values))
            row[f"{metric}_fold_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def paired_bootstrap(differences: pd.DataFrame) -> dict:
    """Stratified task bootstrap: resample tasks within fold, then average fold means."""
    rng = np.random.default_rng(20261121)
    fold_samples = []
    for _, group in differences.groupby("fold_id", sort=True):
        values = group["difference"].to_numpy(dtype=float)
        indices = rng.integers(0, len(values), size=(BOOTSTRAP_REPEATS, len(values)))
        fold_samples.append(values[indices].mean(axis=1))
    boot = np.mean(np.vstack(fold_samples), axis=0)
    fold_mean = differences.groupby("fold_id")["difference"].mean()
    values = differences["difference"].to_numpy(dtype=float)
    return {
        "difference_fold_balanced_mean": float(fold_mean.mean()),
        "difference_fold_sd": float(fold_mean.std(ddof=1)) if len(fold_mean) > 1 else math.nan,
        "ci95_low": float(np.percentile(boot, 2.5)),
        "ci95_high": float(np.percentile(boot, 97.5)),
        "bootstrap_probability_gt_zero": float(np.mean(boot > 0)),
        "win_fraction": float(np.mean(values > 0)),
        "tie_fraction": float(np.mean(values == 0)),
        "loss_fraction": float(np.mean(values < 0)),
        "n_tasks": int(len(values)),
        "n_folds": int(fold_mean.size),
    }


def paired_auto_test(wide: pd.DataFrame, alpha: float = 0.05) -> dict:
    """Select a paired t-test or Wilcoxon test from difference normality."""
    differences = wide["difference"].to_numpy(dtype=float)
    if len(differences) < 3 or not np.isfinite(differences).all():
        raise ValueError("Paired testing requires at least three finite differences")
    normal_stat, normal_p = shapiro(differences)
    if normal_p >= alpha:
        statistic, p_value = ttest_rel(wide["standardized_margin"], wide["predicted_value"])
        test = "Paired t-test"
        reason = "Paired differences are consistent with normality (Shapiro–Wilk p >= 0.05)"
    else:
        statistic, p_value = wilcoxon(wide["standardized_margin"], wide["predicted_value"])
        test = "Wilcoxon signed-rank test"
        reason = "Paired differences depart from normality (Shapiro–Wilk p < 0.05)"
    difference_sd = float(np.std(differences, ddof=1))
    effect = float(np.mean(differences) / difference_sd) if difference_sd > 0 else math.nan
    return {
        "test": test,
        "statistic": float(statistic),
        "p_value": float(p_value),
        "effect_size": {"cohens_dz": effect},
        "normality_check": {"shapiro_wilk": float(normal_stat), "p_value": float(normal_p)},
        "selection_reason": [reason],
        "alpha": alpha,
    }


def run_paired_comparisons(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    deterministic = metrics[metrics["strategy"].isin(["predicted_value", "standardized_margin"])]
    pair_dir = OUT / "paired_tasks"
    test_dir = OUT / "auto_tests"
    pair_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    test_rows = []
    group_cols = ["dataset", "objective", "threshold", "k"]
    for keys, group in deterministic.groupby(group_cols, sort=True):
        dataset, objective, threshold, k = keys
        identity = ["task_id", "fold_id"]
        for metric in METRICS:
            wide = group.pivot(index=identity, columns="strategy", values=metric).reset_index()
            if wide[["predicted_value", "standardized_margin"]].isna().any().any():
                raise ValueError(f"Incomplete paired tasks for {keys} {metric}")
            wide["difference"] = wide["standardized_margin"] - wide["predicted_value"]
            stem = f"{dataset}_{objective}_k{k}_{metric}"
            wide.to_csv(pair_dir / f"{stem}.csv", index=False)
            result = {
                "dataset": dataset,
                "objective": objective,
                "threshold": threshold,
                "k": k,
                "metric": metric,
                **paired_bootstrap(wide),
            }
            auto = paired_auto_test(wide)
            (test_dir / f"{stem}.json").write_text(json.dumps(auto, indent=2) + "\n", encoding="utf-8")
            test_rows.append({
                **result,
                "auto_test_status": "complete",
                "auto_test": auto["test"],
                "auto_statistic": auto["statistic"],
                "auto_p_value": auto["p_value"],
                "auto_effect_size": json.dumps(auto["effect_size"], sort_keys=True),
                "auto_selection_reason": " | ".join(auto["selection_reason"]),
            })
            summaries.append(result)
    return pd.DataFrame(summaries), pd.DataFrame(test_rows)


def task_level_domain(frame: pd.DataFrame, dataset: str, task_col: str) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(20261121)
    for (fold, task_value), group in frame.groupby(["fold_id", task_col], sort=True):
        if len(group) < 3:
            continue
        error = group["y_true"].to_numpy(dtype=float) - group["y_pred"].to_numpy(dtype=float)
        rows.append({
            "dataset": dataset,
            "fold_id": fold,
            "task_value": task_value,
            "n_rows": int(len(group)),
            "rmse": float(np.sqrt(np.mean(error ** 2))),
            "mean_sigma_total": float(group["sigma_total"].mean()),
        })
    tasks = pd.DataFrame(rows)
    tasks.to_csv(OUT / f"{dataset}_task_level_scores.csv", index=False)
    fold_rows = []
    for fold, group in tasks.groupby("fold_id", sort=True):
        n_tasks = len(group)
        n_retain = max(1, int(math.floor(0.5 * n_tasks)))
        ordered = group.sort_values(["mean_sigma_total", "task_value"], kind="stable")
        retained = ordered.iloc[:n_retain]
        if n_tasks >= 2 and group["mean_sigma_total"].nunique() > 1 and group["rmse"].nunique() > 1:
            rho, p_value = spearmanr(group["mean_sigma_total"], group["rmse"])
        else:
            rho, p_value = math.nan, math.nan
        random_rmse = []
        for _ in range(RANDOM_REPEATS):
            indices = rng.choice(n_tasks, size=n_retain, replace=False)
            random_rmse.append(float(group.iloc[indices]["rmse"].mean()))
        retained_rmse = float(retained["rmse"].mean())
        fold_rows.append({
            "dataset": dataset,
            "fold_id": fold,
            "n_tasks": n_tasks,
            "n_retained": n_retain,
            "spearman_task_sigma_vs_rmse": float(rho),
            "spearman_p_value": float(p_value),
            "low_uncertainty_task_equal_rmse": retained_rmse,
            "random_task_equal_rmse_mean": float(np.mean(random_rmse)),
            "random_task_equal_rmse_sd": float(np.std(random_rmse, ddof=1)),
            "retained_minus_random_rmse": retained_rmse - float(np.mean(random_rmse)),
            "random_rmse_min": float(np.min(random_rmse)),
            "random_rmse_max": float(np.max(random_rmse)),
        })
    return pd.DataFrame(fold_rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    liu_extraction = load_liu_extraction()
    bigsoldb = load_bigsoldb()

    ln_candidates = aggregate_candidates(liu_extraction, "metal_pair", "ligand_id", "pair_id")
    big_candidates = aggregate_candidates(bigsoldb, "solvent_smiles", "solute_smiles", "record_id")
    acquisition = pd.concat([
        run_acquisition(
            ln_candidates, "liu_extraction", "metal_pair", "ligand_id", "high", 1.0,
            ("canonical", "reversed"),
        ),
        run_acquisition(
            ln_candidates, "liu_extraction", "metal_pair", "ligand_id", "near_zero", 1.0,
            ("canonical",),
        ),
        *[
            run_acquisition(
                big_candidates, "bigsoldb", "solvent_smiles", "solute_smiles", "high", threshold,
                ("canonical",),
            )
            for threshold in (-2.0, -1.0)
        ],
    ], ignore_index=True)
    acquisition.to_csv(OUT / "acquisition_task_metrics.csv", index=False)
    fold_balanced_summary(acquisition).to_csv(OUT / "acquisition_summary.csv", index=False)
    paired, auto_tests = run_paired_comparisons(acquisition)
    paired.to_csv(OUT / "margin_vs_predicted_paired_bootstrap.csv", index=False)
    auto_tests.to_csv(OUT / "margin_vs_predicted_auto_tests.csv", index=False)

    stability_constants_path = ROOT / "predictions" / "stability_constants" / "applicability"
    stability_constants_frames = []
    for fold in FOLDS:
        frame = pd.read_csv(stability_constants_path / f"{fold}.csv.gz")
        stability_constants_frames.append(frame)
    stability_constants = pd.concat(stability_constants_frames, ignore_index=True)
    domain_folds = pd.concat([
        task_level_domain(stability_constants, "stability_constants", "metal_species_pair"),
        task_level_domain(liu_extraction, "liu_extraction", "metal_pair"),
        task_level_domain(bigsoldb, "bigsoldb", "solvent_smiles"),
    ], ignore_index=True)
    domain_folds.to_csv(OUT / "task_domain_fold_metrics.csv", index=False)
    domain_summary = domain_folds.groupby("dataset").agg(
        n_folds=("fold_id", "nunique"),
        n_tasks_mean=("n_tasks", "mean"),
        spearman_mean=("spearman_task_sigma_vs_rmse", "mean"),
        spearman_fold_sd=("spearman_task_sigma_vs_rmse", "std"),
        low_uncertainty_rmse=("low_uncertainty_task_equal_rmse", "mean"),
        low_uncertainty_rmse_fold_sd=("low_uncertainty_task_equal_rmse", "std"),
        random_rmse=("random_task_equal_rmse_mean", "mean"),
        random_rmse_fold_sd=("random_task_equal_rmse_mean", "std"),
        retained_minus_random_rmse=("retained_minus_random_rmse", "mean"),
    ).reset_index()
    domain_summary.to_csv(OUT / "task_domain_summary.csv", index=False)

    spec = {
        "status": "complete",
        "source": "saved held-out predictions only; no retraining",
        "canonical_results_modified": False,
        "manuscript_modified": False,
        "acquisition": {
            "candidate_aggregation": "median observed target, mean prediction, mean row variance plus between-condition prediction variance",
            "liu_extraction": {
                "candidate": "unique ligand within fold and metal pair",
                "high_threshold": "y_true > 1; canonical and reversed orientations",
                "near_zero_threshold": "abs(y_true) < 1; canonical orientation only",
            },
            "bigsoldb": {
                "candidate": "unique solute within fold and solvent; temperatures aggregated",
                "high_thresholds": "median logS > -2 (stability_constants) and > -1 (stricter sensitivity)",
            },
            "eligibility": "more than one observed event per task",
            "k_grid": list(K_GRID),
            "strategies": list(STRATEGIES),
            "random_repeats": RANDOM_REPEATS,
            "paired_contrast": "standardized_margin minus predicted_value on identical tasks",
            "bootstrap": f"{BOOTSTRAP_REPEATS} stratified task bootstrap replications; tasks resampled within fold and fold means averaged",
        },
        "task_domain": {
            "tasks": {"stability_constants": "metal_species_pair", "liu_extraction": "metal_pair", "bigsoldb": "solvent_smiles"},
            "minimum_rows_per_task": 3,
            "task_score": "RMSE and mean sigma_total over held-out rows",
            "retention": f"lowest-mean-uncertainty 50 percent of whole tasks; task-equal mean RMSE; {RANDOM_REPEATS} random retentions",
        },
        "counts": {
            "liu_extraction_rows": int(len(liu_extraction)),
            "bigsoldb_rows": int(len(bigsoldb)),
            "liu_extraction_candidates": int(len(ln_candidates)),
            "bigsoldb_candidates": int(len(big_candidates)),
            "acquisition_task_metrics": int(len(acquisition)),
        },
    }
    (OUT / "protocol.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(OUT), **spec["counts"]}, indent=2))


if __name__ == "__main__":
    main()
