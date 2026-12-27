"""Dependence-aware group retention contrasts from saved held-out predictions.

Whole ligands (stability constants and Liu extraction) or solutes (BigSolDB)
are resampled within each outer fold. Group scores, eligibility, rankings, and
50% retained sets are recomputed in every replicate. No model is retrained.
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
METHODS = ("uncertainty_mean", "uncertainty_rms", "tanimoto", "mahalanobis", "random")
COMPARATORS = ("random", "tanimoto", "mahalanobis")
METRICS = ("task_equal_rmse", "factor_two_compliance_pct")
N_BOOTSTRAP = 2000
SEED = 20261123


def load_frames() -> dict[str, pd.DataFrame]:
    stability_constants_dir = (
        ROOT / "predictions" / "stability_constants" / "applicability"
    )
    stability_constants = []
    for fold in FOLDS:
        frame = pd.read_csv(stability_constants_dir / f"{fold}.csv.gz")
        frame["fold_id"] = fold
        stability_constants.append(frame)
    stability_constants = pd.concat(stability_constants, ignore_index=True).rename(
        columns={"metal_species_pair": "task_value", "ligand_smiles": "entity"}
    )
    stability_constants["dataset"] = "stability_constants"

    external = {}
    for dataset, entity in (("liu_extraction", "ligand_id"), ("bigsoldb", "solute_smiles")):
        frames = []
        for fold in FOLDS:
            public = {"liu_extraction": "liu_extraction", "bigsoldb": "bigsoldb_v2_2"}[dataset]
            frame = pd.read_csv(ROOT / "predictions" / public / f"{fold}.csv.gz")
            frame["fold_id"] = fold
            frames.append(frame)
        frame = pd.concat(frames, ignore_index=True).rename(
            columns={"metal_pair" if dataset == "liu_extraction" else "solvent_smiles": "task_value",
                     entity: "entity"}
        )
        frame["dataset"] = dataset
        external[dataset] = frame
    return {"stability_constants": stability_constants, **external}


def eligible_rows(frame: pd.DataFrame, tasks: pd.DataFrame) -> pd.DataFrame:
    eligible = tasks[["fold_id", "task_value"]].drop_duplicates()
    merged = frame.merge(eligible, on=["fold_id", "task_value"], how="inner", validate="many_to_one")
    if len(merged) == 0:
        raise ValueError("No eligible rows")
    return merged


def weighted_group_statistics(
    group_index: np.ndarray,
    row_weights: np.ndarray,
    squared_error: np.ndarray,
    sigma: np.ndarray,
    tanimoto: np.ndarray,
    mahalanobis: np.ndarray,
    multiplicative_error: np.ndarray,
    n_groups: int,
) -> dict[str, np.ndarray]:
    def total(values: np.ndarray) -> np.ndarray:
        return np.bincount(group_index, weights=row_weights * values, minlength=n_groups)

    n = total(np.ones(len(group_index)))
    valid = n >= 3
    inverse = np.zeros(n_groups, dtype=float)
    inverse[valid] = 1.0 / n[valid]
    rmse = np.sqrt(total(squared_error) * inverse)
    low_count = total((multiplicative_error <= 2.0).astype(float))
    compliant = (2.0 * low_count > n) & (n > 0)

    # For an even-sized sample with equal numbers below and above two, the
    # median is the average of the two central values and must be checked exactly.
    ties = np.flatnonzero(valid & (n % 2 == 0) & np.isclose(2.0 * low_count, n))
    for group in ties:
        selected = (group_index == group) & (row_weights > 0)
        expanded = np.repeat(
            multiplicative_error[selected], row_weights[selected].astype(int)
        )
        compliant[group] = float(np.median(expanded)) <= 2.0

    return {
        "valid": valid,
        "task_equal_rmse": rmse,
        "factor_two_compliant": compliant,
        "uncertainty_mean": total(sigma) * inverse,
        "uncertainty_rms": np.sqrt(total(sigma ** 2) * inverse),
        "tanimoto": total(tanimoto) * inverse,
        "mahalanobis": total(mahalanobis) * inverse,
    }


def retention_metrics(
    statistics: dict[str, np.ndarray],
    tie_rank: np.ndarray,
    rng: np.random.Generator | None = None,
) -> dict[str, dict[str, float]]:
    valid_index = np.flatnonzero(statistics["valid"])
    if len(valid_index) < 2:
        raise ValueError("Fewer than two eligible groups in bootstrap replicate")
    n_retain = max(1, int(math.floor(0.5 * len(valid_index))))
    output = {}
    for method in METHODS:
        if method == "random":
            if rng is None:
                raise ValueError("Random retention requires a generator")
            retained = valid_index[rng.permutation(len(valid_index))[:n_retain]]
        else:
            order = np.lexsort((tie_rank[valid_index], statistics[method][valid_index]))
            retained = valid_index[order[:n_retain]]
        output[method] = {
            "task_equal_rmse": float(statistics["task_equal_rmse"][retained].mean()),
            "factor_two_compliance_pct": float(
                100.0 * statistics["factor_two_compliant"][retained].mean()
            ),
        }
    return output


def observed_random_values() -> dict[tuple[str, str], float]:
    fixed = pd.read_csv(OUT / "fixed_coverage_fold_metrics.csv")
    fixed = fixed[(fixed["coverage"] == 0.5) & (fixed["method"] == "random")]
    rmse = fixed.groupby("dataset")["task_equal_rmse"].mean().to_dict()
    factor = pd.read_csv(OUT / "factor_two_group_enrichment_fold.csv")
    factor = factor[factor["method"] == "random"]
    compliance = factor.groupby("dataset")["factor_two_compliance_pct"].mean().to_dict()
    return {
        (dataset, "task_equal_rmse"): float(rmse[dataset])
        for dataset in rmse
    } | {
        (dataset, "factor_two_compliance_pct"): float(compliance[dataset])
        for dataset in compliance
    }


def main() -> None:
    tasks_all = pd.read_csv(OUT / "task_scores.csv")
    frames = load_frames()
    rng = np.random.default_rng(SEED)
    samples = {
        dataset: {
            method: {metric: np.zeros((N_BOOTSTRAP, len(FOLDS))) for metric in METRICS}
            for method in METHODS
        }
        for dataset in frames
    }
    observed = {
        dataset: {method: {metric: [] for metric in METRICS} for method in METHODS}
        for dataset in frames
    }
    checks = []

    for dataset, frame in frames.items():
        tasks = tasks_all[tasks_all["dataset"] == dataset]
        frame = eligible_rows(frame, tasks)
        for fold_position, fold in enumerate(FOLDS):
            fold_frame = frame[frame["fold_id"] == fold].reset_index(drop=True)
            fold_tasks = tasks[tasks["fold_id"] == fold].sort_values("task_value")
            task_values = fold_tasks["task_value"].astype(str).tolist()
            task_lookup = {value: index for index, value in enumerate(task_values)}
            group_index = fold_frame["task_value"].astype(str).map(task_lookup).to_numpy(dtype=int)
            entities = sorted(fold_frame["entity"].astype(str).unique())
            entity_lookup = {value: index for index, value in enumerate(entities)}
            entity_index = fold_frame["entity"].astype(str).map(entity_lookup).to_numpy(dtype=int)
            tie_rank = np.arange(len(task_values))
            error = fold_frame["y_pred"].to_numpy(float) - fold_frame["y_true"].to_numpy(float)
            arrays = (
                group_index,
                squared_error := error ** 2,
                sigma := fold_frame["sigma_total"].to_numpy(float),
                tanimoto := fold_frame["tanimoto_nn_distance"].to_numpy(float),
                mahalanobis := fold_frame["mahalanobis_feature_centroid"].to_numpy(float),
                multiplicative_error := np.power(10.0, np.abs(error)),
                len(task_values),
            )
            ones = np.ones(len(fold_frame), dtype=float)
            original_stats = weighted_group_statistics(group_index, ones, *arrays[1:])
            if not np.allclose(
                original_stats["task_equal_rmse"], fold_tasks["task_rmse"].to_numpy(float),
                rtol=0, atol=1e-10,
            ):
                raise ValueError(f"Original group RMSE mismatch: {dataset} {fold}")
            original = retention_metrics(original_stats, tie_rank, rng)
            for method in METHODS:
                if method == "random":
                    continue
                for metric in METRICS:
                    observed[dataset][method][metric].append(original[method][metric])
            checks.append({
                "dataset": dataset,
                "fold_id": fold,
                "n_rows": len(fold_frame),
                "n_entities": len(entities),
                "n_groups": len(task_values),
                "original_group_rmse": original["uncertainty_mean"]["task_equal_rmse"],
                "original_factor_two_compliance_pct": original["uncertainty_mean"]["factor_two_compliance_pct"],
            })

            for repeat in range(N_BOOTSTRAP):
                sampled_entities = rng.integers(0, len(entities), size=len(entities))
                entity_weights = np.bincount(sampled_entities, minlength=len(entities)).astype(float)
                row_weights = entity_weights[entity_index]
                statistics = weighted_group_statistics(group_index, row_weights, *arrays[1:])
                values = retention_metrics(statistics, tie_rank, rng)
                for method in METHODS:
                    for metric in METRICS:
                        samples[dataset][method][metric][repeat, fold_position] = values[method][metric]
        print(f"{dataset}: completed {N_BOOTSTRAP} molecular-entity bootstrap replicates", flush=True)

    random_observed = observed_random_values()
    contrast_rows = []
    summary_rows = []
    for dataset in frames:
        for method in METHODS:
            for metric in METRICS:
                if method == "random":
                    observed_value = random_observed[(dataset, metric)]
                else:
                    observed_value = float(np.mean(observed[dataset][method][metric]))
                boot_values = samples[dataset][method][metric].mean(axis=1)
                summary_rows.append({
                    "dataset": dataset,
                    "method": method,
                    "metric": metric,
                    "observed_value": observed_value,
                    "bootstrap_mean": float(boot_values.mean()),
                    "bootstrap_ci_low": float(np.percentile(boot_values, 2.5)),
                    "bootstrap_ci_high": float(np.percentile(boot_values, 97.5)),
                })
        for uncertainty_method in ("uncertainty_mean", "uncertainty_rms"):
            for comparator in COMPARATORS:
                for metric in METRICS:
                    uncertainty_observed = float(np.mean(observed[dataset][uncertainty_method][metric]))
                    comparator_observed = (
                        random_observed[(dataset, metric)] if comparator == "random"
                        else float(np.mean(observed[dataset][comparator][metric]))
                    )
                    boot_difference = (
                        samples[dataset][uncertainty_method][metric].mean(axis=1)
                        - samples[dataset][comparator][metric].mean(axis=1)
                    )
                    lower, upper = np.percentile(boot_difference, [2.5, 97.5])
                    p_value = min(1.0, 2.0 * min(
                        (np.count_nonzero(boot_difference <= 0) + 1) / (N_BOOTSTRAP + 1),
                        (np.count_nonzero(boot_difference >= 0) + 1) / (N_BOOTSTRAP + 1),
                    ))
                    contrast_rows.append({
                        "dataset": dataset,
                        "coverage": 0.5,
                        "uncertainty_method": uncertainty_method,
                        "comparator": comparator,
                        "metric": metric,
                        "uncertainty_value": uncertainty_observed,
                        "comparator_value": comparator_observed,
                        "difference_uncertainty_minus_comparator": uncertainty_observed - comparator_observed,
                        "bootstrap_difference_ci_low": float(lower),
                        "bootstrap_difference_ci_high": float(upper),
                        "bootstrap_two_sided_p": float(p_value),
                        "n_folds": len(FOLDS),
                        "bootstrap_repeats": N_BOOTSTRAP,
                        "cluster_unit": "solute" if dataset == "bigsoldb" else "ligand",
                    })

    pd.DataFrame(checks).to_csv(OUT / "molecular_entity_bootstrap_checks.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(OUT / "molecular_entity_bootstrap_summary.csv", index=False)
    contrasts = pd.DataFrame(contrast_rows)
    contrasts.to_csv(OUT / "molecular_entity_bootstrap_contrasts.csv", index=False)
    spec = {
        "status": "complete",
        "source": "saved held-out predictions only; no retraining or feature recomputation",
        "bootstrap_replicates": N_BOOTSTRAP,
        "seed": SEED,
        "cluster_unit": {"stability_constants": "ligand", "liu_extraction": "ligand", "bigsoldb": "solute"},
        "procedure": (
            "Resample molecular entities independently within each outer fold; carry all associated rows; "
            "recompute group eligibility (at least three resampled rows), group scores, rankings, and retained "
            "halves; retain complete groups; average equally over retained groups and then over five folds."
        ),
        "random_retention": "One independently redrawn random retained half per fold and bootstrap replicate; observed random values use the established 500-permutation summaries.",
        "metrics": list(METRICS),
        "interval": "Percentile 95% interval for fold-mean uncertainty-minus-comparator contrast",
    }
    (OUT / "molecular_entity_bootstrap_protocol.json").write_text(
        json.dumps(spec, indent=2), encoding="utf-8"
    )
    display = contrasts[contrasts["uncertainty_method"] == "uncertainty_mean"]
    print(display.to_string(index=False))


if __name__ == "__main__":
    main()
