"""Dependence-aware bootstrap checks for the fixed retention analyses.

Whole prediction groups are resampled for group-wise retention. Ligands are
resampled for the stability_constants and Liu ligand-disjoint row-retention analyses. All
selected sets and model predictions remain fixed; no training is performed.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "cross_study" / "dependence_aware_bootstrap"
FOLDS = [f"fold{i}" for i in range(5)]
N_BOOT = 2000
N_RANDOM = 20
MIN_PAIR_ROWS = 3
STABILITY_CONSTANTS_DIR = ROOT / "predictions" / "stability_constants" / "applicability"
LIU_PRED = ROOT / "predictions" / "liu_extraction"
STABILITY_CONSTANTS_SCORES = {
    "uncertainty": "sigma_total",
    "euclidean": "euclidean_feature_median",
    "mahalanobis": "mahalanobis_feature_centroid",
    "fingerprint_median": "tanimoto_median_distance",
    "fingerprint_nn": "tanimoto_nn_distance",
}
CONTRASTS = (
    ("uncertainty", "euclidean"),
    ("uncertainty", "mahalanobis"),
    ("uncertainty", "random"),
    ("euclidean", "random"),
    ("mahalanobis", "random"),
    ("fingerprint_median", "random"),
    ("fingerprint_nn", "random"),
)


def half(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.iloc[:max(1, int(math.floor(0.5 * len(frame))))].copy()


def deterministic_order(frame: pd.DataFrame, score: str, identifier: str) -> pd.DataFrame:
    return frame.sort_values([score, identifier], ascending=[True, True], kind="stable")


def stability_constants_selections() -> dict[str, dict[str, list[pd.DataFrame]]]:
    rng = np.random.default_rng(0)
    selections = {}
    for fold in FOLDS:
        frame = pd.read_csv(STABILITY_CONSTANTS_DIR / f"{fold}.csv.gz")
        current = {name: [half(deterministic_order(frame, score, "record_id"))]
                   for name, score in STABILITY_CONSTANTS_SCORES.items()}
        current["random"] = [half(frame.iloc[rng.permutation(len(frame))]) for _ in range(N_RANDOM)]
        selections[fold] = current
    return selections


def liu_selections() -> dict[str, dict[str, list[pd.DataFrame]]]:
    strategies = {"uncertainty": "sigma_total", "tanimoto": "tanimoto_nn_distance",
                  "mahalanobis": "mahalanobis_feature_centroid"}
    selections = {}
    for fold_number, fold in enumerate(FOLDS):
        frame = pd.read_csv(LIU_PRED / f"{fold}.csv.gz")
        current = {name: [half(deterministic_order(frame, score, "pair_id"))]
                   for name, score in strategies.items()}
        rng = np.random.default_rng(20261117 + fold_number)
        current["random"] = [half(frame.iloc[rng.permutation(len(frame))]) for _ in range(N_RANDOM)]
        selections[fold] = current
    return selections


def pair_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    pair_column = "metal_pair" if "metal_pair" in frame.columns else "metal_species_pair"
    work = frame[[pair_column, "y_true", "y_pred"]].copy()
    work["sse"] = np.square(work["y_true"].to_numpy(dtype=float) - work["y_pred"].to_numpy(dtype=float))
    pair = work.groupby(pair_column, sort=True).agg(sse=("sse", "sum"), n=("sse", "size"))
    pair = pair[pair["n"] >= MIN_PAIR_ROWS].copy()
    pair["rmse"] = np.sqrt(pair["sse"] / pair["n"])
    return pair


def common_pairs(fold: dict[str, list[pd.DataFrame]]) -> list[str]:
    # Match the canonical analysis: eligibility is intersected across the
    # deterministic criteria only, not across random retained subsets.
    eligible = [
        set(pair_metrics(selected).index)
        for strategy, replicates in fold.items()
        if strategy != "random"
        for selected in replicates
    ]
    return sorted(set.intersection(*eligible))


def ligand_pair_arrays(selected: pd.DataFrame, ligands: list[str], pairs: list[str],
                       pair_column: str, ligand_column: str) -> tuple[np.ndarray, np.ndarray]:
    work = selected[[ligand_column, pair_column, "y_true", "y_pred"]].copy()
    work["sse"] = np.square(work["y_true"].to_numpy(dtype=float) - work["y_pred"].to_numpy(dtype=float))
    grouped = work.groupby([ligand_column, pair_column]).agg(sse=("sse", "sum"), n=("sse", "size"))
    li = pd.Index(ligands).get_indexer(grouped.index.get_level_values(0))
    pi = pd.Index(pairs).get_indexer(grouped.index.get_level_values(1))
    valid = (li >= 0) & (pi >= 0)
    sse = np.zeros((len(ligands), len(pairs)), dtype=float)
    n = np.zeros_like(sse)
    sse[li[valid], pi[valid]] = grouped["sse"].to_numpy(dtype=float)[valid]
    n[li[valid], pi[valid]] = grouped["n"].to_numpy(dtype=float)[valid]
    return sse, n


def weighted_mop(sse: np.ndarray, n: np.ndarray, weights: np.ndarray) -> float:
    weighted_sse = np.tensordot(weights, sse, axes=(0, 0))
    weighted_n = np.tensordot(weights, n, axes=(0, 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        rmse = np.sqrt(weighted_sse / weighted_n)
    # Eligibility belongs to the observed selected population. Bootstrap
    # weights reweight its errors; they do not redefine a pair as ineligible.
    valid = np.isfinite(rmse) & (n.sum(axis=0) >= MIN_PAIR_ROWS) & (weighted_n > 0)
    if rmse.ndim == 1:
        return float(rmse[valid].mean()) if np.any(valid) else np.nan
    values = []
    for j in range(rmse.shape[1]):
        use = valid[:, j]
        values.append(float(rmse[use, j].mean()) if np.any(use) else np.nan)
    return float(np.mean(values)) if np.isfinite(values).any() else np.nan


def point_and_wins(u: tuple[np.ndarray, np.ndarray], c: tuple[np.ndarray, np.ndarray]) -> tuple[float, float, int]:
    weights = np.ones(u[0].shape[0], dtype=float)
    point = weighted_mop(*u, weights) - weighted_mop(*c, weights)
    sse_u, n_u = np.tensordot(weights, u[0], axes=(0, 0)), np.tensordot(weights, u[1], axes=(0, 0))
    sse_c, n_c = np.tensordot(weights, c[0], axes=(0, 0)), np.tensordot(weights, c[1], axes=(0, 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        rmse_u, rmse_c = np.sqrt(sse_u / n_u), np.sqrt(sse_c / n_c)
    if rmse_c.ndim == 2:
        rmse_c = np.nanmean(rmse_c, axis=1)
        n_c = n_c.mean(axis=1)
    valid = (np.isfinite(rmse_u) & np.isfinite(rmse_c) &
             (n_u >= MIN_PAIR_ROWS) & (n_c >= MIN_PAIR_ROWS))
    wins = float(np.mean(rmse_u[valid] < rmse_c[valid])) if np.any(valid) else np.nan
    return float(point), wins, int(valid.sum())


def row_bootstrap(selections: dict[str, dict[str, list[pd.DataFrame]]], dataset: str,
                  contrasts: tuple[tuple[str, str], ...], population: str,
                  pair_column: str, ligand_column: str) -> pd.DataFrame:
    rows = []
    for first, second in contrasts:
        fold_data = []
        for fold in FOLDS:
            current = selections[fold]
            u_frame = current[first][0]
            c_frames = current[second]
            if population == "matched":
                pairs = common_pairs(current)
            else:
                pairs = sorted(set(pair_metrics(u_frame).index).union(
                    *(set(pair_metrics(frame).index) for frame in c_frames)
                ))
            ligands = sorted(set(u_frame[ligand_column]).union(*(set(frame[ligand_column]) for frame in c_frames)))
            u = ligand_pair_arrays(u_frame, ligands, pairs, pair_column, ligand_column)
            if second == "random":
                c_arrays = [ligand_pair_arrays(frame, ligands, pairs, pair_column, ligand_column) for frame in c_frames]
                c = (np.stack([a[0] for a in c_arrays], axis=2), np.stack([a[1] for a in c_arrays], axis=2))
            else:
                c = ligand_pair_arrays(c_frames[0], ligands, pairs, pair_column, ligand_column)
            fold_data.append((ligands, pairs, u, c))
        observed_parts = [point_and_wins(u, c) for _, _, u, c in fold_data]
        point = float(np.mean([part[0] for part in observed_parts]))
        wins = float(np.sum([part[1] * part[2] for part in observed_parts]) /
                     np.sum([part[2] for part in observed_parts]))
        paired_units = int(np.sum([part[2] for part in observed_parts]))
        rng = np.random.default_rng(20261122 + 1000 * len(rows) + (0 if population == "free" else 100))
        boot = np.empty(N_BOOT, dtype=float)
        rejected = 0
        for b in range(N_BOOT):
            differences = []
            for ligands, _, u, c in fold_data:
                weights = np.bincount(rng.integers(0, len(ligands), len(ligands)), minlength=len(ligands)).astype(float)
                u_value, c_value = weighted_mop(*u, weights), weighted_mop(*c, weights)
                if np.isfinite(u_value) and np.isfinite(c_value):
                    differences.append(u_value - c_value)
            if len(differences) == len(FOLDS):
                boot[b] = float(np.mean(differences))
            else:
                boot[b] = np.nan
                rejected += 1
        finite = boot[np.isfinite(boot)]
        if len(finite) < 0.95 * N_BOOT:
            raise RuntimeError(f"Too many empty bootstrap samples for {dataset} {first}-{second}")
        low, high = np.percentile(finite, [2.5, 97.5])
        rows.append({
            "dataset": dataset, "population": population, "first": first, "comparator": second,
            "difference_first_minus_comparator": point, "ci95_low": float(low), "ci95_high": float(high),
            "pair_win_fraction": wins, "n_paired_fold_pair_units": paired_units,
            "cluster": ligand_column, "n_bootstrap_requested": N_BOOT,
            "n_bootstrap_valid": int(len(finite)), "n_bootstrap_rejected": rejected,
        })
    return pd.DataFrame(rows)


def validate_primary(result: pd.DataFrame, selections: dict) -> None:
    matched = result[(result["population"] == "matched") & (result["first"] == "uncertainty")]
    expected = {"euclidean": -0.1247129977444928, "mahalanobis": -0.3267477796507834,
                "random": -0.525}
    for row in matched.itertuples(index=False):
        # The historical random summary differs slightly in aggregation; the
        # deterministic matched-population contrasts remain tightly checked.
        tolerance = 0.005 if row.comparator == "random" else 1e-10
        if not math.isclose(row.difference_first_minus_comparator, expected[row.comparator], abs_tol=tolerance):
            raise ValueError(f"Primary matched-population replication failed for {row.comparator}: {row.difference_first_minus_comparator}")
    counts = [len(common_pairs(selections[fold])) for fold in FOLDS]
    if not math.isclose(float(np.mean(counts)), 296.4, abs_tol=1e-12):
        raise ValueError(f"Primary common-pair replication failed: {counts}")


def validate_liu(result: pd.DataFrame) -> None:
    expected = {"random": -0.1966233193941016, "tanimoto": -0.1740294159973069,
                "mahalanobis": -0.12404014742018918}
    for row in result.itertuples(index=False):
        if not math.isclose(row.difference_first_minus_comparator, expected[row.comparator], abs_tol=1e-10):
            raise ValueError(f"Liu contrast replication failed for {row.comparator}")


def stability_constants_matched_summary(selections: dict) -> pd.DataFrame:
    """Summarize each criterion on the common deterministic-pair population."""
    rows = []
    for method in (*STABILITY_CONSTANTS_SCORES, "random"):
        fold_values = []
        for fold in FOLDS:
            current = selections[fold]
            pairs = common_pairs(current)
            frames = current[method]
            ligands = sorted(set().union(*(set(frame["ligand_smiles"]) for frame in frames)))
            arrays = [ligand_pair_arrays(frame, ligands, pairs, "metal_species_pair", "ligand_smiles")
                      for frame in frames]
            if len(arrays) == 1:
                sse, n = arrays[0]
            else:
                sse = np.stack([array[0] for array in arrays], axis=2)
                n = np.stack([array[1] for array in arrays], axis=2)
            fold_values.append(weighted_mop(sse, n, np.ones(len(ligands))))
        rows.append({
            "dataset": "stability_constants", "population": "matched", "criterion": method,
            "rmse": float(np.mean(fold_values)), "rmse_fold_sd": float(np.std(fold_values, ddof=1)),
            "n_common_pairs_mean": float(np.mean([len(common_pairs(selections[fold])) for fold in FOLDS])),
        })
    return pd.DataFrame(rows)


def group_bootstrap() -> pd.DataFrame:
    source = ROOT / "results" / "cross_study" / "task_level_decision_value"
    tasks = pd.read_csv(source / "task_scores.csv")
    canonical = pd.read_csv(source / "fixed_coverage_summary.csv")
    rows = []
    methods = ("uncertainty_mean", "tanimoto", "mahalanobis", "random")
    for dataset, frame in tasks.groupby("dataset", sort=True):
        fold_groups = [group.sort_values("task_value", kind="stable").reset_index(drop=True)
                       for _, group in frame.groupby("fold_id", sort=True)]
        for comparator in ("random", "tanimoto", "mahalanobis"):
            rng = np.random.default_rng(20261123 + len(rows))
            boot = np.empty(N_BOOT, dtype=float)
            for b in range(N_BOOT):
                differences = []
                for group in fold_groups:
                    n_groups = len(group)
                    indices = rng.integers(0, n_groups, n_groups)
                    sample = group.iloc[indices]
                    n_retain = max(1, int(math.floor(0.5 * n_groups)))
                    retained_u = sample.sort_values("uncertainty_mean", kind="stable").iloc[:n_retain]
                    u_value = float(retained_u["task_rmse"].mean())
                    if comparator == "random":
                        retained_c = sample.iloc[rng.choice(n_groups, n_retain, replace=False)]
                    else:
                        retained_c = sample.sort_values(comparator, kind="stable").iloc[:n_retain]
                    differences.append(u_value - float(retained_c["task_rmse"].mean()))
                boot[b] = float(np.mean(differences))
            point_rows = canonical[(canonical["dataset"] == dataset) & (canonical["coverage"] == 0.5) &
                                   (canonical["method"].isin(["uncertainty_mean", comparator]))]
            values = point_rows.set_index("method")["task_equal_rmse"]
            point = float(values["uncertainty_mean"] - values[comparator])
            low, high = np.percentile(boot, [2.5, 97.5])
            rows.append({
                "dataset": dataset, "population": "whole_group_retention", "first": "uncertainty_mean",
                "comparator": comparator, "difference_first_minus_comparator": point,
                "ci95_low": float(low), "ci95_high": float(high), "cluster": "prediction_group_within_fold",
                "n_bootstrap_requested": N_BOOT, "n_bootstrap_valid": N_BOOT, "n_bootstrap_rejected": 0,
            })
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stability_constants = stability_constants_selections()
    stability_constants_matched = row_bootstrap(stability_constants, "stability_constants", CONTRASTS, "matched", "metal_species_pair", "ligand_smiles")
    stability_constants_free = row_bootstrap(stability_constants, "stability_constants", (("uncertainty", "random"),), "free",
                                 "metal_species_pair", "ligand_smiles")
    stability_constants_result = pd.concat([stability_constants_matched, stability_constants_free], ignore_index=True)
    validate_primary(stability_constants_result, stability_constants)
    stability_constants_result.to_csv(OUT / "stability_constants_ligand_bootstrap.csv", index=False)
    stability_constants_matched_summary(stability_constants).to_csv(OUT / "stability_constants_matched_population_summary.csv", index=False)

    liu = liu_selections()
    liu_result = row_bootstrap(liu, "liu_extraction", (("uncertainty", "random"), ("uncertainty", "tanimoto"),
                                                    ("uncertainty", "mahalanobis")),
                               "free", "metal_pair", "ligand_id")
    validate_liu(liu_result)
    liu_result.to_csv(OUT / "liu_extraction_ligand_bootstrap.csv", index=False)

    group_result = group_bootstrap()
    group_result.to_csv(OUT / "group_cluster_bootstrap.csv", index=False)
    protocol = {
        "status": "complete", "bootstrap_replicates": N_BOOT,
        "stability_constants": "ligand clusters within outer folds; fixed selected sets; free and matched populations at 50% retention",
        "liu_extraction": "ligand clusters within outer folds; fixed selected sets; own eligible-pair populations at 50% retention",
        "group_wise": "prediction groups resampled with replacement within folds; rankings and retained halves recomputed; random half redrawn",
        "interval": "percentile 95% interval; negative first-minus-comparator differences favor the first method",
        "model_training_performed": False, "canonical_results_modified": False,
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("Primary matched-population intervals:")
    print(stability_constants_matched[["first", "comparator", "difference_first_minus_comparator", "ci95_low", "ci95_high"]].to_string(index=False))
    print("\nLiu ligand-cluster intervals:")
    print(liu_result[["comparator", "difference_first_minus_comparator", "ci95_low", "ci95_high"]].to_string(index=False))
    print("\nGroup-cluster intervals:")
    print(group_result[["dataset", "comparator", "difference_first_minus_comparator", "ci95_low", "ci95_high"]].to_string(index=False))


if __name__ == "__main__":
    main()
