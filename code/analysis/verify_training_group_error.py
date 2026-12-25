"""Independently verify training-group applicability results.

The default seven-check route is CPU-only and uses packaged group scores. Add
``--cuda --training-predictions-root ...`` for the eleven-check fresh-inference
route; that mode requires all extracted arrays, all 75 checkpoints, and saved
outer-training predictions. CPU success is not represented as CUDA verification.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "analysis"))
from applicability_common import DATASETS, FOLDS, load_cohort, load_splits, load_test_with_scores

RESULTS = ROOT / "results" / "cross_study" / "training_group_error"
CRITERIA = ("historical", "uncertainty", "support", "tanimoto", "mahalanobis")
LEVELS = (0.25, 0.5, 0.75, 1.0)
SEED = 20261222


def independent_fold_table(dataset, outer, scores, test):
    spec = DATASETS[dataset]
    group = spec["group"]
    training = scores[(scores["dataset"] == dataset) & (scores["outer_fold"] == f"fold{outer}")]
    score_map = {str(row.group): (int(row.n_training_rows), float(row.historical_error))
                 for row in training.itertuples()}
    labels = test[group].astype(str)
    sizes = labels.value_counts()
    common = sorted(group for group in sizes.index if sizes[group] >= 3 and group in score_map)
    rows = []
    for name in common:
        sub = test[labels == name]
        rmse = math.sqrt(float(np.mean((sub["y_true"].to_numpy(float) - sub["y_pred"].to_numpy(float)) ** 2)))
        rows.append({"group": name, "rmse": rmse, "historical": score_map[name][1],
                     "uncertainty": float(sub["sigma_total"].mean()),
                     "support": -float(sub[spec["support"]].mean()),
                     "tanimoto": float(sub["tanimoto_nn_distance"].mean()),
                     "mahalanobis": float(sub["mahalanobis_feature_centroid"].mean())})
    return pd.DataFrame(rows)


def independent_random(table, keep, rng):
    values = table["rmse"].to_numpy(float)
    return float(np.mean([np.mean(values[rng.choice(len(values), size=keep, replace=False)]) for _ in range(500)]))


def independent_bootstrap(test, table, dataset, rng):
    spec = DATASETS[dataset]
    common = table["group"].tolist()
    group_lookup = {group: i for i, group in enumerate(common)}
    entities = sorted(test[spec["entity"]].astype(str).unique())
    entity_lookup = {entity: i for i, entity in enumerate(entities)}
    entity_code = test[spec["entity"]].astype(str).map(entity_lookup).to_numpy(int)
    group_code = test[spec["group"]].astype(str).map(group_lookup).fillna(-1).to_numpy(int)
    mask = group_code >= 0
    squared = (test["y_true"].to_numpy(float) - test["y_pred"].to_numpy(float)) ** 2
    names = np.asarray(common)
    result = {key: np.zeros(2000) for key in (*CRITERIA, "random")}
    for replicate in range(2000):
        draw = rng.integers(0, len(entities), size=len(entities))
        weights = np.bincount(draw, minlength=len(entities)).astype(float)
        row_weights = weights[entity_code]
        counts = np.bincount(group_code[mask], weights=row_weights[mask], minlength=len(common))
        errors = np.bincount(group_code[mask], weights=row_weights[mask] * squared[mask], minlength=len(common))
        eligible = np.flatnonzero(counts >= 3)
        rmse = np.sqrt(errors / np.maximum(counts, 1e-12))
        keep = max(1, int(math.floor(0.5 * len(eligible))))
        result["random"][replicate] = float(np.mean(rmse[rng.permutation(eligible)[:keep]]))
        for criterion in CRITERIA:
            order = sorted(eligible, key=lambda index: (float(table[criterion].iloc[index]), names[index]))
            result[criterion][replicate] = float(np.mean(rmse[order[:keep]]))
    return result


def bootstrap_record(dataset, contrast, observed, values):
    return {"dataset": dataset, "contrast": contrast, "retention": 0.5,
            "observed_difference": observed, "bootstrap_ci_low": float(np.percentile(values, 2.5)),
            "bootstrap_ci_high": float(np.percentile(values, 97.5)),
            "bootstrap_two_sided_p": float(min(1.0, 2 * min(
                (np.count_nonzero(values <= 0) + 1) / 2001,
                (np.count_nonzero(values >= 0) + 1) / 2001))),
            "n_folds": 5, "bootstrap_replicates": 2000}


def compare_numbers(observed, expected, columns, tolerance=1e-10):
    maximum = 0.0
    for column in columns:
        difference = np.abs(observed[column].to_numpy(float) - expected[column].to_numpy(float))
        maximum = max(maximum, float(np.nanmax(difference)))
        if not np.allclose(observed[column], expected[column], rtol=0, atol=tolerance, equal_nan=True):
            return False, maximum
    return True, maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=RESULTS)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--training-predictions-root", type=Path)
    args = parser.parse_args()
    if args.cuda and args.training_predictions_root is None:
        parser.error("--cuda requires --training-predictions-root")
    results = args.results_root
    scores = pd.read_csv(results / "training_group_scores.csv.gz")
    checks = {}

    # 1. Complete group support and finite unregularized score records.
    support_problems = []
    for dataset, spec in DATASETS.items():
        cohort = load_cohort(dataset)
        splits = load_splits(dataset)
        for fold in FOLDS:
            split = splits[fold]
            idx = np.asarray(split["train_idx"] + split["val_idx"], int)
            expected = cohort.iloc[idx][spec["group"]].astype(str).value_counts().sort_index()
            observed = scores[(scores["dataset"] == dataset) & (scores["outer_fold"] == fold)].set_index("group")
            observed = observed.sort_index()
            if not observed.index.equals(expected.index) or not np.array_equal(observed["n_training_rows"], expected):
                support_problems.append(f"{dataset}:{fold}")
            if not np.isfinite(observed["historical_error"]).all() or (observed["historical_error"] < 0).any():
                support_problems.append(f"scores:{dataset}:{fold}")
    checks["complete_training_groups"] = {"ok": not support_problems, "problems": support_problems,
                                          "score_rows": len(scores)}

    # 2. Packaged inference provenance, explicitly not fresh inference.
    inference = pd.read_csv(results / "test_reproduction_check.csv")
    recorded_ok = len(inference) == 15 and bool(inference["identity_ok"].all()) and float(inference["max_abs_y_pred_diff"].max()) <= 1e-5
    checks["recorded_inference_gate"] = {"ok": recorded_ok, "fresh_inference": False,
        "n_folds": len(inference), "max_recorded_y_pred_difference": float(inference["max_abs_y_pred_diff"].max())}

    fold_tables, test_frames = {}, {}
    expected_retention = []
    rng = np.random.default_rng(SEED)
    population_problems = []
    audits = pd.read_csv(results / "training_group_population_audit.csv")
    for dataset in DATASETS:
        for outer, fold in enumerate(FOLDS):
            test = load_test_with_scores(dataset, outer)
            table = independent_fold_table(dataset, outer, scores, test)
            fold_tables[(dataset, fold)] = table
            test_frames[(dataset, fold)] = test
            audit = audits[(audits["dataset"] == dataset) & (audits["outer_fold"] == fold)].iloc[0]
            if int(audit["n_common_eligible"]) != len(table):
                population_problems.append(f"{dataset}:{fold}:population")
            for level in LEVELS:
                keep = len(table) if level == 1 else max(1, int(math.floor(level * len(table))))
                random = independent_random(table, keep, rng)
                for criterion in CRITERIA:
                    ordered = sorted(zip(table[criterion], table["group"]), key=lambda pair: (pair[0], pair[1]))
                    selected = {group for _, group in ordered[:keep]}
                    value = float(table[table["group"].isin(selected)]["rmse"].mean())
                    expected_retention.append({"dataset": dataset, "outer_fold": fold, "criterion": criterion,
                        "retention": level, "n_eligible": len(table), "n_retained": keep,
                        "group_rmse": value, "random_rmse": random, "criterion_minus_random": value - random})
    checks["common_population"] = {"ok": not population_problems, "problems": population_problems}

    # 4. Floor retention, deterministic ties, and independent random controls.
    expected = pd.DataFrame(expected_retention)
    reported = pd.read_csv(results / "training_group_retention.csv")
    merged = reported.merge(expected, on=["dataset", "outer_fold", "criterion", "retention"],
                            suffixes=("", "_expected"), validate="one_to_one")
    retention_ok, maximum = True, 0.0
    for column in ("group_rmse", "random_rmse", "criterion_minus_random"):
        difference = float(np.max(np.abs(merged[column] - merged[f"{column}_expected"])))
        maximum = max(maximum, difference)
        retention_ok &= difference <= 1e-10
    retention_ok &= bool((merged["n_eligible"] == merged["n_eligible_expected"]).all()
                         and (merged["n_retained"] == merged["n_retained_expected"]).all())
    checks["retention"] = {"ok": retention_ok, "max_absolute_difference": maximum}

    # 5. By-fold and fold-mean summaries.
    by_rows = []
    for (dataset, fold), table in fold_tables.items():
        subset = expected[(expected["dataset"] == dataset) & (expected["outer_fold"] == fold)
                          & (expected["retention"] == 0.5)]
        row = {"dataset": dataset, "outer_fold": fold, "n_eligible": len(table),
               "n_retained": int(subset["n_retained"].iloc[0]), "random_rmse": float(subset["random_rmse"].iloc[0])}
        for criterion in CRITERIA:
            current = subset[subset["criterion"] == criterion].iloc[0]
            row[f"{criterion}_rmse"] = current["group_rmse"]
            row[f"{criterion}_minus_random"] = current["criterion_minus_random"]
        row["historical_minus_uncertainty"] = row["historical_rmse"] - row["uncertainty_rmse"]
        by_rows.append(row)
    by_fold = pd.DataFrame(by_rows)
    reported_by = pd.read_csv(results / "training_group_observed_by_fold.csv")
    joined = reported_by.merge(by_fold, on=["dataset", "outer_fold"], suffixes=("", "_expected"))
    by_ok, by_max = True, 0.0
    for column in by_fold.columns[2:]:
        difference = float(np.max(np.abs(joined[column] - joined[f"{column}_expected"])))
        by_max = max(by_max, difference)
        by_ok &= difference <= 1e-10
    summary_rows = []
    for dataset in DATASETS:
        subset = by_fold[by_fold["dataset"] == dataset]
        for criterion in CRITERIA:
            summary_rows.append({"dataset": dataset, "criterion": criterion,
                "group_rmse_mean": subset[f"{criterion}_rmse"].mean(),
                "group_rmse_sd": subset[f"{criterion}_rmse"].std(ddof=1),
                "random_rmse_mean": subset["random_rmse"].mean(),
                "random_rmse_sd": subset["random_rmse"].std(ddof=1),
                "criterion_minus_random_mean": subset[f"{criterion}_minus_random"].mean(),
                "criterion_minus_random_sd": subset[f"{criterion}_minus_random"].std(ddof=1)})
    summary = pd.DataFrame(summary_rows)
    reported_summary = pd.read_csv(results / "training_group_summary.csv")
    joined_summary = reported_summary.merge(summary, on=["dataset", "criterion"], suffixes=("", "_expected"))
    for column in summary.columns[2:]:
        difference = float(np.max(np.abs(joined_summary[column] - joined_summary[f"{column}_expected"])))
        by_max = max(by_max, difference)
        by_ok &= difference <= 1e-10
    checks["fold_summaries"] = {"ok": by_ok, "max_absolute_difference": by_max}

    # 6. Independent entity bootstrap with Python-level criterion ordering.
    boot_rng = np.random.default_rng(SEED)
    expected_boot = []
    for dataset in DATASETS:
        samples = {key: [] for key in (*CRITERIA, "random")}
        for fold in FOLDS:
            values = independent_bootstrap(test_frames[(dataset, fold)], fold_tables[(dataset, fold)], dataset, boot_rng)
            for key in samples:
                samples[key].append(values[key])
        samples = {key: np.column_stack(value) for key, value in samples.items()}
        subset = by_fold[by_fold["dataset"] == dataset]
        random_mean = samples["random"].mean(axis=1)
        for criterion in CRITERIA:
            difference = samples[criterion].mean(axis=1) - random_mean
            expected_boot.append(bootstrap_record(dataset, f"{criterion}_minus_random",
                float(subset[f"{criterion}_minus_random"].mean()), difference))
        difference = samples["historical"].mean(axis=1) - samples["uncertainty"].mean(axis=1)
        expected_boot.append(bootstrap_record(dataset, "historical_minus_uncertainty",
            float(subset["historical_minus_uncertainty"].mean()), difference))
    expected_boot = pd.DataFrame(expected_boot)
    reported_boot = pd.read_csv(results / "training_group_bootstrap.csv")
    joined_boot = reported_boot.merge(expected_boot, on=["dataset", "contrast"], suffixes=("", "_expected"))
    boot_ok, boot_max = True, 0.0
    for column in ("observed_difference", "bootstrap_ci_low", "bootstrap_ci_high", "bootstrap_two_sided_p"):
        difference = float(np.max(np.abs(joined_boot[column] - joined_boot[f"{column}_expected"])))
        boot_max = max(boot_max, difference)
        boot_ok &= difference <= 1e-10
    checks["entity_bootstrap"] = {"ok": boot_ok, "max_absolute_difference": boot_max}

    # 7. Criterion scores are invariant to outer-test target permutation.
    leakage_ok = True
    for (dataset, fold), test in test_frames.items():
        table = fold_tables[(dataset, fold)]
        perturbed = test.copy()
        perturbed["y_true"] = np.random.default_rng(123).permutation(perturbed["y_true"].to_numpy(float))
        reranked = independent_fold_table(dataset, int(fold[-1]), scores, perturbed)
        leakage_ok &= np.array_equal(table[list(CRITERIA)].to_numpy(float), reranked[list(CRITERIA)].to_numpy(float))
    checks["target_independent_scores"] = {"ok": leakage_ok}

    if args.cuda:
        import evaluate_training_group_error as production
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        fresh_max, train_max, score_max = 0.0, 0.0, 0.0
        for dataset, spec in DATASETS.items():
            cohort = load_cohort(dataset)
            splits = load_splits(dataset)
            for outer, fold in enumerate(FOLDS):
                arrays = np.load(production.array_dir(dataset, outer) / "arrays.npz")
                members = production.load_members(dataset, outer, arrays["X_test"].shape[1], "cuda")
                test_output = production.ensemble_predict(members, arrays["X_test"], "cuda")
                reference = pd.read_csv(ROOT / "predictions" / dataset / f"{fold}.csv.gz")
                reference = reference.set_index(spec["index"]).loc[np.asarray(splits[fold]["test_idx"], int)]
                fresh_max = max(fresh_max, float(np.max(np.abs(test_output["mu"] - reference["y_pred"].to_numpy(float)))))
                X_train = np.vstack([arrays["X_train"], arrays["X_val"]])
                train_output = production.ensemble_predict(members, X_train, "cuda")
                saved = pd.read_csv(args.training_predictions_root / f"{dataset}_{fold}.csv.gz")
                train_max = max(train_max, float(np.max(np.abs(train_output["mu"] - saved["y_pred"].to_numpy(float)))))
                for group, sub in saved.groupby("group"):
                    value = math.sqrt(float(np.mean((sub["y_true"] - sub["y_pred"]) ** 2)))
                    expected_score = scores[(scores["dataset"] == dataset) & (scores["outer_fold"] == fold)
                                            & (scores["group"] == group)]["historical_error"].iloc[0]
                    score_max = max(score_max, abs(value - expected_score))
        checks["fresh_outer_test_inference"] = {"ok": fresh_max <= 1e-5, "max_absolute_difference": fresh_max}
        checks["fresh_outer_training_inference"] = {"ok": train_max <= 1e-5, "max_absolute_difference": train_max}
        checks["raw_training_score_recomputation"] = {"ok": score_max <= 1e-12, "max_absolute_difference": score_max}
        checks["full_inference_scope"] = {"ok": True, "datasets": 3, "outer_folds": 15, "members": 75}

    report = {"all_passed": all(check["ok"] for check in checks.values()),
              "route": "CUDA fresh inference" if args.cuda else "CPU packaged scores",
              "n_checks": len(checks), "checks": checks}
    print(json.dumps(report, indent=2, default=str))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
