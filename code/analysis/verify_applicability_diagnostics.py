"""Run ten cross-analysis checks against packaged scientific reference values."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "analysis"))
from applicability_common import (coverage_metrics, group_table, load_predictions,
                                  retained_count, retention_values)

REFERENCE = ROOT / "results" / "reference" / "applicability"
NESTED = ROOT / "results" / "stability_constants" / "nested_selection"
STRUCTURAL = ROOT / "results" / "cross_study" / "structural_distinctness"
SOURCE = ROOT / "results" / "cross_study" / "source_heterogeneity"
TRAINING = ROOT / "results" / "cross_study" / "training_group_error"
CANONICAL = ROOT / "results" / "cross_study" / "task_level_decision_value"


def numeric_difference(left, right, columns):
    maximum = 0.0
    for column in columns:
        a = left[column].to_numpy(float)
        b = right[column].to_numpy(float)
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            return float("inf")
        finite = np.isfinite(a) & np.isfinite(b)
        if finite.any():
            maximum = max(maximum, float(np.max(np.abs(a[finite] - b[finite]))))
    return maximum


def main():
    frames = [load_predictions("stability_constants", outer) for outer in range(5)]
    tasks = [group_table(frame, "metal_species_pair", minimum=3) for frame in frames]
    metrics = pd.DataFrame([{"outer_fold": f"fold{outer}", **coverage_metrics(frame),
                             "pair_averaged_rmse_min3": float(tasks[outer]["task_rmse"].mean()),
                             "n_eligible_groups": len(tasks[outer])}
                            for outer, frame in enumerate(frames)])
    factor_rows, retention_rows = [], []
    for outer, fold_tasks in enumerate(tasks):
        factor = retention_values(fold_tasks, "uncertainty_mean", 0.5, 20261226 + outer)
        factor_rows.append({"outer_fold": f"fold{outer}", **factor})
        for coverage in (0.25, 0.5, 0.75, 1.0):
            retention_rows.append({"outer_fold": f"fold{outer}", "coverage": coverage,
                                   **retention_values(fold_tasks, "uncertainty_mean", coverage, 20261230 + outer)})
    factor = pd.DataFrame(factor_rows)
    retention = pd.DataFrame(retention_rows)
    checks = []

    identity = json.loads((NESTED / "prediction_identity.json").read_text())
    checks.append({"check": "prediction_identity", "passed": bool(identity["all_exact"]),
                   "details": {"folds": len(identity["folds"]), "columns": identity["columns"]}})

    pair_unique = all(frame["pair_id"].nunique() == len(frame) for frame in frames)
    fewer_groups = all(frame["metal_species_pair"].nunique() < len(frame) for frame in frames)
    group_counts_ok = all(len(tasks[outer]) <= frames[outer]["metal_species_pair"].nunique() for outer in range(5))
    checks.append({"check": "real_decision_group_identifiers", "passed": pair_unique and fewer_groups and group_counts_ok,
                   "details": {"pair_id_unique_per_row": pair_unique, "eligible_not_above_group_count": group_counts_ok}})

    reference_metrics = pd.read_csv(REFERENCE / "recomputed_stability_constants_metrics.csv")
    difference = numeric_difference(metrics, reference_metrics,
        ["row_rmse", "row_mae", "picp90", "ace_nine_level", "pair_averaged_rmse_min3"])
    mean = metrics["pair_averaged_rmse_min3"].mean()
    sd = metrics["pair_averaged_rmse_min3"].std(ddof=1)
    checks.append({"check": "minimum_three_row_groups", "passed": difference <= 1e-10
                   and abs(mean - 2.078001) < 5e-7 and abs(sd - 0.130092) < 5e-7,
                   "details": {"pair_rmse_fold_mean": mean, "pair_rmse_fold_sd": sd,
                               "max_reference_difference": difference}})

    ace_mean, ace_sd = metrics["ace_nine_level"].mean(), metrics["ace_nine_level"].std(ddof=1)
    signed_label = "signed_coverage_error_90" in metrics and "ace_nine_level" in metrics
    checks.append({"check": "nine_level_ace", "passed": signed_label and abs(ace_mean - 0.050889) < 5e-7
                   and abs(ace_sd - 0.015485) < 5e-7,
                   "details": {"ace_fold_mean": ace_mean, "ace_fold_sd": ace_sd,
                               "signed_coverage_separately_labelled": signed_label}})

    reference_bootstrap = pd.read_csv(REFERENCE / "recomputed_stability_constants_bootstrap.csv")
    public_bootstrap = pd.read_csv(CANONICAL / "molecular_entity_bootstrap_contrasts.csv")
    public_bootstrap = public_bootstrap[public_bootstrap["dataset"] == "stability_constants"].drop(columns="cluster_unit")
    keys = ["dataset", "coverage", "uncertainty_method", "comparator", "metric"]
    joined_boot = reference_bootstrap.merge(public_bootstrap, on=keys, suffixes=("_reference", "_public"),
                                            validate="one_to_one")
    boot_columns = ["uncertainty_value", "comparator_value", "difference_uncertainty_minus_comparator",
                    "bootstrap_difference_ci_low", "bootstrap_difference_ci_high", "bootstrap_two_sided_p"]
    boot_max = max(float(np.max(np.abs(joined_boot[f"{column}_reference"] - joined_boot[f"{column}_public"])))
                   for column in boot_columns)
    random_row = reference_bootstrap[(reference_bootstrap["uncertainty_method"] == "uncertainty_mean")
        & (reference_bootstrap["comparator"] == "random")
        & (reference_bootstrap["metric"] == "factor_two_compliance_pct")].iloc[0]
    leaky = []
    for fold_tasks in tasks:
        ordered = fold_tasks.sort_values(["multiplicative_error_median", "task_value"], kind="stable")
        keep = retained_count(len(ordered), 0.5)
        leaky.append(100 * ordered.iloc[:keep]["factor_two_compliant"].mean())
    factor_ok = (abs(factor["uncertainty_factor_two_pct"].mean() - 25.1862) < 5e-5
                 and abs(random_row["comparator_value"] - 13.4394) < 5e-5
                 and abs(np.mean(leaky) - factor["uncertainty_factor_two_pct"].mean()) > 1.0
                 and abs(random_row["bootstrap_difference_ci_low"] - 8.7800) < 1e-4
                 and abs(random_row["bootstrap_difference_ci_high"] - 15.2578) < 1e-4)
    checks.append({"check": "uncertainty_only_factor_two", "passed": factor_ok,
                   "details": {"uncertainty_pct": factor["uncertainty_factor_two_pct"].mean(),
                               "canonical_random_pct": random_row["comparator_value"],
                               "observed_error_negative_control_pct": float(np.mean(leaky))}})

    floor_problems = []
    tables = [(retention, "coverage", "n_groups"),
              (pd.read_csv(TRAINING / "training_group_retention.csv"), "retention", "n_eligible"),
              (pd.read_csv(SOURCE / "matched_population_contrasts.csv"), "retention", "n_matched_groups"),
              (pd.read_csv(STRUCTURAL / "structural_stratified_retention.csv"), "retention", "n_units")]
    for table, coverage, count in tables:
        for row in table.itertuples():
            n, kept = int(getattr(row, count)), int(row.n_retained)
            if hasattr(row, "uncertainty_rmse_50") and not np.isfinite(row.uncertainty_rmse_50):
                continue
            level = float(getattr(row, coverage)) if coverage != "retention" or "retention" in table else 0.5
            expected = retained_count(n, level)
            if kept != expected:
                floor_problems.append({"n": n, "coverage": level, "observed": kept, "expected": expected})
    checks.append({"check": "floor_based_retention", "passed": not floor_problems,
                   "details": {"violations": floor_problems[:5]}})

    rmse_row = reference_bootstrap[(reference_bootstrap["uncertainty_method"] == "uncertainty_mean")
        & (reference_bootstrap["comparator"] == "random") & (reference_bootstrap["metric"] == "task_equal_rmse")].iloc[0]
    bootstrap_ok = (boot_max <= 1e-10 and int(rmse_row["bootstrap_repeats"]) == 2000
                    and abs(rmse_row["difference_uncertainty_minus_comparator"] + 0.760257) < 5e-7
                    and abs(rmse_row["bootstrap_difference_ci_low"] + 0.816581) < 5e-7
                    and abs(rmse_row["bootstrap_difference_ci_high"] + 0.607168) < 5e-7)
    checks.append({"check": "median_ties_and_fold_mean_bootstrap", "passed": bootstrap_ok,
                   "details": {"max_public_reference_difference": boot_max,
                               "task_equal_rmse_difference": rmse_row["difference_uncertainty_minus_comparator"]}})

    reference_retention = pd.read_csv(REFERENCE / "stability_constants_group_retention.csv")
    reference_factor = pd.read_csv(REFERENCE / "stability_constants_factor_two.csv")
    structural = pd.read_csv(STRUCTURAL / "structural_stratified_retention.csv")
    reference_structural = pd.read_csv(REFERENCE / "structural_retention.csv")
    reference_differences = {
        "recomputed_stability_constants_metrics.csv": difference,
        "recomputed_stability_constants_bootstrap.csv": boot_max,
        "stability_constants_group_retention.csv": numeric_difference(retention, reference_retention,
            ["n_groups", "n_retained", "uncertainty_rmse", "random_rmse"]),
        "stability_constants_factor_two.csv": numeric_difference(factor, reference_factor,
            ["n_groups", "n_retained", "uncertainty_rmse", "random_rmse", "uncertainty_factor_two_pct"]),
        "structural_retention.csv": numeric_difference(structural, reference_structural,
            ["n_units", "n_retained", "uncertainty_rmse_50", "random_rmse_50"]),
    }
    checks.append({"check": "five_packaged_references", "passed": max(reference_differences.values()) <= 1e-10,
                   "details": reference_differences})

    matched = pd.read_csv(SOURCE / "matched_population_contrasts.csv")
    population = matched.groupby(["dataset", "outer_fold", "prediction_source", "retention"])["n_matched_groups"].nunique()
    matched_floor = all(int(row.n_retained) == retained_count(int(row.n_matched_groups), float(row.retention))
                        for row in matched.itertuples())
    criteria_ok = set(matched["criterion"]) == {"mean_sigma", "mean_support", "mean_tanimoto", "mean_mahalanobis"}
    checks.append({"check": "matched_population_consistency", "passed": bool((population == 1).all()) and matched_floor and criteria_ok,
                   "details": {"rows": len(matched), "criteria": sorted(set(matched["criterion"]))}})

    process = subprocess.run([sys.executable, str(ROOT / "code" / "analysis" / "verify_nested_selection.py"),
                              "--skip-downstream"], cwd=ROOT, capture_output=True, text=True)
    nested_ok = process.returncode == 0
    checks.append({"check": "full_eleven_candidate_selection", "passed": nested_ok,
                   "details": {"returncode": process.returncode,
                               "stdout_tail": process.stdout.strip().splitlines()[-3:],
                               "stderr_tail": process.stderr.strip().splitlines()[-3:]}})

    report = {"all_passed": all(check["passed"] for check in checks),
              "n_checks": len(checks), "n_passed": int(sum(check["passed"] for check in checks)), "checks": checks}
    print(json.dumps(report, indent=2,
                     default=lambda value: value.item() if isinstance(value, np.generic) else str(value)))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
