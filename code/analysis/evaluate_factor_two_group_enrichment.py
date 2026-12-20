"""Evaluate factor-of-two-compliant groups at fixed 50% retention.

The symmetric group endpoint is median(10^abs(y_pred-y_true)). The reported
compliance is the percentage of retained groups whose endpoint is at most two.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "cross_study" / "task_level_decision_value"
METHODS = ("uncertainty_mean", "uncertainty_rms", "tanimoto", "mahalanobis", "random")
N_RANDOM = 500


def main() -> None:
    tasks = pd.read_csv(OUT / "task_scores.csv")
    rng = np.random.default_rng(20261123)
    rows = []
    for (dataset, fold), group in tasks.groupby(["dataset", "fold_id"], sort=True):
        n_retain = max(1, int(np.floor(0.5 * len(group))))
        for method in METHODS:
            if method == "random":
                replicate_values = []
                for _ in range(N_RANDOM):
                    retained = group.iloc[rng.choice(len(group), size=n_retain, replace=False)]
                    replicate_values.append(100 * (retained["multiplicative_error_median"] <= 2.0).mean())
                compliance = float(np.mean(replicate_values))
                random_sd = float(np.std(replicate_values, ddof=1))
            else:
                retained = group.sort_values([method, "task_value"], kind="stable").iloc[:n_retain]
                compliance = float(100 * (retained["multiplicative_error_median"] <= 2.0).mean())
                random_sd = np.nan
            rows.append({
                "dataset": dataset,
                "fold_id": fold,
                "method": method,
                "coverage": 0.5,
                "n_groups_total": len(group),
                "n_groups_retained": n_retain,
                "factor_two_compliance_pct": compliance,
                "factor_two_compliance_random_sd_pct": random_sd,
            })
    folds = pd.DataFrame(rows)
    folds.to_csv(OUT / "factor_two_group_enrichment_fold.csv", index=False)
    summary = folds.groupby(["dataset", "method"], as_index=False).agg(
        factor_two_compliance_pct=("factor_two_compliance_pct", "mean"),
        factor_two_compliance_fold_sd_pct=("factor_two_compliance_pct", "std"),
        n_groups_retained_mean=("n_groups_retained", "mean"),
    )
    summary.to_csv(OUT / "factor_two_group_enrichment_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
