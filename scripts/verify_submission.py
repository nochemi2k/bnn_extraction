"""Validate the final JCIM sources against canonical numerical outputs."""
from __future__ import annotations

from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "JCIM_tex" / "main" / "main.tex"
SI = ROOT / "JCIM_tex" / "si" / "si.tex"
BIB = ROOT / "JCIM_tex" / "main" / "references.bib"
ERRORS: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        ERRORS.append(message)


def close(actual: float, expected: float, message: str, digits: int = 3) -> None:
    check(round(float(actual), digits) == expected, f"{message}: {actual} != {expected}")


def fold_half(path: Path, strategy: str, metric: str) -> tuple[float, float]:
    frame = pd.read_csv(path)
    selected = frame[(frame["strategy"] == strategy) & np.isclose(frame["retention"], 0.5)]
    per_fold = selected.groupby("fold_id")[metric].mean()
    check(len(per_fold) == 5, f"{path}: {strategy} does not have five fold summaries")
    return float(per_fold.mean()), float(per_fold.std(ddof=1))


def main() -> int:
    main_tex = MAIN.read_text(encoding="utf-8")
    si_tex = SI.read_text(encoding="utf-8")
    bib = BIB.read_text(encoding="utf-8")
    check(
        "Reliability-Driven Applicability Domains for Context-Dependent Chemical Prediction" in main_tex,
        "Current manuscript title is missing",
    )
    check("all 25 checkpoints for the selected primary ensemble" in main_tex,
          "Primary-weight availability statement is missing")
    check("all 50 external ensemble-member checkpoints" in main_tex,
          "External-weight availability statement is missing")
    check("25 for BigSolDB and 25 for the Liu extraction dataset" in si_tex,
          "SI does not enumerate both external checkpoint sets")
    check("TBD" not in main_tex + si_tex + bib, "Placeholder metadata remains in the submission")

    citations = {
        key.strip()
        for group in re.findall(r"\\cite\{([^}]+)\}", main_tex)
        for key in group.split(",")
    }
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    check(citations == bib_keys, "Main bibliography must contain exactly the cited entries")
    check(not re.search(r"\bfile\s*=", bib), "Bibliography contains a local file field")

    for document, tex, expected in (("main", main_tex, 5), ("si", si_tex, 10)):
        figures = re.findall(r"\\includegraphics\[[^]]+\]\{([^}]+\.pdf)\}", tex)
        check(len(figures) == expected, f"{document}: expected {expected} figures, found {len(figures)}")
        for figure in figures:
            check((ROOT / "JCIM_tex" / document / "figures" / figure).is_file(),
                  f"{document}: missing figure {figure}")

    reference = ROOT / "external_validation" / "reference"
    big_path = reference / "bigsoldb" / "retention_fold_metrics.csv"
    liu_path = reference / "lanthanide" / "distance_retention" / "retention_fold_metrics.csv"
    external_expected = {
        ("big", "uncertainty"): (0.755, 0.090),
        ("big", "tanimoto"): (0.829, 0.060),
        ("big", "mahalanobis"): (0.831, 0.067),
        ("big", "random"): (0.876, 0.071),
        ("liu", "uncertainty"): (0.460, 0.078),
        ("liu", "tanimoto"): (0.634, 0.209),
        ("liu", "mahalanobis"): (0.584, 0.272),
        ("liu", "random"): (0.657, 0.095),
    }
    for (dataset, strategy), expected in external_expected.items():
        path = big_path if dataset == "big" else liu_path
        metric = "row_rmse" if dataset == "big" else "metal_pair_balanced_rmse"
        observed = fold_half(path, strategy, metric)
        close(observed[0], expected[0], f"{dataset}/{strategy} half-retention mean")
        close(observed[1], expected[1], f"{dataset}/{strategy} half-retention SD")

    group = pd.read_csv(ROOT / "results" / "task_level_decision_value" / "fixed_coverage_summary.csv")
    group = group[np.isclose(group["coverage"], 0.5)].set_index(["dataset", "method"])
    group_expected = {
        "primary": {
            "uncertainty_mean": (1.318, 0.102), "tanimoto": (2.132, 0.328),
            "mahalanobis": (2.013, 0.248), "random": (2.078, 0.129),
        },
        "lanthanide": {
            "uncertainty_mean": (0.480, 0.129), "tanimoto": (0.644, 0.134),
            "mahalanobis": (0.688, 0.137), "random": (0.681, 0.106),
        },
        "bigsoldb": {
            "uncertainty_mean": (0.765, 0.058), "tanimoto": (0.796, 0.058),
            "mahalanobis": (0.803, 0.077), "random": (0.803, 0.060),
        },
    }
    for dataset, methods in group_expected.items():
        for method, expected in methods.items():
            row = group.loc[(dataset, method)]
            close(row["task_equal_rmse"], expected[0], f"{dataset}/{method} group RMSE")
            close(row["task_equal_rmse_fold_sd"], expected[1], f"{dataset}/{method} group RMSE SD")
            displayed = f"{expected[0]:.3f} \\(\\pm\\) {expected[1]:.3f}"
            check(displayed in main_tex, f"Main Table 1 does not contain {displayed}")

    compliance = pd.read_csv(
        ROOT / "results" / "task_level_decision_value" / "factor_two_group_enrichment_fold.csv"
    )
    compliance = compliance.groupby(["dataset", "method"])["factor_two_compliance_pct"].agg(["mean", "std"])
    compliance_expected = {
        "primary": {"uncertainty_mean": (25.2, 3.6), "tanimoto": (8.8, 7.0),
                    "mahalanobis": (11.2, 5.8), "random": (13.4, 2.0)},
        "lanthanide": {"uncertainty_mean": (64.0, 12.3), "tanimoto": (47.1, 9.9),
                       "mahalanobis": (40.4, 2.9), "random": (39.6, 9.3)},
        "bigsoldb": {"uncertainty_mean": (5.9, 3.6), "tanimoto": (9.4, 4.8),
                     "mahalanobis": (2.9, 2.1), "random": (7.8, 4.2)},
    }
    for dataset, methods in compliance_expected.items():
        for method, expected in methods.items():
            row = compliance.loc[(dataset, method)]
            close(row["mean"], expected[0], f"{dataset}/{method} factor-of-two mean", digits=1)
            close(row["std"], expected[1], f"{dataset}/{method} factor-of-two SD", digits=1)
            displayed = f"{expected[0]:.1f} \\(\\pm\\) {expected[1]:.1f}"
            check(displayed in main_tex, f"Main Table 2 does not contain {displayed}")

    matched = pd.read_csv(
        ROOT / "results" / "dependence_aware_bootstrap" / "primary_matched_population_summary.csv"
    )
    check(len(matched) == 6, "Primary matched-population summary is incomplete")
    primary_boot = pd.read_csv(
        ROOT / "results" / "dependence_aware_bootstrap" / "primary_ligand_bootstrap.csv"
    )
    check(((primary_boot["population"] == "matched").sum()) == 7,
          "Primary matched-population bootstrap contrasts are incomplete")

    external_weights = list((ROOT / "external_validation" / "weights").glob("*/fold*/member_*.pt"))
    check(len(external_weights) == 50, f"Expected 50 external checkpoints, found {len(external_weights)}")
    primary_archive = ROOT / "artifacts" / "checkpoints.7z"
    check(primary_archive.is_file() and primary_archive.stat().st_size > 100_000_000,
          "Primary checkpoint archive is absent or unfetched")

    print(f"Checked {len(citations)} cited references, 5 main figures, and 10 SI figures")
    print("Recomputed external half-retention metrics and both group-wise main tables")
    print(f"Found {len(external_weights)} external checkpoints and the primary checkpoint archive")
    for error in ERRORS:
        print(f"ERROR: {error}")
    print(f"SUBMISSION AUDIT: {len(ERRORS)} error(s)")
    return 1 if ERRORS else 0


if __name__ == "__main__":
    sys.exit(main())
