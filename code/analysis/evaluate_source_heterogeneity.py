"""Evaluate provenance-stratified metrics and matched-population contrasts."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "analysis"))
from applicability_common import (DATASETS, assert_frame_close, load_cohort,
                                  load_test_with_scores, retained_count)

CANONICAL = ROOT / "results" / "cross_study" / "source_heterogeneity"
DEFAULT_OUTPUT = ROOT / "results" / "reproduction" / "source_heterogeneity"
RETENTIONS = (0.25, 0.50, 0.75, 1.0)
CRITERIA = ("mean_sigma", "mean_support", "mean_tanimoto", "mean_mahalanobis")


def group_criteria(dataset, frame, group_column):
    grouped = frame.groupby(group_column)
    return pd.DataFrame({
        "mean_sigma": grouped["sigma_total"].mean(),
        "mean_support": -grouped[DATASETS[dataset]["support"]].mean(),
        "mean_tanimoto": grouped["tanimoto_nn_distance"].mean(),
        "mean_mahalanobis": grouped["mahalanobis_feature_centroid"].mean(),
    })


def matched_contrasts(dataset, outer, source, frame, rng):
    group_column = DATASETS[dataset]["group"]
    scores = group_criteria(dataset, frame, group_column)
    sizes = frame.groupby(group_column).size()
    matched = sizes[sizes >= 3].index
    for column in scores:
        matched = matched.intersection(scores[column].dropna().index)
    matched = matched.to_numpy()
    n = len(matched)
    random = {level: [] for level in RETENTIONS}
    squared = (frame["y_true"] - frame["y_pred"]) ** 2
    for _ in range(500):
        permutation = rng.permutation(matched)
        for level in RETENTIONS:
            keep = retained_count(n, level)
            selected = frame[frame[group_column].isin(permutation[:keep])]
            per_group = squared.loc[selected.index].groupby(selected[group_column]).mean()
            random[level].append(float(np.sqrt(per_group).mean()))
    rows = []
    for criterion in CRITERIA:
        values = scores[criterion].reindex(matched)
        order = matched[np.argsort(values.to_numpy(), kind="mergesort")]
        for level in RETENTIONS:
            keep_n = retained_count(n, level)
            selected = frame[frame[group_column].isin(order[:keep_n])]
            per_group = squared.loc[selected.index].groupby(selected[group_column]).mean()
            value = float(np.sqrt(per_group).mean())
            rows.append({"dataset": dataset, "outer_fold": f"fold{outer}", "prediction_source": source,
                         "criterion": criterion, "retention": level, "n_matched_groups": n,
                         "n_retained": keep_n, "group_rmse": value,
                         "random_rmse": float(np.mean(random[level])),
                         "rmse_minus_random": value - float(np.mean(random[level]))})
    return rows


def attach_source(dataset, cohort, frame):
    if dataset == "stability_constants":
        ds1 = pd.read_csv(ROOT / "data" / "stability_constants" / "processed" / "ds1.csv")
        mapping = ds1.set_index("record_id")["cmi_source"].astype(str)
        left = cohort["record_id_x"].astype(str).map(mapping)
        right = cohort["record_id_y"].astype(str).map(mapping)
        source = left.where(left == right, left.fillna("") + "+" + right.fillna(""))
        return pd.Series(source.to_numpy(), index=cohort.index).reindex(frame["table_idx"].to_numpy()).to_numpy()
    column = "Source" if dataset == "bigsoldb_v2_2" else "reference"
    return cohort[column].astype(str).reindex(frame["cohort_index"].to_numpy()).to_numpy()


def source_metrics(dataset, outer, cohort, frame):
    frame = frame.copy()
    frame["_source"] = attach_source(dataset, cohort, frame)
    frame["_entity"] = frame[DATASETS[dataset]["entity"]].astype(str)
    rows = []
    for source, sub in frame.groupby("_source"):
        if len(sub) < 30:
            continue
        error = sub["y_true"].to_numpy(float) - sub["y_pred"].to_numpy(float)
        sigma = sub["sigma_total"].to_numpy(float)
        correlation = spearmanr(sigma, np.abs(error)) if len(np.unique(sigma)) > 1 else None
        rows.append({"dataset": dataset, "outer_fold": f"fold{outer}",
                     "source": source, "n_rows": len(sub), "n_entities": sub["_entity"].nunique(),
                     "n_groups": sub[DATASETS[dataset]["group"]].nunique(),
                     "rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error))),
                     "mean_sigma": float(np.mean(sigma)),
                     "spearman_sigma_abserr": float(correlation.statistic) if correlation is not None else np.nan,
                     "spearman_pvalue": float(correlation.pvalue) if correlation is not None else np.nan,
                     "picp90": float(np.mean(np.abs(error) <= 1.6448536269514722 * sigma))})
    return rows


def associations(dataset, outer, frame):
    group_column = DATASETS[dataset]["group"]
    grouped = frame.groupby(group_column)
    summary = grouped["sigma_total"].mean().to_frame("group_sigma")
    squared = (frame["y_true"] - frame["y_pred"]) ** 2
    summary["group_rmse"] = np.sqrt(squared.groupby(frame[group_column]).mean())
    rows = []
    if len(summary) > 2 and summary["group_sigma"].nunique() > 1:
        correlation = spearmanr(summary["group_sigma"], summary["group_rmse"])
        rows.append({"dataset": dataset, "outer_fold": f"fold{outer}", "level": "between_group",
                     "spearman": float(correlation.statistic), "pvalue": float(correlation.pvalue),
                     "n_units": len(summary)})
    sigma = frame["sigma_total"].to_numpy(float)
    absolute = np.abs(frame["y_true"].to_numpy(float) - frame["y_pred"].to_numpy(float))
    codes = frame[group_column].astype(str).to_numpy()
    delta_sigma = sigma - pd.Series(sigma).groupby(codes).transform("mean").to_numpy()
    delta_absolute = absolute - pd.Series(absolute).groupby(codes).transform("mean").to_numpy()
    if np.unique(delta_sigma).size > 1:
        correlation = spearmanr(delta_sigma, delta_absolute)
        rows.append({"dataset": dataset, "outer_fold": f"fold{outer}", "level": "within_group_demeaned",
                     "spearman": float(correlation.statistic), "pvalue": float(correlation.pvalue),
                     "n_units": len(frame)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--compare-root", type=Path, default=CANONICAL)
    parser.add_argument("--no-compare", action="store_true")
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261224)
    matched_rows, source_rows, association_rows = [], [], []
    for dataset in DATASETS:
        cohort = load_cohort(dataset)
        for outer in range(5):
            fixed = load_test_with_scores(dataset, outer)
            frames = [("submitted", fixed)]
            if dataset == "stability_constants":
                frames.append(("nested", fixed.copy()))
            for source, frame in frames:
                matched_rows.extend(matched_contrasts(dataset, outer, source, frame, rng))
            source_rows.extend(source_metrics(dataset, outer, cohort, fixed))
            association_rows.extend(associations(dataset, outer, fixed))
        print(f"{dataset}: source analyses complete", flush=True)
    matched = pd.DataFrame(matched_rows)
    sources = pd.DataFrame(source_rows)
    associations_frame = pd.DataFrame(association_rows)
    outputs = {"matched_population_contrasts.csv": matched,
               "source_stratified_metrics.csv.gz": sources,
               "source_heterogeneity_summary.csv": associations_frame}
    for name, frame in outputs.items():
        frame.to_csv(args.output_root / name, index=False)
    if not args.no_compare:
        keys = {"matched_population_contrasts.csv": ["dataset", "outer_fold", "prediction_source", "criterion", "retention"],
                "source_stratified_metrics.csv.gz": ["dataset", "outer_fold", "source"],
                "source_heterogeneity_summary.csv": ["dataset", "outer_fold", "level"]}
        differences = {name: assert_frame_close(frame, pd.read_csv(args.compare_root / name), keys[name])
                       for name, frame in outputs.items()}
        print(json.dumps({"status": "passed", "max_absolute_difference": differences}, indent=2))


if __name__ == "__main__":
    main()
