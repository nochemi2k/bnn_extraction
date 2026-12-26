"""Verify packaged sensitivity predictions and independently recompute headline metrics.

The default route performs no model fitting and writes only to results/reproduction.
Use --rebuild-features or --rebuild-schemas for optional RDKit reconstruction checks.
"""
from __future__ import annotations

import argparse
import json
import math
from statistics import NormalDist

import numpy as np
import pandas as pd

from common import (
    BASE_SEED, CANDIDATE, DEFAULT_OUTPUT, ENSEMBLE_SIZE, FOLDS, MC_PASSES,
    MODEL_OFFSET, RESULTS, load_original_predictions, load_predictions,
    validate_schema_and_preprocessor, write_json,
)

HEADLINE_METRICS = (
    "row_rmse", "pair_averaged_rmse_min3", "picp90", "ace_nine_level",
)
Z90 = NormalDist().inv_cdf(0.95)


def close(observed: float, expected: float, *, legacy_relative: bool = False) -> bool:
    """Use magnitude-aware tolerance for legacy extreme relative-factor endpoints."""
    rtol = 1e-12 if legacy_relative else 0.0
    return bool(np.isclose(observed, expected, rtol=rtol, atol=1e-10))


def headline_metrics(frame: pd.DataFrame) -> dict[str, float]:
    """Independent NumPy definitions; no import from the downstream audit routines."""
    y = frame["y_true"].to_numpy(dtype=float)
    prediction = frame["y_pred"].to_numpy(dtype=float)
    sigma = frame["sigma_total"].to_numpy(dtype=float)
    levels = np.arange(0.1, 1.0, 0.1)
    coverage = np.asarray([
        np.mean(np.abs(y - prediction) <= NormalDist().inv_cdf(0.5 + 0.5 * level) * sigma)
        for level in levels
    ])
    pair_rmse = []
    for _, indices in frame.groupby("metal_species_pair", sort=True).indices.items():
        if len(indices) >= 3:
            error = y[indices] - prediction[indices]
            pair_rmse.append(float(np.sqrt(np.mean(error ** 2))))
    return {
        "row_rmse": float(np.sqrt(np.mean((y - prediction) ** 2))),
        "pair_averaged_rmse_min3": float(np.mean(pair_rmse)),
        "picp90": float(coverage[-1]),
        "ace_nine_level": float(np.mean(np.abs(coverage - levels))),
    }


def agreement_metrics(original: pd.DataFrame, fold_local: pd.DataFrame) -> dict[str, float]:
    original_prediction = original["y_pred"].to_numpy(dtype=float)
    local_prediction = fold_local["y_pred"].to_numpy(dtype=float)
    original_sigma = original["sigma_total"].to_numpy(dtype=float)
    local_sigma = fold_local["sigma_total"].to_numpy(dtype=float)
    difference = local_prediction - original_prediction
    k = math.floor(0.5 * len(fold_local))
    original_order = np.argsort(original_sigma, kind="stable")[:k]
    local_order = np.argsort(local_sigma, kind="stable")[:k]
    intersection = len(np.intersect1d(original_order, local_order, assume_unique=True))
    return {
        "pearson_r_y_pred": float(np.corrcoef(original_prediction, local_prediction)[0, 1]),
        "mean_abs_y_pred_change": float(np.mean(np.abs(difference))),
        "retained_50pct_overlap_fraction": float(intersection / k),
    }


def comparison_reference(variant: str, fold: str, level: str = "fold") -> pd.DataFrame:
    table = pd.read_csv(RESULTS / "prediction_comparison.csv")
    selected = table[
        (table["variant"] == variant)
        & (table["outer_fold"] == fold)
        & (table["level"] == level)
    ]
    if len(selected) != 41:
        raise ValueError(f"Incomplete comparison reference: {variant}, {fold}, {level}")
    return selected.set_index("metric")["value"]


def agreement_reference(fold: str) -> pd.Series:
    table = pd.read_csv(RESULTS / "prediction_agreement.csv")
    selected = table[table["fold"] == fold]
    if len(selected) != 1:
        raise ValueError(f"Incomplete agreement reference: {fold}")
    return selected.iloc[0]


def validate_prediction_frame(fold: str, local: pd.DataFrame, original: pd.DataFrame) -> dict:
    if len(local) != len(original) or len(local) == 0:
        raise ValueError(f"{fold}: prediction row count mismatch")
    for column in ("table_idx", "record_id", "pair_id", "ligand_smiles", "metal_species_pair"):
        if not local[column].astype(str).equals(original[column].astype(str)):
            raise ValueError(f"{fold}: original/fold-local {column} alignment differs")
    if not np.allclose(local["y_true"], original["y_true"], rtol=0, atol=1e-12):
        raise ValueError(f"{fold}: original/fold-local targets differ")
    if not local["fold_id"].eq(fold).all() or not local["outer_fold"].eq(fold).all():
        raise ValueError(f"{fold}: fold labels differ")
    if not local["model_id"].eq(CANDIDATE).all() or not local["candidate"].eq(CANDIDATE).all():
        raise ValueError(f"{fold}: model labels differ")
    if not local["final_fit"].eq("fold_local_descriptor_schema").all():
        raise ValueError(f"{fold}: final-fit labels differ")
    if not local["member_id"].eq(-1).all() or not local["inner_fold"].eq(-1).all():
        raise ValueError(f"{fold}: ensemble metadata differ")

    variance_columns = (
        "var_aleatoric", "var_epistemic_within", "var_epistemic_between",
        "var_epistemic_total", "var_epistemic", "var_total",
    )
    variance = local[list(variance_columns)].to_numpy(dtype=float)
    if not np.isfinite(variance).all() or not (variance >= 0).all():
        raise ValueError(f"{fold}: invalid variance components")
    sigma_columns = (
        "sigma_aleatoric", "sigma_epistemic_within", "sigma_epistemic_between",
        "sigma_epistemic_total", "sigma_epistemic", "sigma_total",
    )
    sigma = local[list(sigma_columns)].to_numpy(dtype=float)
    if not np.isfinite(sigma).all() or not (sigma >= 0).all() or not (local["sigma_total"] > 0).all():
        raise ValueError(f"{fold}: invalid predictive standard deviations")
    # These stored fields originate from float32 model inference; use the audited tolerance.
    if not np.allclose(local["sigma_total"] ** 2, local["var_total"], rtol=1e-5, atol=1e-6):
        raise ValueError(f"{fold}: sigma_total and var_total differ")
    lower, upper = local["lower_90"].to_numpy(float), local["upper_90"].to_numpy(float)
    if not np.isfinite(lower).all() or not np.isfinite(upper).all() or not (lower <= upper).all():
        raise ValueError(f"{fold}: invalid intervals")
    if not np.allclose(lower, local["y_pred"] - Z90 * local["sigma_total"], rtol=0, atol=1e-5):
        raise ValueError(f"{fold}: lower interval differs")
    if not np.allclose(upper, local["y_pred"] + Z90 * local["sigma_total"], rtol=0, atol=1e-5):
        raise ValueError(f"{fold}: upper interval differs")
    if not local["y_pred"].map(np.isfinite).all() or not local["n_posterior_samples"].eq(MC_PASSES).all():
        raise ValueError(f"{fold}: invalid predictions or MC-pass metadata")
    expected_seeds = ",".join(str(BASE_SEED + 100000 + int(fold[-1]) * 1000 + member * 10 + MODEL_OFFSET)
                              for member in range(ENSEMBLE_SIZE))
    if not local["prediction_seed"].astype(str).eq(expected_seeds).all():
        raise ValueError(f"{fold}: training seed metadata differ")
    return {"n_rows": len(local), "original_row_alignment": True, "prediction_integrity": True}


def verify_member_metrics() -> dict:
    table = pd.read_csv(RESULTS / "member_train_metrics.csv")
    if len(table) != 25 or set(table["outer_fold"]) != set(FOLDS):
        raise ValueError("Expected 25 member records across five folds")
    for fold in FOLDS:
        rows = table[table["outer_fold"] == fold].sort_values("member")
        expected = [BASE_SEED + 100000 + int(fold[-1]) * 1000 + member * 10 + MODEL_OFFSET
                    for member in range(ENSEMBLE_SIZE)]
        if rows["member"].tolist() != list(range(ENSEMBLE_SIZE)) or rows["seed"].tolist() != expected:
            raise ValueError(f"{fold}: member seed table differs")
        if not (rows["inference_seed"] == rows["seed"] + 11).all():
            raise ValueError(f"{fold}: inference seeds differ")
    return {"n_members": len(table), "fixed_seeds_verified": True}


def verify(*, rebuild_features: bool = False, rebuild_schemas: bool = False) -> dict:
    fold_reports = {}
    maximum_metric_difference = 0.0
    headline_summary = {}
    processed = splits = None
    if rebuild_features or rebuild_schemas:
        from common import load_cohort, load_splits
        processed, splits = load_cohort(), load_splits()

    for fold in FOLDS:
        schema_report = validate_schema_and_preprocessor(fold)
        local, original = load_predictions(fold), load_original_predictions(fold)
        prediction_report = validate_prediction_frame(fold, local, original)
        observed = headline_metrics(local)
        expected = comparison_reference("fold_local", fold)
        differences = {}
        for metric in HEADLINE_METRICS:
            difference = abs(observed[metric] - float(expected[metric]))
            maximum_metric_difference = max(maximum_metric_difference, difference)
            differences[metric] = difference
            if not close(observed[metric], float(expected[metric])):
                raise ValueError(f"{fold}: independently recomputed {metric} differs")
        observed_agreement = agreement_metrics(original, local)
        expected_agreement = agreement_reference(fold)
        for metric, value in observed_agreement.items():
            difference = abs(value - float(expected_agreement[metric]))
            maximum_metric_difference = max(maximum_metric_difference, difference)
            differences[metric] = difference
            if not close(value, float(expected_agreement[metric])):
                raise ValueError(f"{fold}: independently recomputed {metric} differs")
        headline_summary[fold] = {**observed, **observed_agreement}
        fold_reports[fold] = {
            **schema_report, **prediction_report,
            "headline_metrics": observed,
            "prediction_agreement": observed_agreement,
            "max_abs_recomputed_metric_difference": max(differences.values()),
        }
        if rebuild_features or rebuild_schemas:
            from features import rebuild_fold
            fold_reports[fold]["feature_reconstruction"] = rebuild_fold(
                processed, splits[fold], fold, selection=rebuild_schemas
            )

    fold_mean = {
        metric: float(np.mean([headline_summary[fold][metric] for fold in FOLDS]))
        for metric in headline_summary[FOLDS[0]]
    }
    original_mean = {
        metric: float(np.mean([headline_metrics(load_original_predictions(fold))[metric]
                               for fold in FOLDS])) for metric in HEADLINE_METRICS
    }
    for metric in HEADLINE_METRICS:
        expected = comparison_reference("fold_local", "fold_mean", "fold_mean")[metric]
        if not close(fold_mean[metric], float(expected)):
            raise ValueError(f"Fold-mean {metric} differs")
        delta_reference = comparison_reference("fold_local_minus_original", "fold_mean_delta", "delta")
        if not close(fold_mean[metric] - original_mean[metric], float(delta_reference[metric])):
            raise ValueError(f"Fold-mean delta for {metric} differs")
    expected_agreement = pd.read_csv(RESULTS / "prediction_agreement.csv")
    for metric in ("pearson_r_y_pred", "mean_abs_y_pred_change", "retained_50pct_overlap_fraction"):
        if not close(fold_mean[metric], float(expected_agreement[metric].mean())):
            raise ValueError(f"Fold-mean {metric} differs")

    bootstrap = pd.read_csv(RESULTS / "bootstrap_comparison.csv")
    if len(bootstrap) != 180 or set(bootstrap["variant"]) != {
        "original", "fold_local", "fold_local_minus_original"
    }:
        raise ValueError("Compact bootstrap table inventory differs")
    return {
        "status": "passed",
        "route": "fixed_predictions" if not (rebuild_features or rebuild_schemas) else "feature_reconstruction",
        "candidate": CANDIDATE,
        "scope": "five fixed outer folds; not model search or external validation",
        "prediction_checks": fold_reports,
        "member_training_records": verify_member_metrics(),
        "fold_mean_metrics": fold_mean,
        "original_fold_mean_metrics": original_mean,
        "fold_local_minus_original": {
            metric: fold_mean[metric] - original_mean[metric] for metric in HEADLINE_METRICS
        },
        "max_abs_recomputed_metric_difference": maximum_metric_difference,
        "ordinary_metric_atol": 1e-10,
        "legacy_extreme_relative_factor_policy": "rtol=1e-12 and atol=1e-10; absolute-only comparison is inappropriate",
        "compact_bootstrap_rows": len(bootstrap),
        "bootstrap_recomputed": False,
        "feature_reconstruction_requested": bool(rebuild_features or rebuild_schemas),
        "schema_selection_rebuilt": bool(rebuild_schemas),
        "model_fits_rerun": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT / "verification.json"))
    parser.add_argument("--rebuild-features", action="store_true",
                        help="also rebuild RDKit matrices and train-only scalers")
    parser.add_argument("--rebuild-schemas", action="store_true",
                        help="also repeat target-free selection on outer-training ligand rows")
    args = parser.parse_args()
    report = verify(rebuild_features=args.rebuild_features or args.rebuild_schemas,
                    rebuild_schemas=args.rebuild_schemas)
    from pathlib import Path
    output = Path(args.output)
    write_json(output, report)
    print(json.dumps({
        "status": report["status"],
        "folds": len(report["prediction_checks"]),
        "max_abs_recomputed_metric_difference": report["max_abs_recomputed_metric_difference"],
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
