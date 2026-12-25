"""Evaluate task-specific outer-training RMSE as an applicability criterion.

``evaluate`` is the ordinary CPU route and starts from the packaged group-score
table. ``predict`` is optional CUDA inference from extracted arrays/checkpoints;
it reproduces outer-test predictions before predicting outer-training rows.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "analysis"))
sys.path.insert(0, str(ROOT / "code" / "external_validation"))
from applicability_common import (DATASETS, FOLDS, assert_frame_close, bootstrap_row,
                                  load_cohort, load_splits, load_test_with_scores, retained_count)

CANONICAL = ROOT / "results" / "cross_study" / "training_group_error"
DEFAULT_OUTPUT = ROOT / "results" / "reproduction" / "training_group_error"
CRITERIA = ("historical", "uncertainty", "support", "tanimoto", "mahalanobis")
LEVELS = (0.25, 0.50, 0.75, 1.0)
SEED = 20261222
INFERENCE_ATOL = 1e-5


def array_dir(dataset, outer):
    if dataset == "stability_constants":
        return ROOT / "data" / dataset / "processed" / "features" / "rdkit_ds2" / f"fold{outer}"
    return ROOT / "data" / dataset / "processed" / f"fold{outer}"


def load_members(dataset, outer, input_dimension, device):
    import torch
    from uq_remake.models.uq_tabular import HeteroMLP
    import uq_remake.models.uq_tabular as tabular
    from weight_io import load_weight_checkpoint
    checkpoint_root = ROOT / "checkpoints" / dataset / f"fold{outer}"
    members = []
    for member in range(5):
        if dataset == "stability_constants":
            metadata = json.loads((checkpoint_root / f"member_{member}" / "meta.json").read_text())
            tabular.LOG_VAR_CLAMP = tuple(metadata["selected_hps"]["log_var_clamp"])
            model = HeteroMLP(input_dimension, list(metadata["selected_hps"]["mlp_hidden_dims"]), dropout=0.2)
            blob = torch.load(checkpoint_root / f"member_{member}" / "model.pt",
                              map_location=device, weights_only=True)
            model.load_state_dict(blob["state_dict"], strict=True)
            model.to(device).eval()
            members.append((model, int(metadata["seed"]), int(metadata["selected_hps"]["mc_dropout_passes"])))
        else:
            model, checkpoint = load_weight_checkpoint(checkpoint_root / f"member_{member}.pt", device=device)
            tabular.LOG_VAR_CLAMP = tuple(float(value) for value in checkpoint["log_var_clamp"])
            members.append((model, int(checkpoint["seed"]), int(checkpoint["mc_test_passes"])))
    return members


def ensemble_predict(members, features, device):
    from uq_remake.models.uq_tabular import aggregate_members, predict_hetero_mc
    outputs = [predict_hetero_mc(model, features, n_mc=passes, device=device, seed=seed + 11)
               for model, seed, passes in members]
    return aggregate_members(outputs)


def command_predict(args):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Fresh MC-dropout inference requires CUDA; CPU metric evaluation remains available")
    args.output_root.mkdir(parents=True, exist_ok=True)
    prediction_root = args.output_root / "training_predictions"
    prediction_root.mkdir(exist_ok=True)
    checks = []
    started = time.perf_counter()
    for dataset, spec in DATASETS.items():
        cohort = load_cohort(dataset)
        target = cohort[spec["target"]].to_numpy(float)
        splits = load_splits(dataset)
        for outer, fold in enumerate(FOLDS):
            split = splits[fold]
            train_idx = np.asarray(split["train_idx"], int)
            val_idx = np.asarray(split["val_idx"], int)
            test_idx = np.asarray(split["test_idx"], int)
            outer_train = np.concatenate([train_idx, val_idx])
            arrays = np.load(array_dir(dataset, outer) / "arrays.npz")
            X_train = np.vstack([arrays["X_train"], arrays["X_val"]])
            if len(X_train) != len(outer_train):
                raise ValueError(f"{dataset} {fold}: outer-training row mismatch")
            members = load_members(dataset, outer, arrays["X_test"].shape[1], "cuda")
            # The test gate is deliberately evaluated before training predictions.
            test_output = ensemble_predict(members, arrays["X_test"], "cuda")
            reference = pd.read_csv(ROOT / "predictions" / dataset / f"{fold}.csv.gz")
            reference = reference.set_index(spec["index"]).loc[test_idx]
            y_difference = float(np.max(np.abs(test_output["mu"] - reference["y_pred"].to_numpy(float))))
            sigma_difference = float(np.max(np.abs(test_output["sigma_total"] - reference["sigma_total"].to_numpy(float))))
            identity = bool(np.isfinite(y_difference) and y_difference <= INFERENCE_ATOL)
            checks.append({"dataset": dataset, "outer_fold": fold, "n_test_rows": len(test_idx),
                           "n_outer_training_rows": len(outer_train), "max_abs_y_pred_diff": y_difference,
                           "max_abs_sigma_total_diff": sigma_difference,
                           "inference_atol": INFERENCE_ATOL, "identity_ok": identity})
            pd.DataFrame(checks).to_csv(args.output_root / "test_reproduction_check.csv", index=False)
            if not identity:
                raise RuntimeError(f"Outer-test reproduction failed for {dataset} {fold}: {y_difference:.3e}")
            train_output = ensemble_predict(members, X_train, "cuda")
            frame = pd.DataFrame({"dataset": dataset, "outer_fold": fold, "row_index": outer_train,
                "y_true": target[outer_train], "y_pred": train_output["mu"],
                "sigma_total": train_output["sigma_total"],
                "group": cohort.iloc[outer_train][spec["group"]].astype(str).to_numpy(),
                "entity": cohort.iloc[outer_train][spec["entity"]].astype(str).to_numpy()})
            expected_target = np.concatenate([arrays["y_train"], arrays["y_val"]])
            if not np.allclose(frame["y_true"], expected_target, rtol=0, atol=1e-5):
                raise ValueError(f"{dataset} {fold}: training target mismatch")
            frame.to_csv(prediction_root / f"{dataset}_{fold}.csv.gz", index=False)
            print(f"{dataset} {fold}: test max|dy|={y_difference:.2e}; training rows={len(frame)}", flush=True)
            del members
            torch.cuda.empty_cache()
    metadata = {"seconds_total": round(time.perf_counter() - started, 2),
                "inference_atol": INFERENCE_ATOL,
                "max_abs_y_pred_diff_overall": max(row["max_abs_y_pred_diff"] for row in checks),
                "n_folds_verified": len(checks), "all_identity_ok": all(row["identity_ok"] for row in checks)}
    (args.output_root / "predict_run_meta.json").write_text(json.dumps(metadata, indent=2))


def scores_from_predictions(prediction_root):
    frames = []
    for dataset in DATASETS:
        for fold in FOLDS:
            frame = pd.read_csv(prediction_root / f"{dataset}_{fold}.csv.gz")
            rows = []
            for group, sub in frame.groupby("group", sort=True):
                rows.append({"dataset": dataset, "outer_fold": fold, "group": str(group),
                             "n_training_rows": len(sub),
                             "historical_error": float(np.sqrt(np.mean(
                                 (sub["y_true"].to_numpy(float) - sub["y_pred"].to_numpy(float)) ** 2)))})
            frames.append(pd.DataFrame(rows))
    return pd.concat(frames, ignore_index=True)


def rank_scores(dataset, outer, group_scores, test):
    spec = DATASETS[dataset]
    group_column = spec["group"]
    test = test.copy()
    test["_group"] = test[group_column].astype(str)
    training = group_scores.set_index("group")
    training_groups = set(training.index)
    sizes = test.groupby("_group").size()
    all_groups = sorted(sizes.index)
    ge3 = [group for group in all_groups if sizes[group] >= 3]
    common = sorted(group for group in ge3 if group in training_groups)
    excluded = [group for group in ge3 if group not in training_groups]
    if not common:
        raise ValueError(f"{dataset} fold{outer}: empty common population")
    grouped = test.groupby("_group")
    score_maps = {"historical": training["historical_error"],
                  "uncertainty": grouped["sigma_total"].mean(),
                  "support": grouped[spec["support"]].mean(),
                  "tanimoto": grouped["tanimoto_nn_distance"].mean(),
                  "mahalanobis": grouped["mahalanobis_feature_centroid"].mean()}
    squared = (test["y_true"] - test["y_pred"]) ** 2
    rmse = np.sqrt(squared.groupby(test["_group"]).mean())
    rank_values = {criterion: (score_maps[criterion].reindex(common).to_numpy(float)
                               if criterion != "support" else -score_maps[criterion].reindex(common).to_numpy(float))
                   for criterion in CRITERIA}
    for criterion, values in rank_values.items():
        if not np.isfinite(values).all():
            raise ValueError(f"{dataset} fold{outer}: non-finite {criterion} scores")
    table = pd.DataFrame({"group": common, "rmse": rmse.reindex(common).to_numpy(float),
                          **rank_values,
                          "score_uncertainty": score_maps["uncertainty"].reindex(common).to_numpy(float),
                          "score_support": score_maps["support"].reindex(common).to_numpy(float),
                          "score_tanimoto": score_maps["tanimoto"].reindex(common).to_numpy(float),
                          "score_mahalanobis": score_maps["mahalanobis"].reindex(common).to_numpy(float),
                          "historical_error": rank_values["historical"]})
    ties = []
    n = len(common)
    for criterion in CRITERIA:
        ordered = rank_values[criterion][np.lexsort((np.asarray(common), rank_values[criterion]))]
        for level in LEVELS[:-1]:
            keep = retained_count(n, level)
            if keep < n and ordered[keep] == ordered[keep - 1]:
                ties.append(f"{criterion}@{level:g}(n={keep})")
    support_values = training.loc[common, "n_training_rows"].to_numpy(float)
    historical = rank_values["historical"]
    audit = {"dataset": dataset, "outer_fold": f"fold{outer}", "n_test_groups": len(all_groups),
             "n_test_groups_ge3": len(ge3), "n_excluded_no_training_score": len(excluded),
             "n_unseen_test_groups_any_size": sum(group not in training_groups for group in all_groups),
             "n_common_eligible": n, "min_training_support": float(support_values.min()),
             "median_training_support": float(np.median(support_values)),
             "max_training_support": float(support_values.max()),
             "n_zero_historical_error": int(np.sum(historical == 0)),
             "n_zero_historical_error_training_all": int(np.sum(training["historical_error"].to_numpy(float) == 0)),
             "n_distinct_historical_scores": len(np.unique(historical)),
             "any_cutoff_tie": bool(ties), "n_cutoff_ties": len(ties),
             "cutoff_tie_details": "; ".join(ties), "excluded_unseen_groups_ge3": "; ".join(excluded)}
    return table, audit


def observed_retention(table, rng):
    n = len(table)
    names = table["group"].to_numpy()
    rmse = table["rmse"].to_numpy(float)
    rows = []
    for level in LEVELS:
        keep = retained_count(n, level)
        indices = np.arange(n)
        random = [float(np.mean(rmse[rng.choice(indices, size=keep, replace=False)])) for _ in range(500)]
        for criterion in CRITERIA:
            order = np.lexsort((names, table[criterion].to_numpy(float)))
            value = float(np.mean(rmse[order[:keep]]))
            rows.append({"criterion": criterion, "retention": level, "n_eligible": n,
                         "n_retained": keep, "group_rmse": value,
                         "random_rmse": float(np.mean(random)),
                         "criterion_minus_random": value - float(np.mean(random))})
    return pd.DataFrame(rows)


def bootstrap_fold(test, table, dataset, rng, replicates=2000):
    common = table["group"].tolist()
    group_lookup = {group: index for index, group in enumerate(common)}
    names = np.asarray(common)
    spec = DATASETS[dataset]
    entities = sorted(test[spec["entity"]].astype(str).unique())
    entity_lookup = {entity: index for index, entity in enumerate(entities)}
    entity_code = test[spec["entity"]].astype(str).map(entity_lookup).to_numpy(int)
    group_code = test[spec["group"]].astype(str).map(lambda group: group_lookup.get(group, -1)).to_numpy(int)
    common_mask = group_code >= 0
    squared = (test["y_true"].to_numpy(float) - test["y_pred"].to_numpy(float)) ** 2
    scores = {criterion: table[criterion].to_numpy(float) for criterion in CRITERIA}
    samples = {key: np.full(replicates, np.nan) for key in (*CRITERIA, "random")}
    for replicate in range(replicates):
        sampled = rng.integers(0, len(entities), size=len(entities))
        weights = np.bincount(sampled, minlength=len(entities)).astype(float)
        row_weights = weights[entity_code]
        sizes = np.bincount(group_code[common_mask], weights=row_weights[common_mask], minlength=len(common))
        sums = np.bincount(group_code[common_mask], weights=row_weights[common_mask] * squared[common_mask],
                           minlength=len(common))
        eligible = np.flatnonzero(sizes >= 3)
        if len(eligible) < 2:
            continue
        rmse = np.sqrt(sums / np.maximum(sizes, 1e-12))
        keep = max(1, int(math.floor(0.5 * len(eligible))))
        samples["random"][replicate] = float(np.mean(rmse[rng.permutation(eligible)[:keep]]))
        for criterion in CRITERIA:
            order = eligible[np.lexsort((names[eligible], scores[criterion][eligible]))]
            samples[criterion][replicate] = float(np.mean(rmse[order[:keep]]))
    if not np.isfinite(np.concatenate(list(samples.values()))).all():
        raise ValueError("Invalid bootstrap replicate")
    return samples


def availability(scores, test_by_key):
    rows = []
    for dataset in DATASETS:
        counts = {key: 0 for key in ("test_group_folds", "historical_available_all_groups",
                  "historical_unavailable_all_groups", "uncertainty_available_all_groups",
                  "ge3_test_group_folds", "historical_available_ge3_groups",
                  "historical_unavailable_ge3_groups", "uncertainty_available_ge3_groups")}
        for fold in FOLDS:
            test = test_by_key[(dataset, fold)]
            groups = test.groupby(DATASETS[dataset]["group"]).size()
            training = set(scores[(scores["dataset"] == dataset) & (scores["outer_fold"] == fold)]["group"])
            counts["test_group_folds"] += len(groups)
            counts["historical_available_all_groups"] += sum(group in training for group in groups.index)
            counts["historical_unavailable_all_groups"] += sum(group not in training for group in groups.index)
            counts["uncertainty_available_all_groups"] += len(groups)
            ge3 = groups[groups >= 3]
            counts["ge3_test_group_folds"] += len(ge3)
            counts["historical_available_ge3_groups"] += sum(group in training for group in ge3.index)
            counts["historical_unavailable_ge3_groups"] += sum(group not in training for group in ge3.index)
            counts["uncertainty_available_ge3_groups"] += len(ge3)
        rows.append({"dataset": dataset, **counts,
            "historical_availability_all_groups_pct": 100 * counts["historical_available_all_groups"] / counts["test_group_folds"],
            "uncertainty_availability_all_groups_pct": 100.0,
            "historical_availability_ge3_groups_pct": 100 * counts["historical_available_ge3_groups"] / counts["ge3_test_group_folds"],
            "uncertainty_availability_ge3_groups_pct": 100.0})
    columns = ["dataset", "test_group_folds", "historical_available_all_groups", "historical_unavailable_all_groups",
               "historical_availability_all_groups_pct", "uncertainty_available_all_groups",
               "uncertainty_availability_all_groups_pct", "ge3_test_group_folds", "historical_available_ge3_groups",
               "historical_unavailable_ge3_groups", "historical_availability_ge3_groups_pct",
               "uncertainty_available_ge3_groups", "uncertainty_availability_ge3_groups_pct"]
    return pd.DataFrame(rows)[columns]


def command_evaluate(args):
    args.output_root.mkdir(parents=True, exist_ok=True)
    if args.training_predictions_root:
        scores = scores_from_predictions(args.training_predictions_root)
    else:
        scores = pd.read_csv(args.scores)
    scores.to_csv(args.output_root / "training_group_scores.csv.gz", index=False)
    test_by_key, tables, audits, retention_frames = {}, {}, [], []
    observed_rng, bootstrap_rng = np.random.default_rng(SEED), np.random.default_rng(SEED)
    for dataset in DATASETS:
        for outer, fold in enumerate(FOLDS):
            test = load_test_with_scores(dataset, outer)
            group_scores = scores[(scores["dataset"] == dataset) & (scores["outer_fold"] == fold)].copy()
            table, audit = rank_scores(dataset, outer, group_scores, test)
            test_by_key[(dataset, fold)] = test
            tables[(dataset, fold)] = table
            audits.append(audit)
            observed = observed_retention(table, observed_rng)
            observed.insert(0, "outer_fold", fold)
            observed.insert(0, "dataset", dataset)
            retention_frames.append(observed)
    retention = pd.concat(retention_frames, ignore_index=True)
    by_rows = []
    for (dataset, fold), table in tables.items():
        half = retention[(retention["dataset"] == dataset) & (retention["outer_fold"] == fold)
                         & (retention["retention"] == 0.5)]
        row = {"dataset": dataset, "outer_fold": fold, "n_eligible": len(table),
               "n_retained": int(half["n_retained"].iloc[0])}
        for criterion in CRITERIA:
            values = half[half["criterion"] == criterion].iloc[0]
            row[f"{criterion}_rmse"] = float(values["group_rmse"])
            row[f"{criterion}_minus_random"] = float(values["criterion_minus_random"])
        row["random_rmse"] = float(half["random_rmse"].iloc[0])
        row["historical_minus_uncertainty"] = row["historical_rmse"] - row["uncertainty_rmse"]
        by_rows.append(row)
    by_fold = pd.DataFrame(by_rows)
    summary_rows = []
    for dataset in DATASETS:
        subset = by_fold[by_fold["dataset"] == dataset]
        for criterion in CRITERIA:
            summary_rows.append({"dataset": dataset, "criterion": criterion, "retention": 0.5, "n_folds": 5,
                "group_rmse_mean": float(subset[f"{criterion}_rmse"].mean()),
                "group_rmse_sd": float(subset[f"{criterion}_rmse"].std(ddof=1)),
                "random_rmse_mean": float(subset["random_rmse"].mean()),
                "random_rmse_sd": float(subset["random_rmse"].std(ddof=1)),
                "criterion_minus_random_mean": float(subset[f"{criterion}_minus_random"].mean()),
                "criterion_minus_random_sd": float(subset[f"{criterion}_minus_random"].std(ddof=1))})
    summary = pd.DataFrame(summary_rows)
    bootstrap_rows = []
    for dataset in DATASETS:
        samples = {key: [] for key in (*CRITERIA, "random")}
        for fold in FOLDS:
            values = bootstrap_fold(test_by_key[(dataset, fold)], tables[(dataset, fold)], dataset, bootstrap_rng)
            for key in samples:
                samples[key].append(values[key])
        samples = {key: np.column_stack(value) for key, value in samples.items()}
        subset = by_fold[by_fold["dataset"] == dataset]
        random_mean = samples["random"].mean(axis=1)
        for criterion in CRITERIA:
            difference = samples[criterion].mean(axis=1) - random_mean
            bootstrap_rows.append(bootstrap_row(dataset, f"{criterion}_minus_random",
                float(subset[f"{criterion}_minus_random"].mean()), difference))
        difference = samples["historical"].mean(axis=1) - samples["uncertainty"].mean(axis=1)
        bootstrap_rows.append(bootstrap_row(dataset, "historical_minus_uncertainty",
            float(subset["historical_minus_uncertainty"].mean()), difference))
    outputs = {"training_group_score_availability.csv": availability(scores, test_by_key),
               "training_group_population_audit.csv": pd.DataFrame(audits),
               "training_group_retention.csv": retention,
               "training_group_observed_by_fold.csv": by_fold,
               "training_group_summary.csv": summary,
               "training_group_bootstrap.csv": pd.DataFrame(bootstrap_rows)}
    for name, frame in outputs.items():
        frame.to_csv(args.output_root / name, index=False)
    if not args.no_compare:
        keys = {"training_group_scores.csv.gz": ["dataset", "outer_fold", "group"],
                "training_group_score_availability.csv": ["dataset"],
                "training_group_population_audit.csv": ["dataset", "outer_fold"],
                "training_group_retention.csv": ["dataset", "outer_fold", "criterion", "retention"],
                "training_group_observed_by_fold.csv": ["dataset", "outer_fold"],
                "training_group_summary.csv": ["dataset", "criterion"],
                "training_group_bootstrap.csv": ["dataset", "contrast"]}
        outputs = {"training_group_scores.csv.gz": scores, **outputs}
        differences = {name: assert_frame_close(frame, pd.read_csv(args.compare_root / name), keys[name])
                       for name, frame in outputs.items()}
        print(json.dumps({"status": "passed", "route": "packaged training-group scores" if not args.training_predictions_root else "fresh training predictions",
                          "max_absolute_difference": differences}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--compare-root", type=Path, default=CANONICAL)
    parser.add_argument("--no-compare", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    predict = sub.add_parser("predict", help="optional CUDA checkpoint inference")
    predict.set_defaults(func=command_predict)
    evaluate = sub.add_parser("evaluate", help="CPU evaluation from packaged or fresh group scores")
    evaluate.add_argument("--scores", type=Path, default=CANONICAL / "training_group_scores.csv.gz")
    evaluate.add_argument("--training-predictions-root", type=Path)
    evaluate.set_defaults(func=command_evaluate)
    run_all = sub.add_parser("run-all", help="CUDA inference followed by evaluation")
    run_all.set_defaults(func=lambda args: (command_predict(args), command_evaluate(args)))
    args = parser.parse_args()
    if args.command == "run-all":
        args.training_predictions_root = args.output_root / "training_predictions"
        args.scores = CANONICAL / "training_group_scores.csv.gz"
    args.func(args)


if __name__ == "__main__":
    main()
