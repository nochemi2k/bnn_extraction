"""Refit the 25 fixed fold-local models; this route is optional and computationally costly.

Outputs are separated from canonical predictions/results. No model or hyperparameter
search is performed. Use --outer 0 ... --outer 4 for one fold, or --outer -1 for all.
"""
from __future__ import annotations

import torch

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import norm

from common import (
    BASE_SEED, CANDIDATE, DEFAULT_CHECKPOINTS, DEFAULT_OUTPUT, DROPOUT,
    ENSEMBLE_SIZE, FOLDS, HIDDEN_DIMS, MC_PASSES, MC_VALIDATION_PASSES,
    MODEL_OFFSET, load_cohort, load_preprocessor, load_schema, load_splits,
)
from features import build_feature_matrix


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def validate_preprocessor(rebuilt: dict, packaged: dict, fold: str) -> None:
    for key in ("scaler_mean", "scaler_scale"):
        if not np.allclose(rebuilt[key], packaged[key], rtol=0, atol=1e-10):
            raise ValueError(f"{fold}: reconstructed {key} differs from packaged preprocessing")


def train_fold(outer: int, *, ds2: pd.DataFrame, splits: dict, output: Path,
               checkpoints: Path, device: str) -> list[dict]:
    import uq_remake.models.uq_tabular as tabular
    import uq_remake.training.protocol as protocol
    from uq_remake.data.rdkit_features import fit_fold_preprocessor, transform_with_preprocessor

    fold = FOLDS[outer]
    schema = load_schema(fold)
    selected_names = list(schema["selected_names"])
    matrix, columns = build_feature_matrix(ds2, selected_names)
    if columns != list(schema["feature_columns"]):
        raise ValueError(f"{fold}: reconstructed feature columns differ")
    split = splits[fold]
    train_idx = np.asarray(split["train_idx"], dtype=int)
    validation_idx = np.asarray(split["val_idx"], dtype=int)
    test_idx = np.asarray(split["test_idx"], dtype=int)
    preprocessor = fit_fold_preprocessor(matrix[train_idx])
    validate_preprocessor(preprocessor, load_preprocessor(fold), fold)
    x_train = transform_with_preprocessor(matrix[train_idx], preprocessor).astype(np.float32)
    x_validation = transform_with_preprocessor(matrix[validation_idx], preprocessor).astype(np.float32)
    x_test = transform_with_preprocessor(matrix[test_idx], preprocessor).astype(np.float32)
    target = ds2["selectivity_logK"].to_numpy(dtype=float)

    grid, shared = protocol.load_active_grid_cfg(), protocol.load_shared_cfg()
    if (grid["mc_dropout_passes"] != MC_PASSES
            or grid["mc_validation_passes"] != MC_VALIDATION_PASSES
            or grid["base_seed"] != BASE_SEED):
        raise ValueError("Active uncertainty/seed configuration differs from the fixed protocol")
    tabular.LOG_VAR_CLAMP = tuple(grid["log_var_clamp"])
    outputs, seeds, member_records = [], [], []
    for member in range(ENSEMBLE_SIZE):
        seed = protocol.model_seed(outer, member, MODEL_OFFSET, BASE_SEED, dataset="DS2")
        inference_seed = seed + 11
        seeds.append(seed)
        protocol.seed_everything(seed)
        started = time.perf_counter()
        model, train_meta = tabular.train_hetero_mlp(
            x_train, target[train_idx], x_validation, target[validation_idx], shared,
            device=device, seed=seed, n_mc_val=MC_VALIDATION_PASSES,
        )
        train_seconds = time.perf_counter() - started
        started = time.perf_counter()
        member_output = tabular.predict_hetero_mc(
            model, x_test, n_mc=MC_PASSES, device=device, seed=inference_seed,
        )
        inference_seconds = time.perf_counter() - started
        arrays = {key: np.asarray(value) for key, value in member_output.items()
                  if isinstance(value, np.ndarray)}
        outputs.append(arrays)
        member_dir = checkpoints / fold / f"member_{member}"
        member_dir.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "seed": seed, "in_dim": int(x_train.shape[1]), "hidden_dims": HIDDEN_DIMS,
            "dropout": DROPOUT, "candidate": CANDIDATE,
            "schema_hash": schema["schema_hash"], "log_var_clamp": list(grid["log_var_clamp"]),
        }, member_dir / "model.pt")
        np.savez_compressed(member_dir / "test_pred.npz", **arrays)
        record = {
            "outer_fold": fold, "member": member, "seed": seed,
            "inference_seed": inference_seed, "selected_rdkit_n": len(selected_names),
            "input_dim": int(x_train.shape[1]), "train_seconds": train_seconds,
            "inference_seconds": inference_seconds, "best_epoch": train_meta.get("best_epoch"),
            "epochs": train_meta.get("epochs"), "best_val": train_meta.get("best_val"),
            "checkpoint_rule": train_meta.get("checkpoint_rule"),
            "schema_hash": schema["schema_hash"],
        }
        save_json(member_dir / "meta.json", {**record, "train_meta": train_meta})
        member_records.append(record)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    aggregate = tabular.aggregate_members(outputs)
    z90 = float(norm.ppf(0.95))
    uncertainty = dict(aggregate)
    uncertainty.update({
        "interval_method": "normal_moment", "n_posterior_samples": MC_PASSES,
        "lower_90": aggregate["mu"] - z90 * aggregate["sigma_total"],
        "upper_90": aggregate["mu"] + z90 * aggregate["sigma_total"],
        "prediction_seed": ",".join(map(str, seeds)),
    })
    subset = ds2.iloc[test_idx]
    extra = protocol.extra_meta_frame(ds2, "DS2", test_idx)
    frame = protocol.prediction_frame(
        dataset="DS2", fold=fold, model_id=CANDIDATE, member_id=-1,
        table_idx=test_idx, record_ids=extra["pair_id"].to_numpy(),
        y_true=subset["selectivity_logK"].to_numpy(float), y_pred=aggregate["mu"], extra=extra,
        prediction_type="ensemble_mean", uncertainty_status="valid",
        uncertainty_method=str(aggregate.get("uncertainty_method", "hetero_mc_dropout")),
        uq=uncertainty, interval_method="normal_moment",
        artifact_meta={
            "n_posterior_samples": MC_PASSES,
            "checkpoint_id": f"{CANDIDATE}/{fold}/fold_local_descriptor_schema",
            "feature_schema_hash": schema["schema_hash"],
            "preprocessing_schema_hash": protocol.PREPROCESSING_SCHEMA_HASH,
        },
    )
    for key in ("var_aleatoric", "var_epistemic_within", "var_epistemic_between",
                "var_epistemic_total", "var_epistemic", "var_total",
                "sigma_aleatoric", "sigma_epistemic_total"):
        frame[key] = np.asarray(aggregate[key], dtype=float)
    frame["outer_fold"] = fold
    frame["candidate"] = CANDIDATE
    frame["final_fit"] = "fold_local_descriptor_schema"
    frame["inner_fold"] = -1
    frame["metal_element_pair"] = subset["metal_element_pair"].astype(str).to_numpy()
    prediction_dir = output / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(prediction_dir / f"{fold}.csv.gz", index=False, compression="gzip")
    return member_records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outer", type=int, choices=[-1, 0, 1, 2, 3, 4], default=-1)
    parser.add_argument("--device", default=None, help="torch device; default: CUDA when available")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoints", type=Path, default=DEFAULT_CHECKPOINTS)
    args = parser.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ds2, splits = load_cohort(), load_splits()
    records = []
    for outer in ([args.outer] if args.outer >= 0 else list(range(5))):
        print(f"Fitting {FOLDS[outer]}: five members on {device}", flush=True)
        records.extend(train_fold(outer, ds2=ds2, splits=splits, output=args.output,
                                  checkpoints=args.checkpoints, device=device))
    args.output.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output / f"member_train_metrics_outer{args.outer}.csv"
    pd.DataFrame(records).to_csv(metrics_path, index=False)
    print(f"Wrote {len(records)} member fits and predictions under {args.output}")


if __name__ == "__main__":
    main()
