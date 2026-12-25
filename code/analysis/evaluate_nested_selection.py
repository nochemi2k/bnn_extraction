"""Reproduce eleven-candidate nested selection for stability constants.

The default ``select`` route uses packaged metric records and needs no model
training. ``inner`` and non-reuse ``outer-fit`` routes are optional computationally
expensive refits. All generated files go to ``results/reproduction`` by default.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from applicability_common import read_json_gz

CANONICAL = ROOT / "results" / "stability_constants" / "nested_selection"
DEFAULT_OUTPUT = ROOT / "results" / "reproduction" / "nested_selection"
CONFIG_PATH = ROOT / "configs" / "nested_selection_full11.json"
Z90 = 1.6448536269514722
FIXED_CANDIDATE = "DS2_RDKIT_MLPENS5_HETERO"


def config(path: Path = CONFIG_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def candidates(cfg: dict) -> list[str]:
    return [row["id"] for row in cfg["candidates"]]


def candidate_spec(cfg: dict, candidate: str) -> dict:
    return next(row for row in cfg["candidates"] if row["id"] == candidate)


def nested_seed(cfg: dict, outer: int, inner: int, member: int, offset: int) -> int:
    return int(cfg["seeds"]["base"] + cfg["seeds"]["dataset_offset"]
               + outer * 1000 + inner * 100 + member * 10 + offset)


def objectives(row: dict) -> tuple[float, float, float]:
    def finite(value, fallback=9e9):
        value = float(value)
        return value if math.isfinite(value) else fallback
    return (finite(row["pair_rmse"]),
            abs(finite(row["picp90"]) - 0.90), finite(row["ace"]))


def dominates(left, right) -> bool:
    return all(x <= y for x, y in zip(left, right)) and any(x < y for x, y in zip(left, right))


def pareto_front(rows: list[dict]) -> list[dict]:
    values = [objectives(row) for row in rows]
    return [row for i, row in enumerate(rows)
            if not any(dominates(other, values[i]) for j, other in enumerate(values) if i != j)]


def sort_key(row: dict, front: list[dict], cfg: dict):
    values = [objectives(item) for item in front]
    low = [min(value[k] for value in values) for k in range(3)]
    high = [max(value[k] for value in values) for k in range(3)]
    current = objectives(row)
    normalized = [0.0 if high[k] - low[k] <= 0 else (current[k] - low[k]) / (high[k] - low[k])
                  for k in range(3)]
    distance = math.sqrt(sum(value ** 2 for value in normalized))
    sign, r2 = float(row["pair_sign_accuracy"]), float(row["pair_mop_r2"])
    simplicity = candidate_spec(cfg, row["candidate"])["operational_simplicity"]
    return (distance if math.isfinite(distance) else 9e9,
            -sign if math.isfinite(sign) else 9e9,
            -r2 if math.isfinite(r2) else 9e9, simplicity)


def fold_means(inner: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    for (outer, candidate), group in inner.groupby(["outer_fold", "candidate"]):
        means = group.mean(numeric_only=True)
        rows.append({
            "candidate": candidate, "outer_fold": outer, "n_inner_folds": int(len(group)),
            "pair_rmse": float(means["pair_rmse"]),
            "pair_sign_accuracy": float(means["pair_sign_accuracy"]),
            "pair_mop_r2": float(means["pair_mop_r2"]),
            "n_pairs_retained": float(means["n_pairs_retained"]),
            "row_rmse": float(means["row_rmse"]), "row_mae": float(means["row_mae"]),
            "picp90": float(means["picp90"]), "ace": float(means["ace"]),
            "mean_width90": float(means["mean_width90"]),
            "median_width90": float(means["median_width90"]),
            "complete_native_uq": bool(group["complete_native_uq"].all()),
            **({"all_nig_valid": bool(group["all_nig_valid"].all())}
               if "all_nig_valid" in group else {}),
        })
    return pd.DataFrame(rows)


def select_metrics(inner: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    expected = candidates(cfg)
    summary = fold_means(inner, cfg)
    selections, details = [], []
    for outer in [f"fold{i}" for i in range(5)]:
        current = summary[summary["outer_fold"] == outer].set_index("candidate").loc[expected].reset_index()
        records = current.to_dict("records")
        per_fold_valid = {}
        for candidate, group in inner[inner["outer_fold"] == outer].groupby("candidate"):
            per_fold_valid[candidate] = [bool(np.isfinite(row["picp90"]) and np.isfinite(row["ace"]))
                                         for _, row in group.sort_values("inner_fold").iterrows()]
        eligible_by_id = {}
        for row in records:
            uq_ok = bool(row["complete_native_uq"]) and bool(row.get("all_nig_valid", True))
            eligible_by_id[row["candidate"]] = bool(
                0.85 <= row["picp90"] <= 0.95 and row["ace"] <= 0.10 and uq_ok)
        eligible = [row for row in records if eligible_by_id[row["candidate"]]]
        pool = eligible
        fallback = False
        if not pool:
            pool = [row for row in records if row["complete_native_uq"]]
            fallback = True
        if not pool:
            raise ValueError(f"{outer}: no candidate has complete native uncertainty")
        front = pareto_front(pool)
        ranked = sorted(front, key=lambda row: sort_key(row, front, cfg))
        winner = ranked[0]["candidate"]
        front_ids = {row["candidate"] for row in front}
        for row in records:
            is_front = row["candidate"] in front_ids
            details.append({
                "outer_fold": outer, "candidate": row["candidate"],
                **{key: row[key] for key in (
                    "pair_rmse", "pair_sign_accuracy", "pair_mop_r2", "row_rmse", "row_mae",
                    "picp90", "ace", "mean_width90", "median_width90", "complete_native_uq")},
                "n_valid_calibration_folds": int(sum(per_fold_valid[row["candidate"]])),
                "eligible": eligible_by_id[row["candidate"]],
                "in_selection_pool": bool(row in pool), "pareto_member": is_front,
                "pareto_distance": math.sqrt(sum(value ** 2 for value in [
                    0.0 if max(objectives(item)[k] for item in front) - min(objectives(item)[k] for item in front) <= 0
                    else (objectives(row)[k] - min(objectives(item)[k] for item in front)) /
                    (max(objectives(item)[k] for item in front) - min(objectives(item)[k] for item in front))
                    for k in range(3)])) if is_front else float("nan"),
                "minmax_rank": sort_key(row, front, cfg) if is_front else None,
                "used_fallback": fallback, "selected": row["candidate"] == winner,
            })
        selections.append({
            "outer_fold": outer, "selected_candidate_11pool": winner,
            "previous_selected_candidate": FIXED_CANDIDATE,
            "selection_changed": bool(winner != FIXED_CANDIDATE),
            "used_fallback": fallback, "n_eligible_of_11": len(eligible),
        })
    ordered = summary.set_index("candidate").loc[expected].reset_index()
    return ordered, pd.DataFrame(details), pd.DataFrame(selections)


def read_inner_for_selection(input_root: Path, output_root: Path) -> pd.DataFrame:
    generated = sorted(output_root.glob("inner_metrics_outer*.csv"))
    if generated:
        frames = [pd.read_csv(path) for path in generated]
        outer = {int(path.stem.replace("inner_metrics_outer", "")) for path in generated}
        canonical_path = input_root / "inner_metrics.csv"
        if canonical_path.exists() and outer != set(range(5)):
            canonical = pd.read_csv(canonical_path)
            frames.append(canonical[~canonical["outer_fold"].isin([f"fold{i}" for i in outer])])
        return pd.concat(frames, ignore_index=True)
    path = input_root / "inner_metrics.csv"
    if not path.exists():
        raise FileNotFoundError(f"No generated or packaged inner metrics found: {path}")
    return pd.read_csv(path)


def command_select(args) -> None:
    cfg = config(args.config)
    inner = read_inner_for_selection(args.input_root, args.output_root)
    if len(inner) != 165 or not inner.groupby(["outer_fold", "candidate"]).size().eq(3).all():
        raise ValueError("Expected 11 candidates x 3 inner folds x 5 outer folds")
    means, details, selection = select_metrics(inner, cfg)
    args.output_root.mkdir(parents=True, exist_ok=True)
    means.to_csv(args.output_root / "inner_metrics_fold_means.csv", index=False)
    details.to_csv(args.output_root / "selection_details.csv", index=False)
    selection.to_csv(args.output_root / "selection_by_outer_fold.csv", index=False)
    print(selection.to_string(index=False))


def row_metrics(frame: pd.DataFrame) -> dict:
    from uq_remake.metrics.uq_metrics import adaptive_calibration_error, interval_coverage
    y = frame["y_true"].to_numpy(float)
    pred = frame["y_pred"].to_numpy(float)
    sigma = frame["sigma_total"].to_numpy(float)
    error = y - pred
    return {
        "n_rows": len(frame), "row_rmse": float(np.sqrt(np.mean(error ** 2))),
        "row_mae": float(np.mean(np.abs(error))), "row_bias": float(np.mean(error)),
        "picp90": interval_coverage(y, pred, sigma, 0.90),
        "ace": adaptive_calibration_error(y, pred, sigma),
        "mean_width90": float(np.mean(2 * Z90 * sigma)),
        "median_width90": float(np.median(2 * Z90 * sigma)),
        "complete_native_uq": bool(np.isfinite(sigma).all() and (sigma > 0).all()),
    }


def pair_metrics(frame: pd.DataFrame) -> dict:
    sizes = frame.groupby("metal_species_pair").size()
    keep = sizes[sizes >= 3].index
    retained = frame[frame["metal_species_pair"].isin(keep)]
    rmses, signs, r2s = [], [], []
    for _, group in retained.groupby("metal_species_pair"):
        y = group["y_true"].to_numpy(float)
        pred = group["y_pred"].to_numpy(float)
        rmses.append(float(np.sqrt(np.mean((y - pred) ** 2))))
        signs.append(float(np.mean(np.sign(y) == np.sign(pred))))
        total = float(np.sum((y - y.mean()) ** 2))
        r2s.append(float("nan") if total <= 1e-18 else float(1 - np.sum((y - pred) ** 2) / total))
    finite_r2 = [value for value in r2s if math.isfinite(value)]
    return {
        "n_pairs_total": int(frame["metal_species_pair"].nunique()),
        "n_pairs_retained": len(keep),
        "pair_rmse": float(np.mean(rmses)) if rmses else float("nan"),
        "pair_sign_accuracy": float(np.mean(signs)) if signs else float("nan"),
        "pair_mop_r2": float(np.mean(finite_r2)) if finite_r2 else float("nan"),
    }


def load_training_stack():
    import torch
    from uq_remake.data.build_ds2 import build_ds2_rdkit_matrix
    from uq_remake.data.rdkit_features import fit_fold_preprocessor, transform_with_preprocessor
    from uq_remake.models.sngp import predict_sngp, train_sngp
    from uq_remake.models.gpr import predict_sparse_gpr, train_sparse_gpr
    from uq_remake.models.variational_bnn import predict_variational_bnn, train_variational_bnn
    import uq_remake.models.uq_tabular as tabular
    from uq_remake.training.protocol import load_active_grid_cfg, load_shared_cfg, model_seed, seed_everything
    return locals()


def early_stopping_partition(ds2, inner_train, outer, inner):
    from sklearn.model_selection import GroupShuffleSplit
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=424200 + outer * 10 + inner)
    fit, stopping = next(splitter.split(np.zeros(len(inner_train)),
                                        groups=ds2["ligand_smiles"].astype(str).to_numpy()[inner_train]))
    return inner_train[fit], inner_train[stopping]


@contextmanager
def chemprop_checkpoint_compatibility():
    """Limit the legacy Chemprop loader workaround to Chemprop-owned calls."""
    import torch
    original = torch.load
    def compatible(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)
    torch.load = compatible
    try:
        yield
    finally:
        torch.load = original


def fit_predict_candidate(candidate, cfg, stack, ds2, fit_idx, es_idx, query_idx,
                          X, outer, inner, work_root, final=False):
    torch = stack["torch"]
    tabular = stack["tabular"]
    grid = stack["load_active_grid_cfg"]()
    shared = stack["load_shared_cfg"]()
    tabular.LOG_VAR_CLAMP = tuple(grid["log_var_clamp"])
    spec = candidate_spec(cfg, candidate)
    kind, offset, members_n = spec["kind"], spec["model_offset"], spec["ensemble_size"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prep = stack["fit_fold_preprocessor"](X[fit_idx])
    transform = lambda idx: stack["transform_with_preprocessor"](X[idx], prep).astype(np.float32)
    Xfit, Xes, Xquery = transform(fit_idx), transform(es_idx), transform(query_idx)
    y = ds2["selectivity_logK"].to_numpy(float)
    yfit, yes = y[fit_idx], y[es_idx]
    seed_for = lambda member: (stack["model_seed"](outer, member, offset, grid["base_seed"], dataset="DS2")
                               if final else nested_seed(cfg, outer, inner, member, offset))
    outputs, metadata = [], {"seeds": [], "lambda_reg": None, "train_meta": []}
    local = dict(shared)
    for key in ("sngp_num_features", "sngp_lengthscale", "sngp_ridge", "gpr_n_inducing",
                "gpr_sparse_epochs", "gpr_sparse_patience", "gpr_sparse_batch_size", "gpr_jitter"):
        if key in grid:
            local[key] = grid[key]
    if kind == "DMPNN_EVID":
        from uq_remake.data.build_ds2 import chemprop_ds2_feature_frame, write_chemprop_ds2_csvs
        from uq_remake.models.chemprop_dmpnn import predict_dmpnn_evidential_uq, train_dmpnn_point
        seed = seed_for(0)
        work = work_root / "chemprop" / f"outer{outer}_inner{inner}" / candidate
        work.mkdir(parents=True, exist_ok=True)
        medians = chemprop_ds2_feature_frame(ds2.iloc[fit_idx]).apply(pd.to_numeric, errors="coerce").median(numeric_only=True)
        paths = {}
        for name, idx in (("train", fit_idx), ("val", es_idx), ("test", query_idx)):
            data_path, feature_path = work / f"{name}.csv", work / f"{name}_features.csv"
            write_chemprop_ds2_csvs(ds2, list(map(int, idx)), data_path, feature_path, train_feature_medians=medians)
            paths[name] = (data_path, feature_path)
        compat = work / "loader_compat"
        compat.mkdir(exist_ok=True)
        (compat / "sitecustomize.py").write_text(
            "import torch\n_original=torch.load\ndef _load(*a,**k):\n k.setdefault('weights_only',False)\n return _original(*a,**k)\ntorch.load=_load\n",
            encoding="utf-8")
        previous = os.environ.get("PYTHONPATH", "")
        os.environ["PYTHONPATH"] = str(compat) + (os.pathsep + previous if previous else "")
        try:
            train_meta = train_dmpnn_point(
                *paths["train"], val_data=paths["val"][0], val_features=paths["val"][1],
                save_dir=work / "ckpt", seed=seed,
                extra_args=["--loss_function", "evidential", "--evidential_regularization",
                            repr(float(grid["chemprop_evidential_regularization"]))])
        finally:
            os.environ["PYTHONPATH"] = previous
        with chemprop_checkpoint_compatibility():
            aggregate = predict_dmpnn_evidential_uq(*paths["test"], checkpoint_dir=work / "ckpt",
                                                    n_expected=len(query_idx))
        metadata.update({"seeds": [seed], "lambda_reg": float(grid["chemprop_evidential_regularization"]),
                         "train_meta": [train_meta], "all_nig_valid": aggregate["n_invalid_nig"] == 0})
        return aggregate, metadata
    if kind == "EVID":
        seed = seed_for(0)
        stack["seed_everything"](seed)
        model, meta, lam = tabular.select_evidential_lambda(
            Xfit, yfit, Xes, yes, shared, grid=list(grid["evidential_lambda_grid"]), device=device, seed=seed)
        models = [(model, seed)]
        metadata["lambda_reg"] = float(lam)
        metadata["seeds"].append(seed)
        metadata["train_meta"].append(meta)
        start = 1
    else:
        models, start = [], 0
    for member in range(start, members_n):
        seed = seed_for(member)
        stack["seed_everything"](seed)
        if kind == "HETERO":
            model, meta = tabular.train_hetero_mlp(Xfit, yfit, Xes, yes, shared, device=device, seed=seed,
                                                   n_mc_val=int(grid["mc_validation_passes"]))
        elif kind == "MCDROPOUT":
            model, meta = tabular.train_mcdropout_mlp(Xfit, yfit, Xes, yes, shared, device=device, seed=seed,
                                                      n_mc_val=int(grid["mc_validation_passes"]))
        elif kind == "EVID":
            model, meta = tabular.train_evid_mlp(Xfit, yfit, Xes, yes, shared, device=device, seed=seed,
                                                 lambda_reg=float(metadata["lambda_reg"]))
        elif kind == "SNGP":
            model, meta = stack["train_sngp"](Xfit, yfit, Xes, yes, local, device=device, seed=seed)
        elif kind == "GPR_SPARSE":
            model, meta, target_scaler = stack["train_sparse_gpr"](Xfit, yfit, Xes, yes, local, device=device, seed=seed)
        elif kind == "BAYES_FULL":
            model, meta = stack["train_variational_bnn"](Xfit, yfit, Xes, yes, shared, device=device, seed=seed,
                n_samples_val=int(grid["bayes_posterior_samples"]), beta_kl=float(grid["beta_KL"]))
        else:
            raise KeyError(kind)
        models.append((model, seed) if kind != "GPR_SPARSE" else ((model, target_scaler), seed))
        metadata["seeds"].append(seed)
        metadata["train_meta"].append(meta)
    for model, seed in models:
        if kind == "HETERO":
            out = tabular.predict_hetero_mc(model, Xquery, n_mc=int(grid["mc_dropout_passes"]), device=device, seed=seed + 11)
        elif kind == "MCDROPOUT":
            out = tabular.predict_mcdropout_mc(model, Xquery, n_mc=int(grid["mc_dropout_passes"]), device=device, seed=seed + 11)
        elif kind == "EVID":
            out = tabular.predict_evid(model, Xquery, device=device)
        elif kind == "SNGP":
            out = stack["predict_sngp"](model, Xquery, device=device, single_model=members_n == 1)
        elif kind == "GPR_SPARSE":
            out = stack["predict_sparse_gpr"](model[0], model[1], Xquery, device=device)
        elif kind == "BAYES_FULL":
            out = stack["predict_variational_bnn"](model, Xquery, n_samples=int(grid["bayes_posterior_samples"]),
                                                   device=device, seed=seed + 11, single_model=True)
        outputs.append(out)
    aggregate = tabular.aggregate_members(outputs) if members_n > 1 else dict(outputs[0])
    if members_n == 1 and "var_epistemic_within" not in aggregate:
        epistemic = np.asarray(aggregate["var_epistemic"], dtype=float)
        aggregate.update({"var_epistemic_within": epistemic,
                          "var_epistemic_between": np.zeros_like(epistemic),
                          "var_epistemic_total": epistemic})
    if kind == "EVID":
        metadata["all_nig_valid"] = all(bool(np.asarray(out["nig_valid"]).all()) for out in outputs)
    return aggregate, metadata


def prediction_frame(ds2, idx, aggregate, candidate, outer, inner):
    sub = ds2.iloc[idx].reset_index(drop=True)
    return pd.DataFrame({
        "table_idx": idx, "pair_id": sub["pair_id"].astype(str),
        "ligand_smiles": sub["ligand_smiles"].astype(str),
        "metal_species_pair": sub["metal_species_pair"].astype(str),
        "metal_element_pair": sub["metal_element_pair"].astype(str),
        "is_ree_pair": sub["is_ree_pair"].astype(bool), "outer_fold": f"fold{outer}",
        "inner_fold": inner, "candidate": candidate,
        "y_true": sub["selectivity_logK"].to_numpy(float), "y_pred": aggregate["mu"],
        **{key: aggregate[key] for key in ("var_aleatoric", "var_epistemic_within",
            "var_epistemic_between", "var_epistemic_total", "var_total", "sigma_total")},
    })


def command_inner(args) -> None:
    cfg = config(args.config)
    stack = load_training_stack()
    ds2 = pd.read_csv(ROOT / "data" / "stability_constants" / "processed" / "ds2.csv")
    indices = read_json_gz(args.input_root / "inner_fold_indices.json.gz")["folds"][f"fold{args.outer}"]
    cache = args.output_root / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    if (cache / "ds2_raw_X.npy").exists():
        X = np.load(cache / "ds2_raw_X.npy")
    else:
        X, _ = stack["build_ds2_rdkit_matrix"](ds2)
        np.save(cache / "ds2_raw_X.npy", X.astype(np.float32))
    selected = args.candidates or candidates(cfg)
    unknown = set(selected) - set(candidates(cfg))
    if unknown:
        raise ValueError(f"Unknown candidates: {sorted(unknown)}")
    metric_frames = []
    for inner in args.inner:
        definition = indices[inner]
        inner_train = np.asarray(definition["inner_train"], dtype=int)
        inner_val = np.asarray(definition["inner_val"], dtype=int)
        fit_idx, es_idx = early_stopping_partition(ds2, inner_train, args.outer, inner)
        for candidate in selected:
            started = time.perf_counter()
            aggregate, info = fit_predict_candidate(candidate, cfg, stack, ds2, fit_idx, es_idx,
                                                    inner_val, X, args.outer, inner, args.output_root)
            frame = prediction_frame(ds2, inner_val, aggregate, candidate, args.outer, inner)
            destination = args.output_root / "inner_predictions"
            destination.mkdir(parents=True, exist_ok=True)
            frame.to_csv(destination / f"outer{args.outer}_inner{inner}_{candidate}.csv.gz", index=False)
            row = {"outer_fold": f"fold{args.outer}", "inner_fold": inner, "candidate": candidate,
                   "train_seconds": time.perf_counter() - started, **row_metrics(frame), **pair_metrics(frame),
                   "lambda_reg": info.get("lambda_reg"),
                   "member_best_val_nll": [meta.get("best_val") for meta in info["train_meta"]],
                   "member_epochs": [meta.get("epochs") for meta in info["train_meta"]],
                   "seeds": ";".join(str(seed) for seed in info["seeds"])}
            if "all_nig_valid" in info:
                row["all_nig_valid"] = info["all_nig_valid"]
            metric_frames.append(pd.DataFrame([row]))
            (args.output_root / f"inner_metrics_outer{args.outer}_inner{inner}_{candidate}.csv").write_text(
                pd.DataFrame([row]).to_csv(index=False), encoding="utf-8")
            print(f"outer={args.outer} inner={inner} {candidate} seconds={row['train_seconds']:.1f}", flush=True)
            if stack["torch"].cuda.is_available():
                stack["torch"].cuda.empty_cache()
    partial = args.output_root / f"inner_metrics_outer{args.outer}.csv"
    existing = pd.read_csv(partial) if partial.exists() else pd.DataFrame()
    combined = pd.concat([existing, *metric_frames], ignore_index=True)
    combined = combined.drop_duplicates(["outer_fold", "inner_fold", "candidate"], keep="last")
    combined.to_csv(partial, index=False)


def verify_reuse(outer: int) -> dict:
    ds2 = pd.read_csv(ROOT / "data" / "stability_constants" / "processed" / "ds2.csv")
    splits = json.loads((ROOT / "data" / "stability_constants" / "splits" / "ds2_project_folds.json").read_text())
    split = splits[f"fold{outer}"]
    pred = pd.read_csv(ROOT / "predictions" / "stability_constants" / f"fold{outer}.csv.gz")
    checks = {
        "model_id": bool((pred["model_id"].astype(str) == FIXED_CANDIDATE).all()),
        "test_rows_match_split": pred["table_idx"].astype(int).tolist() == list(map(int, split["test_idx"])),
        "y_true_matches_table": bool(np.allclose(pred["y_true"].to_numpy(float),
            ds2.iloc[np.asarray(split["test_idx"], dtype=int)]["selectivity_logK"].to_numpy(float), rtol=0, atol=1e-8)),
        "checkpoint_meta": [],
    }
    from uq_remake.training.protocol import load_active_grid_cfg, model_seed
    grid = load_active_grid_cfg()
    for member in range(5):
        path = ROOT / "checkpoints" / "stability_constants" / f"fold{outer}" / f"member_{member}" / "meta.json"
        meta = json.loads(path.read_text())
        checks["checkpoint_meta"].append({
            "member": member,
            "seed_matches": int(meta["seed"]) == model_seed(outer, member, 20, 42, dataset="DS2"),
            "n_train_matches": int(meta["n_train"]) == len(split["train_idx"]),
            "n_test_matches": int(meta["n_test"]) == len(split["test_idx"]),
            "hidden_matches": meta["selected_hps"]["mlp_hidden_dims"] == [512, 512, 256],
        })
    checks["all_pass"] = bool(checks["model_id"] and checks["test_rows_match_split"] and checks["y_true_matches_table"]
                              and all(all(value for key, value in row.items() if key != "member")
                                      for row in checks["checkpoint_meta"]))
    return checks


def command_verify_reuse(args) -> None:
    checks = verify_reuse(args.outer)
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / f"reuse_verification_outer{args.outer}.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))
    if not checks["all_pass"]:
        raise SystemExit(1)


def command_outer_fit(args) -> None:
    selection_path = args.output_root / "selection_by_outer_fold.csv"
    if not selection_path.exists():
        selection_path = args.input_root / "selection_by_outer_fold.csv"
    selection = pd.read_csv(selection_path).set_index("outer_fold")
    candidate = selection.loc[f"fold{args.outer}", "selected_candidate_11pool"]
    target = args.output_root / "nested_outer_predictions" / f"fold{args.outer}.csv.gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    if candidate == FIXED_CANDIDATE:
        checks = verify_reuse(args.outer)
        if not checks["all_pass"]:
            raise RuntimeError("Fixed-prediction identity verification failed")
        source = pd.read_csv(ROOT / "predictions" / "stability_constants" / f"fold{args.outer}.csv.gz")
        source["outer_fold"] = f"fold{args.outer}"
        source["inner_fold"] = -1
        source["candidate"] = candidate
        source["final_fit"] = "fixed_predictions_reused_after_identity_verification"
        source.to_csv(target, index=False)
        print(f"Reused verified fixed predictions for fold{args.outer}")
        return
    cfg = config(args.config)
    stack = load_training_stack()
    ds2 = pd.read_csv(ROOT / "data" / "stability_constants" / "processed" / "ds2.csv")
    splits = json.loads((ROOT / "data" / "stability_constants" / "splits" / "ds2_project_folds.json").read_text())
    split = splits[f"fold{args.outer}"]
    X, _ = stack["build_ds2_rdkit_matrix"](ds2)
    aggregate, _ = fit_predict_candidate(candidate, cfg, stack, ds2,
        np.asarray(split["train_idx"], int), np.asarray(split["val_idx"], int),
        np.asarray(split["test_idx"], int), X, args.outer, -1, args.output_root, final=True)
    frame = prediction_frame(ds2, np.asarray(split["test_idx"], int), aggregate, candidate, args.outer, -1)
    frame["final_fit"] = "outer_protocol_retrained"
    frame.to_csv(target, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--input-root", type=Path, default=CANONICAL)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    sub = parser.add_subparsers(dest="command", required=True)
    inner = sub.add_parser("inner", help="optional candidate refitting on inner folds")
    inner.add_argument("--outer", type=int, required=True, choices=range(5))
    inner.add_argument("--inner", type=int, nargs="+", default=[0, 1, 2], choices=range(3))
    inner.add_argument("--candidates", nargs="+")
    inner.set_defaults(func=command_inner)
    select = sub.add_parser("select", help="recompute fold means and nested selection")
    select.set_defaults(func=command_select)
    outer = sub.add_parser("outer-fit", help="reuse verified predictions or refit the selected model")
    outer.add_argument("--outer", type=int, required=True, choices=range(5))
    outer.set_defaults(func=command_outer_fit)
    verify = sub.add_parser("verify-reuse", help="verify fixed-prediction and checkpoint identity")
    verify.add_argument("--outer", type=int, required=True, choices=range(5))
    verify.set_defaults(func=command_verify_reuse)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
