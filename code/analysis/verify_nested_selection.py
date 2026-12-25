"""Independently verify packaged nested-selection records and optional raw artifacts.

Without ``--artifacts-root``, prediction checks are explicitly limited to the
packaged metric records. With it, raw inner predictions are checked and metrics
are recomputed. No neural-network fitting is performed by this verifier.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "analysis"))
from applicability_common import read_json_gz

DEFAULT_RESULTS = ROOT / "results" / "stability_constants" / "nested_selection"
CONFIG = ROOT / "configs" / "nested_selection_full11.json"


def close(left, right, tolerance=1e-9):
    left, right = float(left), float(right)
    return abs(left - right) <= tolerance * max(1.0, abs(left), abs(right))


def independent_means(inner):
    output = []
    for (outer, candidate), group in inner.groupby(["outer_fold", "candidate"]):
        row = {"outer_fold": outer, "candidate": candidate}
        for column in ("pair_rmse", "pair_sign_accuracy", "pair_mop_r2", "row_rmse", "row_mae",
                       "picp90", "ace", "mean_width90", "median_width90", "n_pairs_retained"):
            row[column] = float(group[column].mean())
        row["complete_native_uq"] = bool(group["complete_native_uq"].all())
        if "all_nig_valid" in group:
            row["all_nig_valid"] = bool(group["all_nig_valid"].all())
        output.append(row)
    return output


def independent_selection(inner, cfg):
    simplicity = {row["id"]: row["operational_simplicity"] for row in cfg["candidates"]}
    order = list(simplicity)
    selections, details = [], []
    for outer in [f"fold{i}" for i in range(5)]:
        means = {row["candidate"]: row for row in independent_means(inner[inner["outer_fold"] == outer])}
        records = [means[candidate] for candidate in order]
        flags = {row["candidate"]: bool(row["complete_native_uq"] and row.get("all_nig_valid", True)
                 and 0.85 <= row["picp90"] <= 0.95 and row["ace"] <= 0.10) for row in records}
        pool = [row for row in records if flags[row["candidate"]]]
        fallback = not pool
        if fallback:
            pool = [row for row in records if row["complete_native_uq"]]
        def obj(row):
            return (float(row["pair_rmse"]), abs(float(row["picp90"]) - 0.9), float(row["ace"]))
        front = []
        for candidate in pool:
            a = obj(candidate)
            if not any(all(x <= y for x, y in zip(obj(other), a))
                       and any(x < y for x, y in zip(obj(other), a))
                       for other in pool if other is not candidate):
                front.append(candidate)
        low = [min(obj(row)[k] for row in front) for k in range(3)]
        high = [max(obj(row)[k] for row in front) for k in range(3)]
        def distance(row):
            normalized = [0.0 if high[k] == low[k] else (obj(row)[k] - low[k]) / (high[k] - low[k])
                          for k in range(3)]
            return math.sqrt(sum(value * value for value in normalized))
        def key(row):
            return (distance(row), -float(row["pair_sign_accuracy"]), -float(row["pair_mop_r2"]),
                    simplicity[row["candidate"]])
        ranked = sorted(front, key=key)
        winner = ranked[0]["candidate"]
        for row in records:
            details.append({"outer_fold": outer, "candidate": row["candidate"],
                            "eligible": flags[row["candidate"]],
                            "pareto_member": row in front,
                            "selected": row["candidate"] == winner,
                            "pareto_distance": distance(row) if row in front else np.nan})
        selections.append({"outer_fold": outer, "selected_candidate_11pool": winner,
                           "used_fallback": fallback, "n_eligible_of_11": sum(flags.values())})
    return pd.DataFrame(selections), pd.DataFrame(details)


def check_records(results, cfg):
    inner = pd.read_csv(results / "inner_metrics.csv")
    means = pd.read_csv(results / "inner_metrics_fold_means.csv")
    selection = pd.read_csv(results / "selection_by_outer_fold.csv")
    details = pd.read_csv(results / "selection_details.csv")
    expected = {row["id"] for row in cfg["candidates"]}
    problems = []
    if len(inner) != 165 or set(inner["candidate"]) != expected:
        problems.append("inner metric inventory")
    if len(means) != 55 or len(selection) != 5 or len(details) != 55:
        problems.append("summary inventory")
    counts = inner.groupby(["outer_fold", "candidate"]).size()
    if not counts.eq(3).all() or not inner.groupby("outer_fold").size().eq(33).all():
        problems.append("candidate-fold counts")
    numeric = ["pair_rmse", "pair_sign_accuracy", "row_rmse", "row_mae", "picp90", "ace"]
    if not np.isfinite(inner[numeric].to_numpy(float)).all():
        # Native invalid-NIG rows may have missing calibration, not missing RMSE.
        if not np.isfinite(inner[["pair_rmse", "pair_sign_accuracy", "row_rmse", "row_mae"]].to_numpy(float)).all():
            problems.append("non-finite primary metric records")
    return {"ok": not problems, "scope": "packaged metric records", "problems": problems,
            "inner_rows": len(inner), "fold_mean_rows": len(means), "selection_rows": len(selection)}


def check_selection(results, cfg):
    inner = pd.read_csv(results / "inner_metrics.csv")
    expected_selection, expected_details = independent_selection(inner, cfg)
    reported_selection = pd.read_csv(results / "selection_by_outer_fold.csv")
    reported_details = pd.read_csv(results / "selection_details.csv")
    problems = []
    for row in expected_selection.to_dict("records"):
        reported = reported_selection[reported_selection["outer_fold"] == row["outer_fold"]].iloc[0]
        for column, value in row.items():
            if reported[column] != value:
                problems.append(f"{row['outer_fold']}:{column}")
    for row in expected_details.to_dict("records"):
        match = reported_details[(reported_details["outer_fold"] == row["outer_fold"])
                                 & (reported_details["candidate"] == row["candidate"])].iloc[0]
        for column in ("eligible", "pareto_member", "selected"):
            if bool(match[column]) != bool(row[column]):
                problems.append(f"{row['outer_fold']}:{row['candidate']}:{column}")
        if np.isfinite(row["pareto_distance"]) and not close(match["pareto_distance"], row["pareto_distance"]):
            problems.append(f"{row['outer_fold']}:{row['candidate']}:distance")
    expected_means = pd.DataFrame(independent_means(inner))
    reported_means = pd.read_csv(results / "inner_metrics_fold_means.csv")
    maximum = 0.0
    for row in expected_means.to_dict("records"):
        match = reported_means[(reported_means["outer_fold"] == row["outer_fold"])
                               & (reported_means["candidate"] == row["candidate"])].iloc[0]
        for column in ("pair_rmse", "pair_sign_accuracy", "pair_mop_r2", "picp90", "ace"):
            if np.isfinite(row[column]):
                maximum = max(maximum, abs(float(match[column]) - row[column]))
                if not close(match[column], row[column]):
                    problems.append(f"mean:{row['outer_fold']}:{row['candidate']}:{column}")
    return {"ok": not problems, "problems": problems, "max_fold_mean_difference": maximum,
            "winners": expected_selection.set_index("outer_fold")["selected_candidate_11pool"].to_dict()}


def check_splits(results):
    ds2 = pd.read_csv(ROOT / "data" / "stability_constants" / "processed" / "ds2.csv")
    splits = json.loads((ROOT / "data" / "stability_constants" / "splits" / "ds2_project_folds.json").read_text())
    packaged = read_json_gz(results / "inner_fold_indices.json.gz")["folds"]
    ligands = ds2["ligand_smiles"].astype(str).to_numpy()
    problems = []
    for outer in range(5):
        split = splits[f"fold{outer}"]
        outer_train = np.asarray(split["train_idx"] + split["val_idx"], int)
        test = set(map(int, split["test_idx"]))
        regenerated = []
        splitter = GroupKFold(n_splits=3)
        for train_relative, val_relative in splitter.split(np.zeros(len(outer_train)), groups=ligands[outer_train]):
            regenerated.append({"inner_train": outer_train[train_relative].tolist(),
                                "inner_val": outer_train[val_relative].tolist()})
        if regenerated != packaged[f"fold{outer}"]:
            problems.append(f"fold{outer}: split reconstruction differs")
        covered = []
        for inner, definition in enumerate(packaged[f"fold{outer}"]):
            train = np.asarray(definition["inner_train"], int)
            val = np.asarray(definition["inner_val"], int)
            covered.extend(val.tolist())
            if set(train) & set(val) or (set(train) | set(val)) & test:
                problems.append(f"fold{outer} inner{inner}: row overlap")
            if set(ligands[train]) & set(ligands[val]):
                problems.append(f"fold{outer} inner{inner}: ligand leakage")
            shuffle = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=424200 + outer * 10 + inner)
            fit_rel, es_rel = next(shuffle.split(np.zeros(len(train)), groups=ligands[train]))
            fit, stopping = train[fit_rel], train[es_rel]
            if set(fit) & set(stopping) or set(fit) | set(stopping) != set(train):
                problems.append(f"fold{outer} inner{inner}: early-stopping coverage")
            if set(ligands[fit]) & set(ligands[stopping]):
                problems.append(f"fold{outer} inner{inner}: early-stopping leakage")
        if set(covered) != set(outer_train) or len(covered) != len(outer_train):
            problems.append(f"fold{outer}: incomplete outer-training coverage")
    return {"ok": not problems, "problems": problems}


def raw_metrics(frame):
    y = frame["y_true"].to_numpy(float)
    pred = frame["y_pred"].to_numpy(float)
    sigma = frame["sigma_total"].to_numpy(float)
    error = y - pred
    levels = np.arange(0.1, 1.0, 0.1)
    from statistics import NormalDist
    coverage = [float(np.mean(np.abs(error) <= NormalDist().inv_cdf(0.5 + 0.5 * level) * sigma))
                for level in levels]
    result = {"n_rows": len(frame), "row_rmse": float(np.sqrt(np.mean(error ** 2))),
              "row_mae": float(np.mean(np.abs(error))), "row_bias": float(np.mean(error)),
              "picp90": coverage[-1], "ace": float(np.mean(np.abs(np.asarray(coverage) - levels))),
              "mean_width90": float(np.mean(2 * NormalDist().inv_cdf(0.95) * sigma)),
              "median_width90": float(np.median(2 * NormalDist().inv_cdf(0.95) * sigma)),
              "complete_native_uq": bool(np.isfinite(sigma).all() and (sigma > 0).all())}
    groups = []
    for _, group in frame.groupby("metal_species_pair"):
        if len(group) < 3:
            continue
        gy, gp = group["y_true"].to_numpy(float), group["y_pred"].to_numpy(float)
        total = float(np.sum((gy - gy.mean()) ** 2))
        groups.append((float(np.sqrt(np.mean((gy - gp) ** 2))),
                       float(np.mean(np.sign(gy) == np.sign(gp))),
                       float("nan") if total <= 1e-18 else float(1 - np.sum((gy - gp) ** 2) / total)))
    result.update({"n_pairs_total": frame["metal_species_pair"].nunique(), "n_pairs_retained": len(groups),
                   "pair_rmse": float(np.mean([row[0] for row in groups])),
                   "pair_sign_accuracy": float(np.mean([row[1] for row in groups])),
                   "pair_mop_r2": float(np.nanmean([row[2] for row in groups]))})
    return result


def check_raw_predictions(results, artifacts, cfg):
    packaged = pd.read_csv(results / "inner_metrics.csv")
    ds2 = pd.read_csv(ROOT / "data" / "stability_constants" / "processed" / "ds2.csv")
    folds = read_json_gz(results / "inner_fold_indices.json.gz")["folds"]
    problems, checked, maximum = [], 0, 0.0
    for candidate in [row["id"] for row in cfg["candidates"]]:
        for outer in range(5):
            for inner in range(3):
                name = f"outer{outer}_inner{inner}_{candidate}.csv.gz"
                paths = [artifacts / "inner_predictions" / name,
                         artifacts / "expanded_pool_inner_predictions" / name]
                path = next((path for path in paths if path.exists()), None)
                if path is None:
                    problems.append(f"missing:{name}")
                    continue
                frame = pd.read_csv(path)
                checked += 1
                expected_idx = folds[f"fold{outer}"][inner]["inner_val"]
                if set(frame["table_idx"].astype(int)) != set(expected_idx) or frame["table_idx"].duplicated().any():
                    problems.append(f"rows:{name}")
                if not np.allclose(frame["y_true"], ds2.iloc[frame["table_idx"].astype(int)]["selectivity_logK"],
                                   rtol=0, atol=1e-8):
                    problems.append(f"targets:{name}")
                stored = packaged[(packaged["outer_fold"] == f"fold{outer}")
                                  & (packaged["inner_fold"] == inner)
                                  & (packaged["candidate"] == candidate)].iloc[0]
                for column, value in raw_metrics(frame).items():
                    if column not in stored or pd.isna(stored[column]) or pd.isna(value):
                        continue
                    difference = abs(float(stored[column]) - float(value))
                    maximum = max(maximum, difference)
                    if not close(stored[column], value, 1e-6):
                        problems.append(f"metric:{name}:{column}")
    return {"ok": not problems, "scope": "raw inner predictions and recomputed metrics",
            "checked_files": checked, "max_metric_difference": maximum, "problems": problems[:50]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--artifacts-root", type=Path,
                        help="optional directory containing inner_predictions/ and/or expanded_pool_inner_predictions/")
    parser.add_argument("--skip-downstream", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    checks = {
        "metric_records": check_records(args.results_root, cfg),
        "split_integrity": check_splits(args.results_root),
        "selection_integrity": check_selection(args.results_root, cfg),
    }
    if args.artifacts_root:
        checks["raw_prediction_integrity"] = check_raw_predictions(args.results_root, args.artifacts_root, cfg)
    else:
        checks["raw_prediction_integrity"] = {
            "ok": True, "status": "not_run", "scope": "packaged metric records only",
            "note": "Supply --artifacts-root to verify raw inner predictions; no raw-prediction claim is made."}
    if not args.skip_downstream:
        process = subprocess.run([sys.executable, str(ROOT / "code" / "analysis" / "verify_applicability_diagnostics.py")],
                                 cwd=ROOT, capture_output=True, text=True)
        checks["downstream_verification"] = {"ok": process.returncode == 0,
            "stdout_tail": process.stdout.strip().splitlines()[-4:],
            "stderr_tail": process.stderr.strip().splitlines()[-4:]}
    report = {"all_passed": all(check["ok"] for check in checks.values()),
              "raw_predictions_verified": bool(args.artifacts_root), "checks": checks}
    print(json.dumps(report, indent=2, default=str))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
