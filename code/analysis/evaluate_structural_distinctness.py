"""Recompute inner-derived structural strata and outer-test applicability metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "analysis"))
sys.path.insert(0, str(ROOT / "code" / "external_validation"))
from applicability_common import (DATASETS, assert_frame_close, group_table, load_cohort,
                                  load_predictions, load_splits, read_json_gz, retention_values)

CANONICAL = ROOT / "results" / "cross_study" / "structural_distinctness"
DEFAULT_OUTPUT = ROOT / "results" / "reproduction" / "structural_distinctness"
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
STRATA = ["novel", "intermediate", "familiar"]
Z90 = 1.6448536269514722


def smiles_matrix(smiles):
    rows, columns = [], []
    for i, value in enumerate(smiles):
        molecule = Chem.MolFromSmiles(value) if isinstance(value, str) and value else None
        if molecule is None:
            raise ValueError(f"Unparseable SMILES at position {i}: {value!r}")
        bits = list(MORGAN.GetFingerprint(molecule).GetOnBits())
        rows.extend([i] * len(bits))
        columns.extend(bits)
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, columns)),
                             shape=(len(smiles), 2048))


def morgan_nn_similarity(query, training):
    q, t = smiles_matrix(query), smiles_matrix(training)
    training_sums = np.asarray(t.sum(axis=1)).ravel()
    result = np.zeros(q.shape[0], dtype=float)
    for start in range(0, q.shape[0], 2000):
        block = q[start:start + 2000]
        intersection = (block @ t.T).toarray()
        union = np.asarray(block.sum(axis=1)).ravel()[:, None] + training_sums[None, :] - intersection
        similarity = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        result[start:start + block.shape[0]] = similarity.max(axis=1)
    return result


def liu_matrix(cohort, cache):
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        return np.load(cache)
    from liu_extraction import feature_blocks, load_historical, pair_feature_matrix
    source = load_historical(ROOT / "data" / "liu_extraction" / "raw" / "au2c00122_si_002.xlsx")
    _, metal_columns, feature_columns = feature_blocks(source)
    matrix = pair_feature_matrix(cohort, source, feature_columns, metal_columns).astype(np.float32)
    np.save(cache, matrix)
    return matrix


def liu_nn_similarity(cohort, training_idx, query_idx, cache):
    from liu_extraction import tanimoto_nn_distances
    matrix = liu_matrix(cohort, cache)
    pairs = cohort.reset_index(drop=True).copy()
    pairs["row_index"] = np.arange(len(pairs))
    distances = tanimoto_nn_distances(matrix, pairs, np.asarray(training_idx), np.asarray(query_idx))
    return 1.0 - distances


def inner_definitions(dataset, outer, stability_indices, external_indices):
    if dataset == "stability_constants":
        return [(record["inner_train"], record["inner_val"])
                for record in stability_indices["folds"][f"fold{outer}"]]
    return [(record["fit_idx"], record["inner_val_idx"])
            for record in external_indices["datasets"][dataset]["folds"][f"fold{outer}"]]


def entity_similarities(dataset, cohort, outer, stability_indices, external_indices, cache):
    spec = DATASETS[dataset]
    entity = cohort[spec["entity"]].astype(str).to_numpy()
    splits = load_splits(dataset)
    split = splits[f"fold{outer}"]
    rows = []
    definitions = inner_definitions(dataset, outer, stability_indices, external_indices)
    if dataset == "stability_constants":
        # Similarity uses the actual inner-fit rows after the group-disjoint ES carve.
        from sklearn.model_selection import GroupShuffleSplit
        adjusted = []
        for inner, (training, validation) in enumerate(definitions):
            training = np.asarray(training, int)
            splitter = GroupShuffleSplit(n_splits=1, test_size=0.15,
                                         random_state=424200 + outer * 10 + inner)
            fit, _ = next(splitter.split(np.zeros(len(training)), groups=entity[training]))
            adjusted.append((training[fit], np.asarray(validation, int)))
        definitions = adjusted
    partitions = [(f"inner_val_{inner}", validation, training)
                  for inner, (training, validation) in enumerate(definitions)]
    partitions.append(("outer_test", np.asarray(split["test_idx"], int),
                       np.asarray(split["train_idx"] + split["val_idx"], int)))
    for partition, query_idx, training_idx in partitions:
        query_entities = np.unique(entity[query_idx])
        training_entities = np.unique(entity[training_idx])
        if dataset == "liu_extraction":
            query_first, training_first = {}, {}
            for index in query_idx:
                query_first.setdefault(entity[index], int(index))
            for index in training_idx:
                training_first.setdefault(entity[index], int(index))
            similarity = liu_nn_similarity(
                cohort, [training_first[value] for value in training_entities],
                [query_first[value] for value in query_entities], cache)
        else:
            similarity = morgan_nn_similarity(list(query_entities), list(training_entities))
        rows.extend({"dataset": dataset, "outer_fold": f"fold{outer}", "partition": partition,
                     "entity": value, "similarity": float(score)}
                    for value, score in zip(query_entities, similarity))
    return pd.DataFrame(rows)


def define_strata(similarities):
    values = np.unique(similarities[similarities["partition"].str.startswith("inner_val")]["similarity"])
    note = "three tertile strata"
    if len(values) < 3:
        return None, f"only {len(values)} unique inner-validation similarities; cannot stratify"
    q1, q2 = np.quantile(values, [1 / 3, 2 / 3])
    if q1 >= q2:
        median = np.median(values)
        low, high = values[values < median], values[values >= median]
        if not len(low) or not len(high):
            return None, "ties prevent any nonempty split; single stratum"
        return (median,), "tertiles tied; merged to two median strata"
    boundaries = np.searchsorted(values, [q1, q2], side="right")
    if boundaries[0] == 0 or boundaries[1] == boundaries[0] or boundaries[1] == len(values):
        return (float(np.median(values)),), "tertile strata empty due to ties; merged to two median strata"
    return (q1, q2), note


def labels(values, thresholds):
    values = np.asarray(values, float)
    if thresholds is None:
        return np.repeat("all", len(values))
    if len(thresholds) == 1:
        return np.where(values >= thresholds[0], "familiar", "novel")
    q1, q2 = thresholds
    return np.where(values >= q2, "familiar", np.where(values >= q1, "intermediate", "novel"))


def metrics(frame):
    error = frame["y_true"].to_numpy(float) - frame["y_pred"].to_numpy(float)
    sigma = frame["sigma_total"].to_numpy(float)
    result = {"n_rows": len(frame), "n_entities": frame["_entity"].nunique(),
              "n_groups": frame["_group"].nunique(), "rmse": float(np.sqrt(np.mean(error ** 2))),
              "mae": float(np.mean(np.abs(error))), "picp90": float(np.mean(np.abs(error) <= Z90 * sigma)),
              "mean_width90": float(np.mean(2 * Z90 * sigma))}
    if len(np.unique(sigma)) > 1 and len(np.unique(np.abs(error))) > 1:
        correlation = spearmanr(sigma, np.abs(error))
        result.update(spearman_sigma_abserr=float(correlation.statistic),
                      spearman_pvalue=float(correlation.pvalue))
    else:
        result.update(spearman_sigma_abserr=np.nan, spearman_pvalue=np.nan)
    return result


def corrected_retention(dataset, outer, stratum, frame):
    if dataset == "bigsoldb_v2_2":
        n = len(frame)
        keep = max(1, int(np.floor(0.5 * n)))
        ordered = frame.sort_values("sigma_total", kind="stable")
        squared = (frame["y_pred"] - frame["y_true"]).to_numpy(float) ** 2
        ordered_squared = (ordered["y_pred"] - ordered["y_true"]).to_numpy(float) ** 2
        rng = np.random.default_rng(20261223 + outer)
        random = [float(np.sqrt(np.mean(squared[rng.choice(n, size=keep, replace=False)])))
                  for _ in range(500)]
        return {"n_units": n, "n_retained": keep,
                "uncertainty_rmse_50": float(np.sqrt(np.mean(ordered_squared[:keep]))),
                "random_rmse_50": float(np.mean(random)), "group_min_rows": "row-wise"}
    tasks = group_table(frame, DATASETS[dataset]["group"], minimum=3)
    if len(tasks) < 2:
        return {"n_units": len(tasks), "n_retained": 0, "uncertainty_rmse_50": np.nan,
                "random_rmse_50": np.nan, "group_min_rows": 3}
    values = retention_values(tasks, "uncertainty_mean", 0.5, 20261223 + outer)
    return {"n_units": values["n_groups"], "n_retained": values["n_retained"],
            "uncertainty_rmse_50": values["uncertainty_rmse"],
            "random_rmse_50": values["random_rmse"], "group_min_rows": 3}


def retention_summary(retention):
    rows = []
    for (dataset, stratum), group in retention.groupby(["dataset", "stratum"], sort=True):
        finite = group[np.isfinite(group["uncertainty_rmse_50"])]
        rows.append({"dataset": dataset, "stratum": stratum,
                     "n_folds": finite["outer_fold"].nunique(), "n_fold_rows": len(group),
                     "uncertainty_rmse": group["uncertainty_rmse_50"].mean(),
                     "random_rmse": group["random_rmse_50"].mean(),
                     "mean_units": group["n_units"].mean(), "min_units": group["n_units"].min(),
                     "uncertainty_minus_random": group["uncertainty_rmse_50"].mean() - group["random_rmse_50"].mean()})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--compare-root", type=Path, default=CANONICAL)
    parser.add_argument("--no-compare", action="store_true")
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    stability_indices = read_json_gz(ROOT / "results" / "stability_constants" / "nested_selection" / "inner_fold_indices.json.gz")
    external_indices = read_json_gz(CANONICAL / "inner_fold_indices.json.gz")
    similarity_rows, definition_rows, metric_rows, retention_rows = [], [], [], []
    for dataset in DATASETS:
        cohort = load_cohort(dataset)
        for outer in range(5):
            similarities = entity_similarities(dataset, cohort, outer, stability_indices, external_indices,
                                               args.output_root / "cache" / "liu_raw_X.npy")
            similarity_rows.append(similarities)
            thresholds, note = define_strata(similarities)
            test_similarity = similarities[similarities["partition"] == "outer_test"].set_index("entity")["similarity"]
            fixed = load_predictions(dataset, outer)
            sources = [("submitted", fixed)]
            if dataset == "stability_constants":
                sources.append(("nested", fixed.copy()))
            for source, original in sources:
                frame = original.copy()
                frame["_entity"] = frame[DATASETS[dataset]["entity"]].astype(str)
                frame["_group"] = frame[DATASETS[dataset]["group"]].astype(str)
                frame["_similarity"] = frame["_entity"].map(test_similarity)
                if frame["_similarity"].isna().any():
                    raise ValueError(f"Missing entity similarity: {dataset} fold{outer}")
                frame["_stratum"] = labels(frame["_similarity"], thresholds)
                present = [value for value in STRATA if (frame["_stratum"] == value).any()] if thresholds is not None else ["all"]
                for stratum in present:
                    sub = frame[frame["_stratum"] == stratum]
                    metric_rows.append({"dataset": dataset, "outer_fold": f"fold{outer}",
                                        "prediction_source": source, "stratum": stratum, **metrics(sub)})
                    if source == "submitted":
                        retention_rows.append({"dataset": dataset, "outer_fold": f"fold{outer}", "stratum": stratum,
                                               **corrected_retention(dataset, outer, stratum, sub)})
                if source == "submitted":
                    inner = similarities[similarities["partition"].str.startswith("inner_val")]
                    for stratum in (STRATA if thresholds is not None else ["all"]):
                        inner_sub = inner[labels(inner["similarity"], thresholds) == stratum]
                        test_sub = frame[frame["_stratum"] == stratum]
                        definition_rows.append({"dataset": dataset, "outer_fold": f"fold{outer}", "stratum": stratum,
                            "thresholds": "none" if thresholds is None else ";".join(f"{value:.6f}" for value in thresholds),
                            "definition_note": note, "n_inner_val_entities": inner_sub["entity"].nunique(),
                            "n_test_entities": test_sub["_entity"].nunique(), "n_test_rows": len(test_sub),
                            "n_test_groups": test_sub["_group"].nunique()})
        print(f"{dataset}: structural similarities and metrics complete", flush=True)
    outputs = {
        "structural_similarity_by_entity.csv.gz": pd.concat(similarity_rows, ignore_index=True),
        "structural_strata_definitions.csv": pd.DataFrame(definition_rows),
        "structural_stratified_metrics.csv": pd.DataFrame(metric_rows),
        "structural_stratified_retention.csv": pd.DataFrame(retention_rows),
    }
    outputs["structural_stratified_retention_summary.csv"] = retention_summary(outputs["structural_stratified_retention.csv"])
    for name, frame in outputs.items():
        frame.to_csv(args.output_root / name, index=False)
    if not args.no_compare:
        keys = {"structural_similarity_by_entity.csv.gz": ["dataset", "outer_fold", "partition", "entity"],
                "structural_strata_definitions.csv": ["dataset", "outer_fold", "stratum"],
                "structural_stratified_metrics.csv": ["dataset", "outer_fold", "prediction_source", "stratum"],
                "structural_stratified_retention.csv": ["dataset", "outer_fold", "stratum"],
                "structural_stratified_retention_summary.csv": ["dataset", "stratum"]}
        differences = {name: assert_frame_close(frame, pd.read_csv(args.compare_root / name), keys[name])
                       for name, frame in outputs.items()}
        print(json.dumps({"status": "passed", "max_absolute_difference": differences}, indent=2))


if __name__ == "__main__":
    main()
