# Reliability-Driven Applicability Domains for Context-Dependent Chemical Prediction

**Ivan Zlobin, Ivan Bespalov, Mark Schneider, Maksim Shandybo, Nikolai Rekut, and Alexander Pavlov**

This repository is the scientific companion to the revised manuscript. It preserves the source data, processed datasets, exact splits, model definitions, training protocol, held-out predictions, reported metrics, and the 75 checkpoints for the three selected ensembles. Manuscript sources, figure-generation code, and editorial files are intentionally excluded.

## Quick start

Use Python 3.11 and run commands from the repository root:

```bash
python -m pip install -r requirements.txt
python code/evaluate.py --dataset all --from-predictions
```

This recomputes the principal results from the packaged predictions without model training, raw-data extraction, or modification of canonical outputs. To verify the integrity of every distributed prediction file as well:

```bash
python code/evaluate.py --dataset all --from-predictions --verify-prediction-checksums
```

To inspect predictions directly:

```python
import pandas as pd

predictions = pd.concat([
    pd.read_csv(f"predictions/liu_extraction/fold{fold}.csv.gz")
    for fold in range(5)
], ignore_index=True)
```

Each dataset contains five `fold*.csv.gz` files covering every outer-test observation exactly once. The tables include observed values, ensemble predictions, uncertainty components, record identifiers, and applicability variables. They are the authoritative basis for independent visualizations and secondary analyses; no plotting environment is required. See `predictions/README.md` for the complete schema.

## Scientific scope

The study tests whether applicability criteria identify more reliable held-out predictions in three settings:

- **Stability constants:** metal–ligand stability constants and derived matched-condition selectivity, with ligand-disjoint validation ([Karunaratne et al., 2025](https://doi.org/10.1021/acs.jcim.5c01546)).
- **BigSolDB v2.2:** aqueous solubility, with solute-disjoint validation ([Krasnov et al., 2025; BigSolDB v2.2](https://doi.org/10.5281/zenodo.22648301)).
- **Liu extraction dataset:** lanthanide separation factors, with ligand-disjoint validation ([Liu et al., 2022](https://doi.org/10.1021/jacsau.2c00122)).

Model-derived predictive uncertainty is compared with molecular similarity, feature distance, training support, training-group error, and random controls. Individual-row and chemically meaningful group-level decisions are evaluated. Candidate-acquisition analyses are fixed-data replays, not prospective experiments.

The ChemRxiv DOI in `CITATION.cff` identifies the earlier v1 preprint; this package includes the subsequent revisions and both external studies.

## Repository contents

| Path | Scientific content |
|---|---|
| `data/` | Three ZIP snapshots containing original sources, processed tables, numerical arrays, exact splits, feature schemas, and preparation metadata |
| `code/` | Shared preparation, training, model, uncertainty, metrics, and evaluation code plus dataset-specific adapters |
| `configs/` | Fixed model, feature, split, seed, nested-selection, and evaluation protocols |
| `predictions/` | Compressed held-out prediction tables for independent analysis or visualization |
| `results/` | Canonical metrics, nested-selection records, compact applicability references, and cross-study analyses |
| `checkpoints/` | Three ZIP archives containing 25 selected ensemble members per dataset |

The public directory names match the manuscript. Internal identifiers such as `DS2_RDKIT_MLPENS5_HETERO` remain unchanged so that predictions, checkpoints, and metrics can be traced unambiguously.

## Fixed-prediction reproduction

The quick-start evaluation recomputes the stability-constant metrics and both external-study evaluations, including the 2,000-replicate bootstrap analyses, and compares them with the packaged references at tight numerical tolerances. It does not retrain a model or overwrite canonical results.

The original cross-study analyses in `code/analysis/` regenerate task-level decision value, cross-fitted coverage, dependence-aware bootstrap intervals, factor-of-two enrichment, molecular-entity bootstrap contrasts, and fixed-data acquisition results from the packaged predictions.

### Extracted scientific snapshots

The additional applicability analyses require the processed cohorts and split definitions inside the data archives. Extract all three snapshots before running the commands in this section:

```bash
python code/prepare_data.py --dataset stability_constants
python code/prepare_data.py --dataset bigsoldb_v2_2
python code/prepare_data.py --dataset liu_extraction
```

Stability-constant feature verification is available through:

```bash
python code/prepare_data.py --dataset stability_constants --verify
```

Append `--rebuild` to repeat curation from the preserved original source files rather than only extracting the processed snapshot. Extracted directories are local working files and are ignored by Git. `data/SHA256SUMS` covers the distributed archives. **The ZIP files alone are not sufficient for routes that read extracted cohorts, split files, numerical arrays, or checkpoints.**

### Nested selection and applicability diagnostics

```bash
python code/analysis/evaluate_nested_selection.py select
python code/analysis/verify_nested_selection.py --skip-downstream
python code/analysis/verify_applicability_diagnostics.py
python code/analysis/evaluate_structural_distinctness.py
python code/analysis/evaluate_source_heterogeneity.py
python code/analysis/evaluate_training_group_error.py evaluate
python code/analysis/verify_training_group_error.py
```

These are CPU routes based on packaged predictions, indices, metric records, and compact training-group scores. The evaluation scripts write regenerated outputs to ignored `results/reproduction/` locations and compare them with canonical values. The verification scripts print their checks without replacing canonical results.

Nested selection compares 11 candidates on three ligand-disjoint inner folds within each of five outer-training partitions. `inner_fold_indices.json.gz`, the fixed configuration, and 165 inner-metric records reproduce the fold means and selection without distributing raw inner predictions or fitting artifacts. The verifier independently reconstructs the split indices and selects `DS2_RDKIT_MLPENS5_HETERO` on every fold. Raw inner predictions are explicitly outside the default verification claim.

If the original inner-prediction directories are available separately, their values and recomputed metrics can additionally be checked with:

```bash
python code/analysis/verify_nested_selection.py --artifacts-root /path/to/nested_artifacts
```

The optional directory may contain `inner_predictions/` and/or `expanded_pool_inner_predictions/`; it is not a public-package dependency.

The training-group CPU route starts from `training_group_scores.csv.gz`, which preserves every outer-training group's unregularized RMSE. Its independent verifier checks group support, common test populations, retention, fold summaries, 2,000 entity-bootstrap replicates, and target-independent criterion scores. It also reads the recorded 15-fold inference gate but does not represent that record as fresh inference.

## Optional CUDA inference and nested retraining

Fresh outer-training inference requires all extracted numerical arrays and all 75 extracted checkpoints. Fetch the Git LFS objects and extract each checkpoint archive into `checkpoints/`, preserving directories such as `checkpoints/liu_extraction/fold0/member_0.pt`:

```bash
git lfs install
git lfs pull
```

Then run the gated inference and evaluation route on a compatible CUDA environment:

```bash
python code/analysis/evaluate_training_group_error.py run-all
python code/analysis/verify_training_group_error.py --cuda \
  --training-predictions-root results/reproduction/training_group_error/training_predictions
```

For each dataset and outer fold, the route first reproduces the packaged outer-test `y_pred` within absolute tolerance `1e-5`; only then does it predict outer-training rows. The extended verifier performs eleven checks, including fresh outer-test and outer-training inference. CPU verification alone is not a substitute for this route.

The complete 11-candidate nested refit is a separate, computationally expensive experiment rather than a quick-start requirement:

```bash
for outer in 0 1 2 3 4; do
  python code/analysis/evaluate_nested_selection.py inner --outer "$outer"
done
python code/analysis/evaluate_nested_selection.py select
for outer in 0 1 2 3 4; do
  python code/analysis/evaluate_nested_selection.py outer-fit --outer "$outer"
done
```

A suitable GPU is strongly recommended. These routes are provided for independent retraining and do not alter the packaged scientific results.

## Optional selected-model training

The default training command reproduces only the selected stability/selectivity ensemble:

```bash
python code/train.py --dataset stability_constants
```

The external equivalents are:

```bash
python code/train.py --dataset bigsoldb_v2_2
python code/train.py --dataset liu_extraction
```

Training is computationally expensive and normally requires a suitable GPU. It writes to ignored `checkpoints/retraining/` and `results/retraining/` locations, leaving the fixed scientific package untouched. For the full historical stability-model candidate grid rather than the selected model, pass `--dataset DS1,DS2 --families all` to the shared command.

`checkpoints/README.md` gives the exact checkpoint inventory. `code/external_validation/verify_weights.py` additionally checks numerical inference for the 50 external checkpoints; that check deliberately requires the original CUDA inference protocol and is not part of the CPU metric check.

## Source-data citations

The repository includes immutable copies of all three sources so that later upstream changes do not alter this study. These copies do not replace citation of the original datasets:

1. **Stability constants:** Karunaratne, Zahariev, and Perez Garcia, “A comprehensive machine learning model for metal-ligand binding prediction: applications in chemistry and biology,” *Journal of Chemical Information and Modeling* **2025**, 65, 11532–11542. [DOI: 10.1021/acs.jcim.5c01546](https://doi.org/10.1021/acs.jcim.5c01546).
2. **BigSolDB v2.2:** Krasnov et al., “BigSolDB 2.0, dataset of solubility values for organic compounds in different solvents at various temperatures,” *Scientific Data* **2025**, 12, 1236. [Dataset DOI: 10.5281/zenodo.22648301](https://doi.org/10.5281/zenodo.22648301).
3. **Liu extraction:** Liu, Johnson, Jansone-Popova, and Jiang, “Advancing Rare-Earth Separation by Machine Learning,” *JACS Au* **2022**. [DOI: 10.1021/jacsau.2c00122](https://doi.org/10.1021/jacsau.2c00122); supporting workbook `au2c00122_si_002.xlsx`.

Third-party datasets remain subject to their original terms. The code and original repository content are released under the MIT License; see `LICENSE` and `CITATION.cff`.
