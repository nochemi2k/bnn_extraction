# Reliability-Driven Applicability Domains for Context-Dependent Chemical Prediction

**Ivan Zlobin, Ivan Bespalov, Mark Schneider, Maksim Shandybo, Nikolai Rekut, and Alexander Pavlov**

This repository accompanies the revised manuscript. It provides the data, exact splits, models, held-out predictions, reported metrics, and checkpoints needed to inspect and reproduce the study.

## Quick start

Python 3.11 is recommended. From the repository root:

```bash
python -m pip install -r requirements.txt
python code/evaluate.py --dataset all --from-predictions
```

The evaluation uses the packaged predictions and does not require model training or data extraction. Add `--verify-prediction-checksums` to check the integrity of the prediction files before evaluation.

Each dataset has five compressed `fold*.csv.gz` prediction tables. Together they contain one prediction for every outer-test observation, including observed values, predictive uncertainties, record identifiers, and applicability variables. These tables can be used directly for secondary analyses and visualization. See `predictions/README.md` for the column definitions.

## Scientific scope

The study examines whether applicability criteria identify more reliable predictions in three chemical settings:

- **Stability constants:** metal–ligand stability constants and matched-condition selectivity, evaluated with ligand-disjoint validation ([Karunaratne et al., 2025](https://doi.org/10.1021/acs.jcim.5c01546)).
- **BigSolDB v2.2:** aqueous solubility, evaluated with solute-disjoint validation ([Krasnov et al., 2025; BigSolDB v2.2](https://doi.org/10.5281/zenodo.22648301)).
- **Liu extraction dataset:** lanthanide separation factors, evaluated with ligand-disjoint validation ([Liu et al., 2022](https://doi.org/10.1021/jacsau.2c00122)).

Predictive uncertainty is compared with molecular similarity, feature distance, training support, training-group error, and random controls. The evaluation includes both individual observations and chemically meaningful groups. Candidate-acquisition analyses are retrospective replays on fixed data.

The ChemRxiv DOI in `CITATION.cff` refers to the earlier v1 preprint. This repository contains the revised study and both external datasets.

## Repository contents

| Path | Contents |
|---|---|
| `data/` | Original and processed data, numerical arrays, exact splits, feature schemas, and preparation metadata |
| `code/` | Data preparation, models, training, uncertainty quantification, metrics, and evaluation |
| `configs/` | Model, feature, split, seed, nested-selection, and evaluation settings |
| `predictions/` | Held-out predictions for all three studies |
| `results/` | Reported metrics, nested-selection records, and cross-study analyses |
| `checkpoints/` | Twenty-five selected ensemble members for each study |

Dataset names follow the manuscript. Internal model identifiers are retained so that predictions, checkpoints, and metrics remain traceable.

## Data preparation

The principal evaluation reads only `predictions/` and `results/`. The applicability analyses also use the processed cohorts and split definitions. Extract the three data snapshots before running them:

```bash
python code/prepare_data.py --dataset stability_constants
python code/prepare_data.py --dataset bigsoldb_v2_2
python code/prepare_data.py --dataset liu_extraction
```

Use `--verify` with the stability-constant dataset to check its features, or `--rebuild` to repeat curation from the original sources. Extracted directories are ignored by Git. Archive checksums are listed in `data/SHA256SUMS`.

## Reproducing reported analyses

The quick-start command recomputes the principal metrics and bootstrap analyses and compares them with the reported values. Additional analyses are available through the following entry points:

| Command | Analysis |
|---|---|
| `python code/analysis/evaluate_nested_selection.py select` | Nested model selection from the packaged inner-fold records |
| `python code/analysis/verify_nested_selection.py --skip-downstream` | Independent split and selection verification |
| `python code/analysis/fold_local_descriptor_sensitivity/verify.py` | Fold-local descriptor-schema sensitivity from fixed predictions |
| `python code/analysis/evaluate_structural_distinctness.py` | Structural strata and stratified predictive performance |
| `python code/analysis/evaluate_source_heterogeneity.py` | Source-stratified metrics and matched-population contrasts |
| `python code/analysis/evaluate_training_group_error.py evaluate` | Training-group error as an applicability criterion |
| `python code/analysis/verify_training_group_error.py` | Independent training-group evaluation checks |
| `python code/analysis/verify_applicability_diagnostics.py` | Cross-analysis consistency checks |

The evaluation scripts write regenerated tables to `results/reproduction/` and compare them with the canonical results. Other scripts in `code/analysis/` reproduce the task-level, coverage, bootstrap, factor-of-two, and acquisition analyses.

Nested selection uses three ligand-disjoint inner folds within each outer-training partition. The package contains the exact indices, configuration, and inner-metric records needed to reproduce the selection; raw inner-fold predictions are not required. When those predictions are available separately, `verify_nested_selection.py --artifacts-root` can also check them.

## Training and checkpoints

The selected ensembles can be retrained with:

| Dataset | Command |
|---|---|
| Stability constants | `python code/train.py --dataset stability_constants` |
| BigSolDB v2.2 | `python code/train.py --dataset bigsoldb_v2_2` |
| Liu extraction | `python code/train.py --dataset liu_extraction` |

Retrained models and results are written to `checkpoints/retraining/` and `results/retraining/`, leaving the packaged results unchanged. The full historical stability-model grid is available with `--dataset DS1,DS2 --families all`.

The checkpoint archives are tracked with Git LFS. After `git lfs install` and `git lfs pull`, extract them into `checkpoints/` when model inference is required. `checkpoints/README.md` describes their contents.

Fresh training-group inference is available through `evaluate_training_group_error.py run-all`. The nested-selection script also provides `inner` and `outer-fit` commands for complete candidate refitting. A compatible CUDA environment is required for fresh MC-dropout inference and recommended for training; neither is needed for fixed-prediction reproduction.

## Source data

Snapshots of all three datasets are included so that upstream changes do not affect this study. Please cite the original sources:

1. **Stability constants:** Karunaratne, Zahariev, and Perez Garcia, “A comprehensive machine learning model for metal-ligand binding prediction: applications in chemistry and biology,” *Journal of Chemical Information and Modeling* **2025**, 65, 11532–11542. [DOI: 10.1021/acs.jcim.5c01546](https://doi.org/10.1021/acs.jcim.5c01546).
2. **BigSolDB v2.2:** Krasnov et al., “BigSolDB 2.0, dataset of solubility values for organic compounds in different solvents at various temperatures,” *Scientific Data* **2025**, 12, 1236. [Dataset DOI: 10.5281/zenodo.22648301](https://doi.org/10.5281/zenodo.22648301).
3. **Liu extraction:** Liu, Johnson, Jansone-Popova, and Jiang, “Advancing Rare-Earth Separation by Machine Learning,” *JACS Au* **2022**. [DOI: 10.1021/jacsau.2c00122](https://doi.org/10.1021/jacsau.2c00122); supporting workbook `au2c00122_si_002.xlsx`.

Third-party datasets remain subject to their original terms. The code and original repository content are distributed under the MIT License; see `LICENSE` and `CITATION.cff`.
