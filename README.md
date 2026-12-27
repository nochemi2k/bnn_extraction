# Reliability-Driven Applicability Domains for Context-Dependent Chemical Prediction

**Ivan Zlobin, Ivan Bespalov, Mark Schneider, Maksim Shandybo, Nikolai Rekut, and Alexander Pavlov**

This repository accompanies the revised manuscript. It contains the preserved data, exact splits, selected models, fixed outer-test predictions, canonical results, and reproduction code.

**Selected model:** five-member heteroscedastic multilayer-perceptron ensemble on RDKit descriptors with Monte Carlo dropout at inference.

## Quick start

Python 3.11 is recommended. From the repository root:

```bash
python -m pip install -r requirements.txt
python code/evaluate.py --dataset all --from-predictions
```

This evaluation recomputes the principal metrics from fixed predictions without training or data extraction. Add `--verify-prediction-checksums` to verify prediction integrity first.

## Main results

| Study or analysis | Starting point |
|---|---|
| Stability-constant dataset | [Cross-validated metrics](results/stability_constants/cv_metrics/fold_metric_summary.csv) |
| Training-only nested model selection (SI S4.6) | [Selection by outer fold](results/stability_constants/nested_selection/selection_by_outer_fold.csv) |
| BigSolDB v2.2 | [Metrics by fold](results/bigsoldb_v2_2/full_metrics_by_fold.csv) |
| Liu extraction dataset | [Metrics by fold](results/liu_extraction/main_text_evaluation/full_metrics_by_fold.csv) |
| Group-wise retention and decision-level evaluation (SI S11) | [Fixed-coverage summary](results/cross_study/task_level_decision_value/fixed_coverage_summary.csv) |
| Fold-local descriptor-schema sensitivity analysis (SI S3.4) | [Prediction comparison](results/stability_constants/fold_local_descriptor_sensitivity/prediction_comparison.csv) |

The [prediction guide](predictions/README.md) defines the packaged tables. They include observed values, predictions, uncertainty estimates, identifiers, and applicability variables for independent analyses and visualization. The [results guide](results/README.md) indexes the supporting analyses.

## Repository guide

| Path | Contents |
|---|---|
| [`data/`](data/README.md) | Source snapshots, processed data, feature schemas, and exact splits |
| [`code/`](code/README.md) | Data preparation, models, training, evaluation, and all analysis commands |
| [`configs/`](configs/) | Fixed model, feature, split, seed, selection, and evaluation settings |
| [`predictions/`](predictions/README.md) | Fixed outer-test predictions for the three studies |
| [`results/`](results/README.md) | Canonical numerical results and analysis protocols |
| [`checkpoints/`](checkpoints/README.md) | Twenty-five selected ensemble members per study |

Dataset and analysis names follow the manuscript. Model identifiers and paths are kept consistent across configurations, predictions, checkpoints, and results.

## Data and checkpoints

Checkpoint archives are tracked with Git LFS. Install LFS and retrieve archived content before data extraction or model inference:

```bash
git lfs install
git lfs pull
python code/prepare_data.py --dataset stability_constants
python code/prepare_data.py --dataset bigsoldb_v2_2
python code/prepare_data.py --dataset liu_extraction
```

Data extraction is not needed for the quick-start evaluation. It is required for analyses that use processed cohorts or split definitions. Use `--verify` with the stability-constant dataset to check its features, or `--rebuild` to repeat source curation. See the [data guide](data/README.md) for archive contents and checksums.

## Reproduction and retraining

The [code guide](code/README.md) provides the complete command index for nested selection, sensitivity, retention, experimental-source heterogeneity, training-group historical error, bootstrap, coverage, and candidate-acquisition analyses. Reproduction outputs are written separately under `results/reproduction/`; canonical results remain unchanged.

Optional fixed-model retraining uses:

```bash
python code/train.py --dataset stability_constants
python code/train.py --dataset bigsoldb_v2_2
python code/train.py --dataset liu_extraction
```

New outputs go to `checkpoints/retraining/` and `results/retraining/`. A compatible CUDA environment is recommended for training and required for fresh MC-dropout inference; neither is needed for fixed-prediction evaluation.

## Source data and citation

Snapshots of all three datasets are included so upstream changes do not affect this study. Please cite the original sources:

1. **Stability-constant dataset; ligand-disjoint validation:** Karunaratne, Zahariev, and Perez Garcia, “A comprehensive machine learning model for metal-ligand binding prediction: applications in chemistry and biology,” *Journal of Chemical Information and Modeling* **2025**, 65, 11532–11542. [DOI: 10.1021/acs.jcim.5c01546](https://doi.org/10.1021/acs.jcim.5c01546).
2. **BigSolDB v2.2; solute-disjoint validation:** Krasnov et al., “BigSolDB 2.0, dataset of solubility values for organic compounds in different solvents at various temperatures,” *Scientific Data* **2025**, 12, 1236. [Dataset DOI: 10.5281/zenodo.22648301](https://doi.org/10.5281/zenodo.22648301).
3. **Liu extraction dataset; ligand-disjoint validation:** Liu, Johnson, Jansone-Popova, and Jiang, “Advancing Rare-Earth Separation by Machine Learning,” *JACS Au* **2022**. [DOI: 10.1021/jacsau.2c00122](https://doi.org/10.1021/jacsau.2c00122); supporting workbook `au2c00122_si_002.xlsx`.

Publication metadata are in `CITATION.cff`. Its ChemRxiv DOI refers to the earlier v1 preprint; this repository contains the revised study.

Third-party datasets remain subject to their original terms. Code and original repository content are distributed under the [MIT License](LICENSE).
