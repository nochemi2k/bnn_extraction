# Reliability-Driven Applicability Domains for Context-Dependent Chemical Prediction

**Ivan Zlobin, Ivan Bespalov, Mark Schneider, Maksim Shandybo, Nikolai Rekut, and Alexander Pavlov**

This repository accompanies the revised manuscript *Reliability-Driven Applicability Domains for Context-Dependent Chemical Prediction*. It provides the analysis code, exact data splits, fixed predictions, trained model weights, reference outputs, and LaTeX sources needed to examine and reproduce the study.

## Study overview

An applicability criterion is useful only if the predictions it designates as reliable are actually more accurate on held-out data. This study evaluates that requirement empirically for context-dependent chemical prediction, comparing model-derived predictive uncertainty with molecular-similarity, feature-distance, training-support, and random-retention controls.

Three datasets are examined:

1. metal–ligand stability constants and derived selectivity under ligand-disjoint validation;
2. lanthanide separation factors from the Liu extraction dataset under ligand-disjoint validation;
3. BigSolDB aqueous solubility under solute-disjoint validation.

The evaluation covers both individual predictions and chemically meaningful decision groups: metal pairs, extraction metal pairs, and solvents. It also includes a fixed-data candidate-acquisition replay. This replay evaluates prioritization within held-out experimental records; it is not a prospective laboratory experiment.

The central finding is that predictive uncertainty provides a portable reliability signal across all three studies without dataset-specific architectural tuning of the two external models. Similarity and feature-distance criteria can be informative, but their usefulness is dataset- and decision-dependent and should be established empirically rather than assumed.

## Preprint and revised version

The original preprint is available as [ChemRxiv v1](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15010241/v1).

**This repository and the accompanying LaTeX sources contain substantial subsequent revisions.** Relative to v1, they add the BigSolDB and Liu extraction case studies, row- and group-level decision analyses, dependence-aware statistical comparisons, revised error criteria, and the complete external-model reproduction package. The ChemRxiv DOI therefore identifies the earlier version, not the present submission candidate.

## Repository contents

| Path | Contents |
|---|---|
| `src/uq_remake/` | Data processing, models, training protocol, and evaluation metrics |
| `scripts/` | Primary-study training/evaluation and final analysis entry points |
| `configs/` | Fixed model, training, and evaluation configurations |
| `data/` | Primary raw tables, processed metadata, and exact fold definitions |
| `results/` | Canonical numerical summaries and final decision-level analyses |
| `artifacts/` | Git LFS archives of primary checkpoints, predictions, features, and row-level results |
| `external_validation/` | Both external protocols, 50 checkpoints, fixed predictions, splits, and reference outputs |
| `JCIM_tex/` | Clean main-manuscript and Supporting Information sources with all referenced figures |

## Model weights

All three ensembles are included:

- **Primary stability-constant/selectivity study:** 25 checkpoints for the selected five-fold, five-member ensemble in `artifacts/checkpoints.7z`. The archive also contains the remaining checkpoints from the fixed candidate-model grid.
- **BigSolDB:** 25 checkpoints in `external_validation/weights/bigsoldb/`.
- **Liu extraction dataset:** 25 checkpoints in `external_validation/weights/lanthanide/`.

The 50 external checkpoints are direct Git LFS files. The primary checkpoints are packaged in a Git LFS archive. Fetch LFS content before attempting inference:

```bash
git lfs install
git lfs pull
```

## Quick verification

Run commands from the repository root with Python 3.11.

Check the integrity of the external package, all 50 external checkpoints, fixed predictions, fold identities, and principal numerical results:

```bash
python external_validation/verify.py
```

Recompute the external retention analyses and 2,000-replicate bootstrap procedures from the fixed predictions, then compare the regenerated outputs with the packaged references:

```bash
python external_validation/verify.py --recompute
```

Check that the main manuscript and Supporting Information agree with the canonical tables, cited references, figures, and checkpoint inventory:

```bash
python scripts/verify_submission.py
```

The external checks do not require model retraining. The fast check requires NumPy and pandas but not PyTorch.

## Full fixed-prediction recomputation

To write a separate fresh set of external-analysis outputs without overwriting the canonical package:

```bash
python external_validation/evaluate.py all --output results/external_validation_reproduction
```

The final decision-level and robustness analyses have dedicated entry points:

```bash
python scripts/evaluate_task_level_decision_value.py
python scripts/evaluate_crossfitted_task_coverage.py
python scripts/evaluate_factor_two_group_enrichment.py
python scripts/evaluate_molecular_entity_group_bootstrap.py
python scripts/evaluate_dependence_aware_bootstrap.py
python scripts/evaluate_external_acquisition.py
python scripts/render_publication_main_figures.py
```

These commands use packaged predictions and canonical result tables. Consult each script's command-line help for output locations and optional settings. The acquisition analysis replays selection on fixed held-out data; it does not generate new experimental measurements.

## Primary-study reproduction

Install the evaluation dependencies and unpack the archived artifacts:

```powershell
python -m pip install -r requirements.txt
powershell -File scripts/unpack_artifacts.ps1
python scripts/evaluate.py
python scripts/evaluate.py --from-predictions
```

To repeat primary-data preparation and model training instead:

```powershell
python -m pip install -r requirements-gpu.txt
python scripts/prepare_data.py
python scripts/train.py
python scripts/evaluate.py
```

The primary model is a five-member heteroscedastic MLP ensemble using RDKit descriptors and Monte-Carlo dropout at inference. Training the full candidate grid is computationally expensive and expects a suitable GPU; fixed-prediction verification does not.

For Windows development, import PyTorch before RDKit and set `PYTHONPATH` to `src`:

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:CUDA_MODULE_LOADING = "LAZY"
$env:PYTHONUTF8 = "1"
$env:MPLBACKEND = "Agg"
```

## External source data and retraining

The fixed prediction tables are sufficient for the reported external evaluations. Original source files are required only to repeat curation, training, or checkpoint-inference verification:

- **BigSolDB v2.2:** https://doi.org/10.5281/zenodo.22648301
- **Liu extraction dataset:** supporting workbook from Liu et al., https://doi.org/10.1021/jacsau.2c00122

Raw source downloads are intentionally not committed. Preparation, strict checkpoint loading, inference verification, and optional retraining are documented in [`external_validation/README.md`](external_validation/README.md).

## Manuscript sources

`JCIM_tex/` contains two independent Overleaf-ready documents:

- `main/main.tex`, `main/references.bib`, and five main figures;
- `si/si.tex` and ten Supporting Information figures.

See [`JCIM_tex/README.md`](JCIM_tex/README.md) for upload instructions. Local build products and caches are excluded from the submission package.

## Citation and license

See `CITATION.cff` for current metadata. The ChemRxiv record refers to v1 and does not include the subsequent revisions described above.

The code and original repository content are released under the MIT License; see `LICENSE`. External datasets remain subject to their original licenses and citation requirements.
