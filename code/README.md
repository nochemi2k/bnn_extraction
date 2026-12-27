# Code guide

Run all commands from the repository root. The three studies share model training, uncertainty aggregation, applicability criteria, and evaluation logic; dataset-specific modules handle source parsing, targets, features, and splits.

## Main entry points

| Command | Purpose |
|---|---|
| `python code/prepare_data.py --dataset NAME` | Extract a preserved data snapshot; `--rebuild` repeats source curation |
| `python code/train.py --dataset NAME` | Retrain the selected five-member heteroscedastic MLP ensemble |
| `python code/evaluate.py --dataset all --from-predictions` | Recompute principal metrics from fixed outer-test predictions |

Dataset names are `stability_constants`, `bigsoldb_v2_2`, and `liu_extraction`. Add `--verify-prediction-checksums` to the evaluation command for an integrity check.

## Source map

| Path | Contents |
|---|---|
| `prepare_data.py`, `train.py`, `evaluate.py` | Public command-line entry points |
| `uq_remake/data/prepare_data.py` | Stability-constant/selectivity source curation and research-table construction |
| `uq_remake/data/rdkit_features.py` | RDKit descriptor generation |
| `uq_remake/models/uq_tabular.py` | Heteroscedastic and Monte Carlo dropout tabular models |
| `uq_remake/training/` | Fixed training protocol, seeds, historical grid execution, and model audit |
| `uq_remake/metrics/` | Point, uncertainty, interval, fold, and cross-validation metric definitions |
| `external_validation/bigsoldb.py` | BigSolDB preparation, training, and inference adapter |
| `external_validation/lanthanide.py` | Liu extraction preparation, training, and inference adapter |
| `external_validation/evaluate.py` | Fixed-prediction evaluation for the two external case studies |
| `analysis/applicability_common.py` | Shared applicability and retention helpers |

Module and model identifiers are code-level names. In publication terminology, the three studies are the Stability-constant dataset, BigSolDB v2.2, and the Liu extraction dataset.

## Analysis commands

| Analysis | Command |
|---|---|
| Training-only nested model selection (SI S4.6) | `python code/analysis/evaluate_nested_selection.py select` |
| Nested-selection verification | `python code/analysis/verify_nested_selection.py --skip-downstream` |
| Fold-local descriptor-schema sensitivity analysis (SI S3.4) | `python code/analysis/fold_local_descriptor_sensitivity/verify.py` |
| Structural-similarity-stratified retention (SI S7.7) | `python code/analysis/evaluate_structural_distinctness.py` |
| Experimental-source heterogeneity analysis (SI S8.6) | `python code/analysis/evaluate_source_heterogeneity.py` |
| Seen-context training-group historical error (SI S11.4) | `python code/analysis/evaluate_training_group_error.py evaluate` |
| Training-group evaluation verification | `python code/analysis/verify_training_group_error.py` |
| Group-wise retention and decision-level evaluation (SI S11) | `python code/analysis/evaluate_task_level_decision_value.py` |
| Cross-fitted coverage | `python code/analysis/evaluate_crossfitted_task_coverage.py` |
| Factor-of-two group compliance | `python code/analysis/evaluate_factor_two_group_enrichment.py` |
| Molecular-entity and group bootstrap contrasts | `python code/analysis/evaluate_molecular_entity_group_bootstrap.py` |
| Dependence-aware cluster-bootstrap inference | `python code/analysis/evaluate_dependence_aware_bootstrap.py` |
| Candidate-acquisition replay | `python code/analysis/evaluate_external_acquisition.py` |
| Cross-analysis consistency verification | `python code/analysis/verify_applicability_diagnostics.py` |

Most evaluation scripts write regenerated tables to ignored `results/reproduction/` directories and compare them with canonical results. Analysis-specific protocols beside the results define populations, metrics, and tolerances.

Nested selection uses three ligand-disjoint inner folds within each outer-training partition. Packaged indices, configuration, and inner-metric records reproduce the selection without raw inner-fold predictions. `evaluate_nested_selection.py inner` and `outer-fit` provide optional candidate refitting and selected-model checks; `evaluate_training_group_error.py run-all` adds fresh checkpoint inference. These routes are computationally expensive and are not required for fixed-prediction evaluation.
