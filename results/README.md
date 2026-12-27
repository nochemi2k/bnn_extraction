# Canonical results

These tables are the packaged numerical outputs used for comparison with the manuscript. They can be inspected directly; regeneration is optional.

## Main results

| Study or analysis | Starting point |
|---|---|
| Stability-constant dataset | [`stability_constants/cv_metrics/fold_metric_summary.csv`](stability_constants/cv_metrics/fold_metric_summary.csv) |
| Training-only nested model selection | [`stability_constants/nested_selection/selection_by_outer_fold.csv`](stability_constants/nested_selection/selection_by_outer_fold.csv) |
| BigSolDB v2.2 | [`bigsoldb_v2_2/full_metrics_by_fold.csv`](bigsoldb_v2_2/full_metrics_by_fold.csv) |
| Liu extraction dataset | [`liu_extraction/main_text_evaluation/full_metrics_by_fold.csv`](liu_extraction/main_text_evaluation/full_metrics_by_fold.csv) |
| Group-wise retention and decision-level evaluation | [`cross_study/task_level_decision_value/fixed_coverage_summary.csv`](cross_study/task_level_decision_value/fixed_coverage_summary.csv) |
| Fold-local descriptor-schema sensitivity analysis | [`stability_constants/fold_local_descriptor_sensitivity/prediction_comparison.csv`](stability_constants/fold_local_descriptor_sensitivity/prediction_comparison.csv) |

## Supporting analyses

| Path | Contents |
|---|---|
| `cross_study/structural_distinctness/` | Structural-similarity-stratified retention and outer-test metrics |
| `cross_study/source_heterogeneity/` | Experimental-source heterogeneity and matched-population contrasts |
| `cross_study/training_group_error/` | Seen-context training-group historical error and eligibility audits |
| `cross_study/dependence_aware_bootstrap/` | Molecular-entity and group-cluster bootstrap intervals |
| `cross_study/external_acquisition/` | Candidate-acquisition replay on fixed data |
| `reference/applicability/` | Independent numerical targets for cross-analysis verification |

The external case-study directories also contain uncertainty retention, conditional diagnostics, bootstrap results, and dataset-specific matched-condition analyses. Analysis protocols are stored beside their results where applicable.

## Stability-constant records

- `stability_constants/stage1/`: source-data audits, replicate summaries, and composition tables.
- `stability_constants/canonical/`: research-table composition, feature decisions, and model-comparison summaries.
- `stability_constants/model_audit/`: candidate inventory, eligibility, and uncertainty schemas.
- `stability_constants/downstream_cv/`: execution status for the historical candidate grid.

These are provenance and model-selection records, not additional primary result sets.

## Reproduction

`python code/evaluate.py --dataset all --from-predictions` recomputes the principal metrics without changing canonical results. Other evaluation scripts write regenerated files to ignored `results/reproduction/` directories and compare them with the packaged tables.

Nested selection is reproduced from compressed row-index manifests, fixed configuration, and inner-metric records. Training-group evaluation uses compressed group-level RMSE records rather than redistributing larger outer-training prediction tables.

Large tables and index manifests use standard gzip compression (`.csv.gz` or `.json.gz`). Numerical comparisons use explicit tolerances rather than compressed-file text identity.
