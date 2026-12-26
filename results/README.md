# Reference scientific results

These are canonical outputs for inspection and numerical comparison, not inputs that must be regenerated before use.

- `stability_constants/`: cross-validated metrics, selected-model audit, stability/selectivity composition, downstream decision summaries, `nested_selection/`, and the fixed-model `fold_local_descriptor_sensitivity/` analysis.
- `bigsoldb_v2_2/`: fold metrics, uncertainty retention, conditional diagnostics, and bootstrap results.
- `liu_extraction/`: principal evaluation outputs plus extraction-specific context and matched-condition analyses.
- `cross_study/task_level_decision_value/`: group-level reliability, error-tolerance coverage, and factor-of-two analyses.
- `cross_study/dependence_aware_bootstrap/`: ligand-, entity-, and group-cluster uncertainty intervals.
- `cross_study/external_acquisition/`: fixed-data candidate-acquisition replays; these are not prospective experiments.
- `cross_study/structural_distinctness/`: inner-derived structural strata, outer-test metrics, and retention results.
- `cross_study/source_heterogeneity/`: provenance-stratified diagnostics and matched-population criterion contrasts.
- `cross_study/training_group_error/`: compact outer-training group scores, applicability evaluations, population audits, and inference provenance.
- `reference/applicability/`: small independent numerical targets used by the cross-analysis verifier.

## Reproduction conventions

`code/evaluate.py --dataset all --from-predictions` recomputes the principal metrics without changing canonical results. The integrated nested-selection, structural, source-heterogeneity, and training-group evaluation scripts write regenerated files to ignored `results/reproduction/` directories by default and compare them numerically with the canonical tables.

Nested selection is reproducible from compressed row-index manifests, fixed configuration, and inner-metric records; raw inner-fold predictions and model-fitting artifacts are not required for the selection audit. Training-group evaluation uses compressed group-level RMSE records rather than redistributing the larger outer-training prediction tables.

Large tables and index manifests use standard gzip compression (`.csv.gz` or `.json.gz`), readable across Python, R, and other scientific environments. New result collections include a concise `PROTOCOL.md` and `SHA256SUMS` inventory where applicable. Small last-bit formatting differences can occur when compressed CSV files are parsed with different numerical-library versions; scientific comparisons use explicit numerical tolerances rather than CSV text identity.
