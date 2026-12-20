# Reference scientific results

- `stability_constants/`: cross-validated metrics, selected-model audit, stability/selectivity composition, and downstream decision summaries.
- `bigsoldb_v2_2/`: fold metrics, uncertainty retention, conditional diagnostics, and bootstrap results.
- `liu_extraction/`: the same principal evaluation outputs plus extraction-specific context and matched-condition analyses.
- `cross_study/`: task-level decision value, dependence-aware contrasts, and fixed-data candidate-acquisition analyses shared across datasets.

These files are reference outputs, not inputs that must be regenerated before inspection. `code/evaluate.py --dataset all --from-predictions` recomputes the principal metrics without changing them. Scripts in `code/analysis/` regenerate the cross-study outputs from fixed predictions.

Small last-bit formatting differences can occur when compressed CSV files are parsed on different numerical-library versions; scientific comparisons use explicit numerical tolerances rather than CSV text identity.
