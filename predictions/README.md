# Held-out predictions

Each dataset has five `fold*.csv.gz` tables. Concatenating them yields one prediction for every outer-test record; fold assignments are disjoint according to the study protocol. Gzip CSV is directly readable by pandas, R, Python, and standard spreadsheet/data-analysis tools without a bespoke decoder.

Common scientific fields include:

- `fold_id`, record identifiers, and chemical/context identifiers;
- `y_true`: observed target;
- `y_pred`: ensemble mean prediction;
- `var_aleatoric`, `var_epistemic_within`, `var_epistemic_between`, `var_epistemic_total`, `var_total`;
- corresponding predictive standard deviations, including `sigma_total`;
- dataset-specific dummy predictions, training-support variables, and similarity or distance scores.

`stability_constants/applicability/fold*.csv.gz` contains the row-level applicability scores used by the stability/selectivity decision analyses. The principal stability predictions use the immutable model identifier `DS2_RDKIT_MLPENS5_HETERO`.

The CSV.GZ files, rather than plotting scripts, are the authoritative basis for independent visualizations and secondary analyses. `SHA256SUMS` covers every distributed prediction file.
