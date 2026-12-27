# Fixed outer-test predictions

Each study has five `fold*.csv.gz` tables. Concatenating them yields one prediction for every outer-test record under the ligand-disjoint or solute-disjoint protocol. Gzip CSV is readable by pandas, R, and standard data-analysis tools.

## Core fields

| Field | Meaning |
|---|---|
| `fold_id` | Outer-fold identifier |
| `y_true` | Observed target |
| `y_pred` | Ensemble-mean prediction |
| `sigma_total` | Total predictive standard deviation |
| `lower_90`, `upper_90` | Nominal 90% prediction-interval limits, where included |

The principal stability-constant table provides `sigma_total` and 90% interval limits. BigSolDB and Liu tables provide the variance decomposition below.

| Field | Meaning |
|---|---|
| `var_aleatoric` | Aleatoric predictive variance |
| `var_epistemic_within` | Within-member epistemic variance |
| `var_epistemic_between` | Between-member epistemic variance |
| `var_epistemic_total` | Total epistemic variance |
| `var_total` | Total predictive variance |
| `sigma_*` | Standard deviations corresponding to variance fields |

Variance components are not identical across every collection. The fold-local descriptor-schema sensitivity tables include the full decomposition, interval limits, and schema metadata.

## Identifiers and applicability variables

- **Stability-constant dataset:** `record_id`, `row_id`, `ligand_smiles`, `metal_species_pair`, `family`, and `pair_id`.
- **BigSolDB v2.2:** `record_id`, `cohort_index`, `solute_smiles`, and `solvent_smiles`.
- **Liu extraction dataset:** `pair_id`, `condition_id`, `ligand_id`, and `metal_pair`.

Fingerprint distances include `tanimoto_*`; descriptor-space distances include `mahalanobis_*` and, where available, `euclidean_*`. Larger distances indicate greater separation from the corresponding training reference.

Training-support counts are `n_training_ligands_for_pair` for stability/selectivity, `training_solute_support` for BigSolDB, and `metal_pair_training_ligands` for Liu. Additional seen-context indicators and support counts are dataset-specific.

For BigSolDB, `dummy_pred` is the outer-training solvent mean with global-mean fallback. For Liu, it is the outer-training metal-pair mean with global-mean fallback.

## Prediction collections

| Path | Contents |
|---|---|
| `stability_constants/fold*.csv.gz` | Principal stability/selectivity predictions |
| `stability_constants/applicability/fold*.csv.gz` | Row-level applicability scores accompanying those predictions |
| `stability_constants/fold_local_descriptor_sensitivity/fold*.csv.gz` | Sensitivity predictions for the fold-local descriptor-schema control |
| `bigsoldb_v2_2/fold*.csv.gz` | BigSolDB fixed outer-test predictions |
| `liu_extraction/fold*.csv.gz` | Liu extraction fixed outer-test predictions |

Sensitivity predictions are a separate control, not replacements for the principal predictions. These CSV.GZ files are the authoritative basis for independent visualizations and secondary analyses. `SHA256SUMS` covers every distributed prediction file.
