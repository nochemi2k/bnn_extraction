# Fold-local descriptor-schema sensitivity

This analysis tests the stability-constant/selectivity model `DS2_RDKIT_MLPENS5_HETERO` when the target-free RDKit descriptor filter is fitted separately on each outer-training partition. Architecture, hyperparameters, seeds, and the five ligand-disjoint folds are fixed. This is not a new model search or external validation.

The original filter uses the concatenated `ligand_smiles` columns from DS1, `m4_external`, and DS2 with repeated rows retained: 132,311 rows and 4,387 unique SMILES. Fold-local selection likewise retains repeated rows but uses only `ds2.iloc[train_idx]`; validation and test rows do not enter selection. Each fold uses a strict subset of the canonical 187 RDKit descriptors and the same 27 non-RDKit columns. There are 181, 179, 179, 181, and 180 RDKit descriptors in folds 0–4, giving input dimensions 208, 206, 206, 208, and 207.

## Fixed-prediction verification

From the repository root:

```bash
python code/analysis/fold_local_descriptor_sensitivity/verify.py
```

This route requires no training. It checks schema and preprocessing structure, original/fold-local test-row alignment, prediction metadata and uncertainty fields, and the 25 member-training records. It independently recomputes row RMSE, pair-averaged RMSE for pairs with at least three rows, PICP90, nine-level ACE, prediction correlation, absolute prediction change, and overlap of the 50%-lowest-uncertainty sets. The report is written to ignored `results/reproduction/fold_local_descriptor_sensitivity/verification.json` by default.

After extracting the stability-constant data, optional reconstruction checks are available:

```bash
python code/prepare_data.py --dataset stability_constants
python code/analysis/fold_local_descriptor_sensitivity/verify.py --rebuild-features
python code/analysis/fold_local_descriptor_sensitivity/verify.py --rebuild-schemas
```

The first additionally rebuilds feature matrices and training-only scalers. The second also repeats descriptor selection from outer-training ligand rows and is more computationally demanding.

## Fixed-model refitting

The complete 25-fit route is optional:

```bash
python code/analysis/fold_local_descriptor_sensitivity/train.py --outer -1 --device cuda
```

Use `--outer 0` through `--outer 4` for individual folds. Each fold contains five heteroscedastic MLP members with hidden layers `[512, 512, 256]`, dropout 0.2, model offset 20, and base seed 42. Seeds follow `model_seed(outer, member, 20, 42, dataset="DS2")`; inference seeds are training seeds plus 11. Validation and test inference use 30 MC-dropout passes. Early stopping, log-variance clamping, and ensemble aggregation use the repository's existing protocol.

New predictions and member metrics go to `results/reproduction/fold_local_descriptor_sensitivity/`; model checkpoints go to `checkpoints/retraining/fold_local_descriptor_sensitivity/`. Both locations are ignored. Packaged predictions and canonical results are not overwritten. A compatible PyTorch environment is required; CUDA is recommended but not part of fixed-prediction verification.

## Packaged results

- `predictions/stability_constants/fold_local_descriptor_sensitivity/`: five outer-test prediction tables.
- `results/stability_constants/fold_local_descriptor_sensitivity/descriptor_selection/`: canonical and fold-specific ordered descriptor schemas and hashes.
- `results/stability_constants/fold_local_descriptor_sensitivity/preprocessing/`: training-only scaler parameters, without imputation.
- `prediction_comparison.csv`: fold values, fold means/SDs, and paired fold-local-minus-original deltas for 41 metrics.
- `prediction_agreement.csv`: per-fold prediction and uncertainty-ranking agreement.
- `bootstrap_comparison.csv`: compact canonical bootstrap contrasts; the fast verifier does not regenerate these resamples.
- `member_train_metrics.csv`: fixed seeds, stopping epochs, validation values, and timings for the 25 original fits.
- `verification.json`: output of the packaged fixed-prediction verification route.

Across these five folds, mean row RMSE changes from 2.0879 to 2.0774, pair-averaged RMSE from 2.0780 to 2.0572, PICP90 from 0.8942 to 0.8949, and nine-level ACE from 0.0509 to 0.0500. Mean prediction correlation is 0.9961 and mean 50%-lowest-uncertainty set overlap is 97.25%. These are results for this fixed-model sensitivity analysis, not evidence of general equivalence or a claim about scientific materiality.

Ordinary recomputed metrics use absolute numerical tolerance. Legacy extreme `relative_factor_*` outputs can approach `1e17`; their verification requires magnitude-aware relative tolerance (`rtol=1e-12`, `atol=1e-10`), not an absolute-only `1e-10` comparison. The compact fast route does not claim to regenerate those legacy downstream tables.
