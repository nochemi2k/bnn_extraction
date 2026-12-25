# Protocol: Structural distinctness

- Nearest-training-entity similarities use Morgan radius-2, 2048-bit fingerprints for stability constants and BigSolDB, and the released ECFP implementation for the Liu extraction dataset.
- Strata are derived only from inner-validation entity similarities; fixed thresholds are then applied to outer-test entities.
- Stability-constant and Liu retention uses complete decision groups with at least three rows; BigSolDB retention is row-wise. Retained counts are floor-based at 50% coverage.
- Random controls use 500 draws per fold with seed 20261223 + outer. Ranking uses predictive uncertainty only. Empty strata are retained as empty records and are not imputed.
- The summary counts finite retention values in n_folds and all fold records in n_fold_rows. Sparse-stratum results are descriptive.
