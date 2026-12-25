# Protocol: Nested model selection

- Eleven fixed candidates are compared on three ligand-disjoint inner folds within each of five outer-training partitions. Outer-test outcomes do not enter selection.
- The compressed index contains zero-based inner row indices. Early-stopping groups, preprocessing, seeds, and selection rules are defined in configs/nested_selection_full11.json; raw inner predictions are not required to reproduce the reported selection.
- Eligibility requires complete native uncertainty, PICP90 in [0.85, 0.95], and nine-level ACE at most 0.10. Pareto objectives are pair RMSE, absolute PICP90 deviation from 0.90, and ACE, with front-only min-max normalization.
- The selected heteroscedastic five-member ensemble is the same on all five folds; packaged outer predictions therefore match the fixed held-out predictions exactly.
