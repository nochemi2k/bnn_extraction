# Protocol: Training-group error

- For each outer fold, the fitted five-member heteroscedastic ensemble predicts `train_idx + val_idx`. A training group receives its ordinary, unregularized RMSE; every group with at least one row receives a score.
- Fresh inference is gated by reproduction of outer-test `y_pred` at absolute tolerance `1e-5` before outer-training predictions are accepted. No retraining or substitute predictions are used.
- The common outer-test population contains groups with at least three rows and an available training score. Unseen groups are excluded for every criterion, never imputed.
- Criteria are training-group error, predictive uncertainty, support, Tanimoto distance, and Mahalanobis distance. Support is negated for ranking. Retention is floor-based at 25%, 50%, and 75%; full retention keeps every group.
- Random controls use 500 draws. Confidence intervals use 2,000 molecular-entity bootstrap replicates with seed 20261222 and dataset-major, outer-minor random-generator consumption.
- `training_group_scores.csv.gz` is sufficient to recompute all reported evaluations on CPU. The larger row-level training predictions are intentionally not redistributed.
