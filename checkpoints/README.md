# Selected model checkpoints

| Archive | Ensemble | Contents |
|---|---|---|
| `stability_constants.zip` | `DS2_RDKIT_MLPENS5_HETERO` | 5 folds × 5 members = 25 models, with metadata and heteroscedastic diagnostics |
| `bigsoldb_v2_2.zip` | Five-member heteroscedastic MLP ensemble with MC dropout | 5 folds × 5 members = 25 weight checkpoints |
| `liu_extraction.zip` | Five-member heteroscedastic MLP ensemble with MC dropout | 5 folds × 5 members = 25 weight checkpoints |

There are **75 selected checkpoints** in total. Candidate-grid and superseded checkpoints are not redistributed. Each archive includes a manifest with per-file sizes and SHA-256 hashes; `SHA256SUMS` verifies the archives themselves.

After `git lfs pull`, use standard ZIP tools or `code/dataset_io.py` to extract an archive. Loading PyTorch checkpoints requires a compatible PyTorch version. The 50 external checkpoints also support strict numerical inference verification with `python code/external_validation/verify_weights.py --device cuda`; CPU loading alone does not establish bitwise equivalence to the original CUDA MC-dropout predictions.
