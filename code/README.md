# Scientific code

The three studies share model training, uncertainty aggregation, applicability criteria, and evaluation logic. Dataset-specific modules contain only source parsing, curation, target construction, features, and split definitions.

- `prepare_data.py --dataset NAME`: extract the preserved snapshot; `--rebuild` repeats curation.
- `train.py --dataset NAME`: repeat model training; this is computationally expensive.
- `evaluate.py --dataset all --from-predictions`: recompute metrics from fixed predictions without training.
- `uq_remake/`: shared models, metrics, data processing, and stability-constant training protocol.
- `external_validation/`: BigSolDB and Liu preparation/training adapters and fixed-prediction evaluation.
- `analysis/`: reported group-level, acquisition, coverage, and dependence-aware analyses.

Dataset names are `stability_constants`, `bigsoldb_v2_2`, and `liu_extraction`. Internal model identifiers such as `DS2_RDKIT_MLPENS5_HETERO` are immutable artifact identifiers, not additional dataset names.
