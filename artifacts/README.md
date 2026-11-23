# Packed primary-study artifacts (Git LFS)

Large primary-study working trees are stored as 7z archives under `artifacts/` and tracked with Git LFS. Their unpacked directories are gitignored. The two external studies are packaged separately under `external_validation/` with 25 BigSolDB and 25 Liu extraction checkpoints.

## Weights and predictions

| Archive | Unpack target | Purpose |
|---|---|---|
| `checkpoints.7z` | `checkpoints/active/` | Primary model-grid checkpoints, including all 25 members of the selected five-fold, five-member ensemble |
| `cv_predictions.7z` | `results/cv_predictions/` | Fixed primary fold predictions for evaluation without re-inference |
| `checkpoints_ad_hoc.7z` | `checkpoints/ad_hoc_comparison/` | Fold-matched DS1 weights for the composed-versus-direct comparison |
| `ad_hoc_foldmatched_results.7z` | `results/downstream_cv/ad_hoc_selectivity_foldmatched/` | Composed-model metrics without retraining |
| `ad_hoc_foldmatched_features.7z` | `data/processed/features/ad_hoc_foldmatched/` | Features for the fold-matched Chemprop comparison |

`checkpoints.7z` contains 340 candidate-grid checkpoints in total. The 25 selected workhorse checkpoints are a subset; the remaining files preserve the fixed model-selection record and are not all required for the selected-model analysis.

## Derived data and row-level results

| Archive | Unpack target | Purpose |
|---|---|---|
| `data_processed.7z` | `data/processed/` tables | Primary training/evaluation without repeating data preparation |
| `data_features.7z` | `data/processed/features/` | RDKit and Chemprop features for training and re-inference |
| `ad_retention_scores.7z` | `results/downstream_cv/ad_retention/` | Row-level applicability-criterion scores |
| `downstream_rowlevel.7z` | `results/downstream_cv/` | Row-level inputs for downstream summaries |

Small canonical CSV/JSON summaries remain directly readable in `results/`. Exact fold definitions remain in `data/splits/`.

## Unpack after cloning

```powershell
git lfs install
git lfs pull
powershell -File scripts/unpack_artifacts.ps1
```

For a selective download:

```powershell
git lfs pull -I artifacts/checkpoints.7z
git lfs pull -I artifacts/data_features.7z
```

Every archive stores paths relative to the repository root and extracts into that root. Do not extract an archive directly into `checkpoints/`, which would create a nested `checkpoints/checkpoints/` tree. The unpacking script rejects files smaller than 1 KB so that an unfetched LFS pointer is not mistaken for an archive.
