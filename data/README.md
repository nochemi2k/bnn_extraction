# Data snapshots

| Archive | Original source | Processed study data |
|---|---|---|
| `stability_constants.zip` | Critical Materials Institute train/validation/test tables | 43,388 stability rows and 88,525 matched selectivity rows; RDKit and Chemprop features; ligand-disjoint splits |
| `bigsoldb_v2_2.zip` | Three BigSolDB v2.2 source tables | 119,043 curated rows; 1,581 solutes; 72 solvents; fold arrays and solute-disjoint splits |
| `liu_extraction.zip` | Liu et al. supporting workbook | 6,298 metal-pair rows; 76 ligands; 114 condition cells; fold arrays and ligand-disjoint splits |

Each ZIP stores `raw/`, `processed/`, and dataset metadata beneath a single dataset directory. Numerical fold arrays use compressed NPZ. Original workbook and CSV source tables are preserved unchanged inside their respective archives.

Retrieve archived content before extraction:

```bash
git lfs install
git lfs pull
```

Then use `python code/prepare_data.py --dataset NAME` for CRC-checked, path-safe extraction. `SHA256SUMS` verifies archive integrity. Extracted directories are intentionally untracked to avoid storing every table twice.

These are study snapshots, not substitutes for the original datasets. Cite all sources listed in the root README and comply with their original terms.
