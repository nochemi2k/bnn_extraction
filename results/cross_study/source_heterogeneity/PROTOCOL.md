# Protocol: Source heterogeneity

- Sources with at least 30 outer-test rows per fold are reported. Stability-constant provenance is joined through `record_id_x` and `record_id_y`; BigSolDB uses `Source`; Liu extraction uses `reference`.
- Matched-population contrasts use groups with at least three rows and complete scores under all four criteria: predictive uncertainty, training support, Tanimoto distance, and Mahalanobis distance. Support is negated for ranking.
- Retained counts are floor-based, random controls use 500 draws per fold, and every criterion is evaluated on exactly the same population.
- Source identifiers are provenance proxies only. Between-group and within-group associations are descriptive and do not identify causal sources of experimental error.
