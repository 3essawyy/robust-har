# Module: features

- **Owner:** Ahmed Moselhi
- **Status:** Implemented (used by the HARPipeline, R1-R6; R7 selects features by fixed blocks in `models/lean.py`)
- **Code:** `src/robust_har/features/`: `selection.py`, `reduction.py`
- **ADRs:** [ADR-006](../decisions/ADR-006-feature-selection.md)

## Responsibility
Choose which standardized features reach the classifier (selection) and optionally project them (reduction). Fitted on training data only.

## Interfaces
| Direction | Interface | Contract |
|---|---|---|
| Provides | `FeatureSelector(SelectionConfig).fit(Z, y).transform(Z)`; `support_`, `scores_` | `anova` (threshold or top-k), `mutual_info` (top-k), `none` |
| Provides | `Reducer(ReductionConfig).fit/transform` | `none`, `pca`, `lda` |

## Internal design
ANOVA F = between-class variance / within-class variance per feature (univariate Fisher criterion). It is computed after standardization and clipping, so a calibration offset does not change it. The noise block (65-265) scores far below the rest, so a threshold separates it with a wide margin.

| Key | Default | Shipped in R1-R6 |
|---|---|---|
| `method` | `anova` | `anova` |
| `threshold` | 50 | **100** ([EXP-004](../experiments/EXP-004-tuning.md)) |
| `k` | None | None |
| `min_variance` | 1e-8 | constant features always dropped |

**R7 instead:** fixed blocks (keep 0-14 and 266-560, row-centre 15-64, drop 65-265), which agrees with what ANOVA drops but needs no fit ([models](models.md)).

## Tests
`tests/test_features.py` (noise block dropped on synthetic data; top-k; error when nothing survives; reducer shapes).

## Known limitations
Univariate: a feature useless alone but useful jointly is dropped. Mutual information keeps noise-block features and scored worse ([EXP-003](../experiments/EXP-003-ablation.md)). PCA keeps high-variance directions, and the device offset *is* high variance.
