# Module: preprocessing

- **Owner:** Yousef Elnaqieb
- **Status:** Implemented
- **Code:** `src/robust_har/preprocessing/`: `offset.py` (R3-R7), `domain.py`, `clustering.py` (R1-R6)
- **ADRs:** [ADR-004](../decisions/ADR-004-unlabeled-test-time-adaptation.md), [ADR-013](../decisions/ADR-013-small-test-set-fallback.md), [ADR-014](../decisions/ADR-014-per-sample-offset-correction.md), [ADR-017](../decisions/ADR-017-offset-reference-and-fakephones.md), [ADR-019](../decisions/ADR-019-block-fill-and-gate.md)

## Responsibility
Make records from different phones comparable before classification. R7 uses only the **per-sample offset corrector**. The per-device standardization and device discovery serve the HARPipeline (R1-R6). The lean preprocessor of R7 (blocks, row-centring, OOB guard) lives in [models](models.md) with the rest of `lean.py`.

## Interfaces
| Direction | Interface | Contract |
|---|---|---|
| Provides | `OffsetCorrector(OffsetConfig).fit(X_ref)` | learns the reference device's per-feature median and envelope |
| Provides | `.offset_of(x) -> (delta, carriers)` | shared offset of one record and the mask of features it is subtracted from; `(0.0, none)` if no offset |
| Provides | `.transform_one(x)`, `.transform(X)` | corrected copy; row by row, no batch statistics |
| Provides | `DomainStats.fit(X, scaling).transform(X, clip)` | z-score or robust scaling; non-finite → 0 after transform |
| Provides | `DeviceClusterer(ClusterConfig).fit(X, y).partition(X_test)` | discovered devices in a test folder (HARPipeline only) |
| Consumes | NumPy, scikit-learn | |

## Offset corrector (`offset.py`)
**Fit** on the reference device (Device_B, the clean one; [ADR-017](../decisions/ADR-017-offset-reference-and-fakephones.md)):
- `center` = per-feature median;
- `tolerance` = `envelope_factor` (1.5) × 99.9th percentile of `|x - center|` + 1e-6.

**For one record `x`:**
1. Residual `r = x - center` (non-finite → 0).
2. Flag features with `|r| > tolerance`, i.e. further from the median than any training record of that device. Fewer than `min_flagged` (5) → no offset.
3. `delta` = median of the flagged residuals; their MAD must be at most `max_mad_ratio` (0.25) × `|delta|`, i.e. the flagged features **agree** on one offset. Otherwise no offset.
4. Carriers = flagged features within 3 MAD of `delta`.
5. **Block fill** (`fill_block=True`, R6-R7): if the carriers cover at least `fill_min_density` (0.5) of the span between the first and the last one, every feature in that span becomes a carrier. Features with a wide natural spread never leave the envelope but still belong to a shifted block ([EXP-010](../experiments/EXP-010-levers-and-block-fill.md)).
6. Subtract `delta` from the carriers.

| Key | Default | Meaning |
|---|---|---|
| `envelope_factor` | 1.5 | margin on the training envelope |
| `envelope_percentile` | 99.9 | envelope = this percentile of the absolute residual |
| `min_flagged` | 5 | minimum flagged features before an offset is accepted |
| `max_mad_ratio` | 0.25 | agreement test: MAD / \|delta\| |
| `fill_block` | False (R6-R7: True) | correct the whole contiguous block |
| `fill_min_density` | 0.5 | scattered carriers (density ≤ 0.07 measured) are not filled |

**Why per sample:** a folder can be one activity, so folder statistics confuse "different activity" with "different phone". Each record carries enough evidence for a block offset on its own ([ADR-014](../decisions/ADR-014-per-sample-offset-correction.md)).

## Per-device standardization and device discovery (R1-R6)
- **Why it works:** a calibration `a·x + b` per feature has device mean `a·μ + b` and standard deviation `|a|·σ`, so z-scoring with the device's own statistics returns `(x - μ)/σ` (for `a > 0`). It assumes the device has a normal class mix.
- **`DeviceClusterer`:** probe features = the 25 % lowest ANOVA F (activity-independent); robust-z with training statistics → PCA(2) on the test folder → k-means for k = 2..4. A k is accepted only with silhouette ≥ 0.8 and every cluster ≥ max(min_size, 5 % of N). `assign(x)` gives one record's device in the timed loop.
- **Clipping:** standardized values clipped to ±3 (EXP-005).
- **Gate (R3-R6):** see [models](models.md).

## Validation and failure modes
| Failure | Behaviour |
|---|---|
| Scattered or drifting offsets (no agreement) | MAD test fails → record left unchanged |
| Offset smaller than the envelope | not detected (tiny offsets: R7's weak spot, [EXP-011](../experiments/EXP-011-lean-head-to-head-r7.md)) |
| NaN / inf entries | ignored in the residual, left for the lean preprocessor's OOB mask |
| Activities mistaken for devices (R1-R6) | probe features are activity-independent; tested |

## Tests
`tests/test_offset.py` (offset found and removed, scattered offsets ignored, `test_block_fill_*`); `tests/test_preprocessing.py` (affine calibration cancels, clusterer k = 1 on one device); end to end in `tests/test_pipeline.py` and `tests/test_lean.py`.
