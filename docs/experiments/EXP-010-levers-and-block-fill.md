# EXP-010: Enhancement levers; contiguous block fill (R6)

- **Date:** 2026-12-09/10 (S007)
- **Code:** prototypes `docs/experiments/prototypes/exp010_levers.py` (all levers), `exp010_diag_walking.py` (lever 4 diagnosis), `exp010_stress_cmp.py` (EXP-008 scenarios per named config); shipped option `OffsetConfig.fill_block` / `fill_min_density`; harness `uv run poe fakephones` (`docs/reports/results/fakephones.json`).
- **Decision:** [ADR-019](../decisions/ADR-019-block-fill-and-gate.md) · **Task:** [T-030](../archive/tasks-closed/T-030-block-fill.md), [T-031](../archive/tasks-closed/T-031-release-r6.md)

## Questions
Can any of EXP-009's four enhancement levers beat R5 under the adoption rule?

**Adoption rule (S007, decided before any run):** LODO mean ≥ 97.58 % (R5 97.68 − 0.1), at least +1 pp on one fake-phone cell, and no cell worse by more than 1 pp. Augmentation is judged on LODO only: it trains on the kind of perturbation the harness scores, so its fake-phone gains would be circular.

## Results (fake phones: mean over 30 phones; LODO = real devices)
| Lever | Variant | LODO mean | big natural / walking | small natural / static / walking | Verdict |
|---|---|---|---|---|---|
| — | R5 baseline | 97.68 | 95.5 / 84.7 | 88.9 / 83.7 / 84.6 | — |
| 1 Sit/Stand stage 2 | top-60 F, C=10 | 97.39 | 95.7 / 84.7 | 89.6 / 85.3 / 84.6 | ❌ LODO |
| | top-30 / top-120 / C=100 | 96.82 / 96.57 / 97.27 | ≈ | ≈ | ❌ LODO |
| 2 small-offset corrector | class-conditional 2nd pass | 97.68 | 95.6 / 84.6 | 90.9 / 86.1 / 85.3 | ❌ smaller than fill, doubles the per-sample work |
| 3 augmentation | \|d\| 1-5 / 1-15 | 96.46 / 70.86 | — | — | ❌ LODO |
| 4 gate only | R5 + gate 0.15, no fill | 97.68 | 95.5 / 92.0 | 88.9 / 83.7 / 83.9 | ✅ big walking, but small walking worst phone 24 → 16 % |
| 2 **block fill** | fill, gate 0.1 | 97.71 | 95.8 / 86.4 | 92.3 / 89.6 / 91.0 | ✅ |
| 2+4 **block fill** | **fill, gate 0.15 (R6)** | **97.71** | **95.8 / 92.2** | **92.3 / 89.6 / 91.0** | ✅ shipped |

Gate 0.20 gave the same numbers as 0.15. Controls (no shift) are identical for every fill variant.

## Lever 4 diagnosis (why walking-only folders failed)
On every failing big-offset phone the block lay in features ~260-500. The corrector fired on 100 % of the records but caught only part of the block: features with a wide natural spread never leave the envelope. The leftover shift gave gate scores of 0.106-0.109 (gate 0.1), the gate opened per-device statistics, and a one-activity folder collapsed (33-39 %). With the gate forced shut those phones scored 60-86 %. **Attribution (ablation):** the looser gate is what fixes big-offset walking folders (84.7 → 92.0 % on its own). The fill barely changes per-record correction on big blocks (2.5 → 2.3 still-shifted features per record), but on small blocks it cuts them from 7.0 to 1.6. So the fill fixes small offsets (88.9 → 92.3 %), and it also removes the looser gate's one side effect (small-offset walking 83.9 → 91.0 %). Both are needed.

## The density guard
The first fill (no guard) regressed on the EXP-008 stress scenarios: generic affine (2 sd) 97.4 → 90.2, drift 2 sd 94.2 → 78.8. Scattered carriers were joined into one huge span. Carrier density (carriers / span) separates the two cases cleanly:

| Shift | density, 5th-95th percentile |
|---|---|
| block phones, real-style blocks | 0.75-1.00 |
| generic affine / drift devices | 0.01-0.07 (one tail at 0.45) |

The guard fills only at density ≥ 0.5, the midpoint, chosen before re-running anything.

## Stress suite, guarded fill (EXP-008 scenarios)
| Scenario | R5 | R6 |
|---|---|---|
| block +5 on 0-100 | 77.4 | 97.6 |
| drift, 1 sd | 86.1 | 90.7 |
| drift step, 1 sd | 75.8 | 78.7 |
| generic affine, 2 sd | 97.4 | 97.0 |
| 4 devices (val + 2 generic) | 97.8 | 97.7 |
| every other scenario | = | = or +0.1 |

## Speed (same laptop, holdout, 3 alternating runs)
R5 1.07-1.13 ms/sample, R6 1.10-1.16 ms/sample (first R6 run 1.36: cold start). No regression.

## Limits
- Every candidate is scored on the same 721 validation rows, phones and folder shapes (EXP-009 caveat). R6 wins on mechanisms explained above, and LODO (real devices) did not drop.
- ADR-018: the real device perturbation is only approximately a constant block offset, so fake phones are a stress test, not ground truth.
