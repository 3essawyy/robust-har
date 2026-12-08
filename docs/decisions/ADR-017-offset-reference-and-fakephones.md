# ADR-017: Clean device as the offset-correction reference; LODO + fake phones as the selection criterion

- **Status:** Accepted (user, S006 grill-me)
- **Date:** 2026-12-08
- **Session:** [S006](../sessions/2026-12-08-S006-v2-baseline-fakephones.md)
- **Related:** T-022, [EXP-009](../experiments/EXP-009-v2-baseline-fakephones.md), [ADR-014](ADR-014-per-sample-offset-correction.md), [ADR-015](ADR-015-dataset-v2-and-validation.md) §5 (resolves the pool-vs-align question)

## Context
- The per-sample offset corrector (ADR-014) measures each record's residual against a **reference device**. The code took `np.unique(devices)[0]`, the first name in alphabetical order. On dataset v2 that is **Device_A**, which itself carries +12.5 on features 15-135.
  - Seen from A, a clean record already has a −12.5 residual on 15-135.
  - A new device with a second shifted block therefore shows **two residual levels**. The agreement check (MAD) rejects that, and the offset is left in.
- ADR-015 left open whether to pool raw A+B or to align both devices to one reference.
- Leave-one-device-out (LODO) has only two folds, both at 97.7 %. Differences below about 0.5 pp (≈ 18 of 3605 rows) cannot be told apart from noise.
  - Both folds train on a single device, so LODO cannot see the reference choice at all.
- The old stress suite only shifts fixed blocks (0-100, 240-339).

## Decision
1. **`PipelineConfig.offset_reference`** names the calibration device. The shipped config uses `"Device_B"` (the clean device). If the named device is absent from a fit (e.g. a LODO fold without it), the first device is used.
2. **Gate stays at 0.1.** C = 100, F ≥ 100 and clip ±3 are unchanged: the sweep found no better trade-off (EXP-009).
3. **Selection criterion = LODO + fake phones** (`uv run poe fakephones`). A fake phone is the clean device's validation rows with one constant offset on one random contiguous block.
   - It is scored in six folder shapes: natural mix, static only, Sit+Stand only, walking only, 30 rows, and mixed with the other device.
   - Results are reported for three groups: **control** (no shift), **big** (\|offset\| ≥ 5, like the real devices: the headline) and **small** (\|offset\| < 5, a stress column).
4. **Raw pooling without correction is rejected.**

## Alternatives considered
| Option | Why not |
|---|---|
| Keep reference = first device (A) | Worse than B on every folder shape (EXP-009): static-only 71.2 vs 91.4 %, Sit+Stand-only 61.9 vs 89.3 % |
| Pool raw A+B, per-device z-scoring only | 97.4 % on a natural mix, but 31 % walking-only and 50 % Sit+Stand-only: the class-mix trap from EXP-008, again on v2 |
| Correction + always the device's own statistics (no gate) | Same skew failure (walking-only 31.8 %) |
| Tune on LODO only | Two folds, both at the ceiling; would fit noise |
| Gate 0.02-0.05 / ≥ 0.2 | Lower hurts walking-only folders (65.7-74.9 % vs 84.6 %); higher lets small offsets through (worst phone 0-28 %) |

## Consequences
- The shipped model's predictions change; LODO is unchanged (97.67 / 97.70 %) by construction.
- Known weak spots, all enhancement levers:
  - small offsets (natural mix 88.9 %, worst 74.9 %);
  - walking-only folders with a big offset (84.7 %, worst 33.6 %);
  - Sit↔Stand (the control's Sit+Stand-only folder is 93.1 %).
- The fake phones only test one-block offsets. A device with gains or drift is outside them (EXP-003's warning about simulated shifts still applies).
