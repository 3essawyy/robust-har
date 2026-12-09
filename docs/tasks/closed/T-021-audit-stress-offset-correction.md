# T-021: Audit, stress suite and per-sample offset correction (v2)

- **Status:** Done
- **Phase:** M1
- **Modules:** [preprocessing](../../modules/preprocessing/README.md), [models](../../modules/models/README.md), [experiments](../../modules/experiments/README.md)
- **Requirements:** REQ-P2, REQ-M5, REQ-M7, REQ-G1
- **Depends on:** T-015
- **ADRs:** [ADR-014](../../decisions/ADR-014-per-sample-offset-correction.md)
- **Session:** [S004](../../sessions/2026-11-16-S004-audit-stress-offset-correction.md)
- **Experiments:** [EXP-008](../../experiments/EXP-008-audit-and-stress.md)
- **Branch / PR:** `exp/T-021-audit-lodo-stress` / PR #4

File written after the fact (T-026) from the S004 log and EXP-008; the work itself is recorded there.

## Goal
Re-audit the data and the S003 approach, build stress scenarios that look like plausible hidden-test folders, and fix what breaks.

## Outcome
- The released device shift was one constant offset on a block of features (+10 on 0-100 in the v1 release).
- The S003 model collapsed on skewed activity mixes (12-65 %). v2 (per-sample offset correction + training statistics, batch z-scoring behind a gate) scores 93-100 % on them and 97.4 % on validation.
- Absorbed [T-017](T-017-outlier-robust-device-stats.md): 20 % outliers 86 % to 97 %.

## Explain it (code-defense prep)
See [ADR-014](../../decisions/ADR-014-per-sample-offset-correction.md) (why) and `src/robust_har/preprocessing/offset.py` (how). The numbers above are from the v1 dataset and are re-measured on dataset v2 in [T-022](../open/T-022-retune-lodo-speed.md).
