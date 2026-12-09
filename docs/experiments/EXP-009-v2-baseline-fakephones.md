# EXP-009: Dataset-v2 baseline: offset reference, pool vs align, gate, fake phones (E9)

- **Date:** 2026-12-07/08 (S006)
- **Code:** `src/robust_har/experiments/fakephones.py` (`uv run poe fakephones`); generator `robust_har.evaluation.shift.random_block_phones`; results `docs/reports/results/fakephones.json`. The pool-vs-align and gate comparisons were read-only session scripts that used the same generator and seeds; their numbers are below.
- **Decision:** [ADR-017](../decisions/ADR-017-offset-reference-and-fakephones.md)

## Questions
1. Should the training devices be pooled raw, or aligned to one reference, and to which?
2. Which gate value?
3. What does the shipped pipeline score on unseen devices shaped like the real ones, and where does it break?

## Setup
- Fit on the 80 % split of A + B (ADR-015). Fake phones = clean Device_B validation rows (721) plus one constant offset on a random block. Width is 20-250 features, \|offset\| is 1-15 with random sign, seed 123.
- Six folder shapes:
  - natural mix;
  - static only (classes 3-5);
  - Sit+Stand only;
  - walking only;
  - 30 random rows;
  - mixed with the Device_A validation rows, scored on the fake phone.
- Groups: **control** (offset 0), **big** (\|offset\| ≥ 5, the headline: the real devices had +10 and +12.5), **small** (\|offset\| < 5, stress). Cells are mean / worst phone, in %.

## 1. Reference and pooling (20 phones, all offsets, mean / worst)
| Folder shape | Ref A (old default) | **Ref B** | Pool raw, no correction | Ref B, no gate |
|---|---|---|---|---|
| Natural mix | 92.2 / 77.4 | **92.9** / 74.9 | 97.4 / 97.4 | 93.9 / 74.9 |
| Static only | 71.2 / 39.2 | **91.4** / 54.1 | 56.2 | 53.7 |
| Sit+Stand only | 61.9 / 22.7 | **89.3** / 60.7 | 49.8 | 45.5 |
| Walking only | 72.1 / 28.6 | **84.7** / 33.6 | 31.1 | 31.8 |
| 30 rows | 90.5 / 66.7 | **93.5** / 80.0 | 93.3 | 90.8 |
| Mixed with A | 91.8 / 77.4 | **92.9** / 74.9 | 97.4 | 94.1 |

- **Ref B beats ref A on every shape.**
  - Seen from A, clean rows already carry −12.5 on 15-135.
  - A second shifted block then gives two residual levels, and the agreement check rejects the correction.
  - The ref-A losses are largest on phones whose block is not 15-135 (e.g. start 266, width 203: 50.5 → 60.4 %; start 83, width 202: 77.4 → 96.5 %).
- **Pooling raw rows + per-device z-scoring is perfect on a natural mix and collapses on skewed folders.** This is the class-mix trap found on dataset v1 (EXP-008: 12-65 %).
- Scored on LODO, the reference cannot matter (each fold trains on one device): 97.67 / 97.70 % for refs A and B, and 97.53 / 97.39 % for pooled raw.

### 1b. Is ref B winning only because the phones are made of B rows?
The same 30 phones were rebuilt from **Device_A** validation rows, with A's known +12.5 block (15-135) removed first (residual vs B: −0.016). Big offsets, mean / worst:

| Ref | Natural | Static | Sit+Stand | Walking | 30 rows |
|---|---|---|---|---|---|
| A | 93.1 / 75.6 | 71.8 / 37.5 | 61.4 / 25.0 | 70.9 / 30.0 | 91.1 / 70.0 |
| **B** | **96.2** / 90.3 | **96.6** / 91.4 | **95.4** / 94.3 | **89.5** / 38.3 | **96.7** / 93.3 |

Ref B still wins by the same margins. The cause is that B is clean, not that the phones share B's rows.

## 2. Gate sweep (ref B, 30 phones, all offsets, mean / worst)
| Gate | Natural | Static | Sit+Stand | Walking | 30 rows |
|---|---|---|---|---|---|
| 0.02 | 93.8 / 75 | 89.5 / 54 | 87.1 / 48 | 65.7 / 23 | 93.4 / 73 |
| 0.05 | 93.6 / 75 | 90.4 / 54 | 88.0 / 48 | 74.9 / 24 | 93.4 / 73 |
| **0.1** | 93.1 / 75 | **91.1** / 54 | **88.6** / 48 | 84.6 / 24 | 93.2 / 73 |
| 0.2 | 91.4 / 28 | 89.1 / 1 | 87.0 / 0 | 89.0 / 16 | 91.8 / 30 |
| 0.4 | identical to 0.2 | | | | |

0.1 is the best compromise. Below it, walking-only folders get z-scored with their own (wrong) statistics. Above it, small offsets that the corrector missed are no longer caught by the device statistics (worst phone 0-28 %).

## 3. Shipped baseline (`poe fakephones`, 30 phones + control)
LODO: held-out A **97.67 %**, held-out B **97.70 %**.

| Group | Natural | Static | Sit+Stand | Walking | 30 rows | Mixed |
|---|---|---|---|---|---|---|
| Control (n = 1) | 97.4 | 95.6 | 93.1 | 99.2 | 96.7 | 97.4 |
| **Big \|d\| ≥ 5 (n = 19)** | **95.5** / 89.5 | 95.4 / 90.2 | 93.3 / 92.7 | 84.7 / 33.6 | 95.1 / 90.0 | 95.5 / 89.5 |
| Small \|d\| < 5 (n = 11) | 88.9 / 74.9 | 83.7 / 54.1 | 80.6 / 48.2 | 84.6 / 24.4 | 90.0 / 73.3 | 88.9 / 74.9 |

## Interpretation
- On TA-like devices (big offsets) the pipeline is within about 2 pp of the no-shift ceiling, except in walking-only folders.
- **The no-shift ceiling itself is the Sit↔Stand limit.** Sit+Stand-only folders reach 93.1 % with no shift at all; EXP-006 found 72 of 83 errors there on dataset v1.
- **Small offsets slip past the corrector.** They stay inside the training envelope, so they are never flagged, but they still move the RBF distances.
- Timing on the development laptop: old model 0.911 ms/sample, new model 0.889 ms on the 1444-file holdout. No regression.

## Enhancement levers (not done)
1. Sit/Stand second stage (T-018).
2. A corrector that catches small offsets (e.g. class-conditional residuals, or iterating correction → prediction → correction).
3. Training-time augmentation with random block offsets, so the SVM learns the invariance.
4. Walking-only folders with a big offset: find out why the gate fires there.

## Limits
- One-block constant offsets only: no gains, no drift, no noise. That matches both real devices but is an assumption about the hidden ones.
- One base device (`BASE_DEVICE` = B) for the phones, and a **fixed** 30-row subset. The 19/11 big/small split comes from the random draw.
- **Selection over-fitting:** every candidate is scored on the same 721 rows and phones. Picking the best of many candidates over-fits them, so treat gaps under ~1 pp as ties and confirm a winner on LODO.
