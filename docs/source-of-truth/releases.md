# Model releases

Every version of `models/model.pkl` that reached `main`, newest first. Numbers come from the linked experiment records. Each version's code and config can be checked out at its commit.

> **Naming.** Releases are **R1-R7**. Since S007 each release is also a named config in `src/robust_har/models/final.py` (`RELEASES` for HARPipeline configs; `R7_CONFIG`; the shipped one is `SHIPPED_CONFIG`) and a git tag (`r5`, `r6`, `r7` once merged). Do not confuse them with the two "v1/v2"s used elsewhere:
> - **dataset v1 / v2**: first release (Device_B + `eval_data`) vs `Student_Release_v2` (Device_A + Device_B), [ADR-015](../decisions/ADR-015-dataset-v2-and-validation.md);
> - **model v1 / v2** in [EXP-008](../experiments/EXP-008-audit-and-stress.md): batch adaptation (= R2) vs per-sample offset correction (= R3).

## Summary
| Release | Date | Commit | Data | What changed | Headline accuracy |
|---|---|---|---|---|---|
| **R7** (current, PR open) | 2026-12-11 | branch `feat/oob-assessment` (T-032); tag `r7` after merge | dataset v2, A + B | New pipeline family: lean single-sample model (Mohamed Ashraf) = hard-coded blocks + OOB guard + LightGBM/SVM soft vote, behind R6's offset corrector | LODO 98.53 / 98.39 %; fake phones: tiny 94.2, small 98.0, big 98.2 % (natural) |
| R6 | 2026-12-10 | tag `r6` (T-031) | dataset v2, A + B | Contiguous block fill (density ≥ 0.5) + gate 0.15 | LODO 97.72 / 97.70 %; fake phones: small offsets 92.3 %, walking-only big 92.2 % |
| R5 | 2026-12-08 | `ebd87d3` (PR #11); tag `r5` = `9d4a37c` (same model, renamed package) | dataset v2, A + B | Offset-correction reference = Device_B (was A by alphabetical accident) | LODO 97.67 / 97.70 %; fake phones, big offsets: 95.5 % |
| R4 | 2026-11-28 | `6e21bbf` (PR #8) | dataset v2, A + B | Same config as R3, retrained on the TA re-release | LODO 97.67 / 97.70 % |
| R3 | 2026-11-16 | `93ca39d` (PR #4) | dataset v1, Device_B | Per-sample offset correction + gate 0.1; SVM fallback | validation 97.38 %; skewed folders 93-100 % |
| R2 | 2026-11-05 | `c753f30` (PR #3), tag `v1-webchat-baseline` | dataset v1, Device_B | Small-test fallback (logistic regression), smaller cluster/stats minimums | validation 97.31 %; small folders 85-95 % |
| R1 | 2026-11-04 | `98a4022` (PR #1) | dataset v1, Device_B | First end-to-end pipeline | validation 97.31 % |

Unchanged in R1-R6 (R7 is a different family, see below): z-score scaling, clip ±3, ANOVA-F selection (F ≥ 100), RBF SVM with C = 100 and γ = `scale` ([ADR-006](../decisions/ADR-006-feature-selection.md), [ADR-007](../decisions/ADR-007-final-model.md), [EXP-004](../experiments/EXP-004-tuning.md)).

---

## R7: lean single-sample pipeline behind R6's corrector (current, PR open)
- **Session / task:** S008, [T-032](../tasks/open/T-032-lean-assessment-r7.md). **Decision:** [ADR-020](../decisions/ADR-020-ship-lean-corrector-r7.md). **Evidence:** [EXP-011](../experiments/EXP-011-lean-head-to-head-r7.md)
- **Config:** `R7_CONFIG = LeanConfig(weights={"lgb": 0.65, "svm": 0.35}, offset_correction=True, offset_reference="Device_B")`. Pipeline: R6 offset corrector (fill) → keep 0-14 + 266-560, row-centre 15-64, drop 65-265 → z-score (training stats) → zero out-of-bounds entries → LightGBM + RBF SVM (C=100, γ=0.001) soft vote. Single-sample: no folder statistics.
- **Why:** EXP-011. Ported from the team member's `feat/lean-pipeline` and reproduced from source (LODO 98.49 %). With the corrector it wins LODO (+0.75 pp) and all 24 fake-phone cells (mean 88.0 → 96.5 %).
- **Results:**
  - LODO 98.53 / 98.39 % (R6 97.72 / 97.70).
  - Fake phones (natural): tiny 90.0 → 94.2, small 92.3 → 98.0, big 95.8 → 98.2 %. One-activity folders gain most (tiny walking-only 68.2 → 97.6 %).
  - Attacks on clean Device_B rows: wins 9 of 11; loses tiny −0.5 on 450-549 (91.1 vs 97.2) and is level on noise σ=3 on 15-64 (71.7 vs 68.1).
  - 2.34 ms/record (R6 1.26); Docker mean 2.4 ms.
- **Rule:** fails the criterion locked before the run (one attack cell −6.1 pp); the team amended it after seeing the results (EXP-011 §5, post hoc).
- **New dependency:** LightGBM at runtime; Docker links scikit-learn's libgomp (ADR-020).
- **Fallback:** `SHIPPED_CONFIG = R6_CONFIG` + `uv run poe train`, or tag `r6`.

## R6: contiguous block fill + gate 0.15
- **Session / task:** S007, [T-030](../archive/tasks-closed/T-030-block-fill.md), [T-031](../archive/tasks-closed/T-031-release-r6.md). **Decision:** [ADR-019](../decisions/ADR-019-block-fill-and-gate.md). **Evidence:** [EXP-010](../experiments/EXP-010-levers-and-block-fill.md)
- **Config change vs R5:** `offset=OffsetConfig(fill_block=True)` (density ≥ 0.5), `gate=0.15`. Named `FILL_G15_CONFIG`.
- **Why:** features with a wide natural spread inside a shifted block were never corrected, which hurt small offsets most (fixed by the fill). On one-activity folders the leftover shift opened the gate and the folder collapsed (fixed by gate 0.15; the fill removes its side effect on small offsets).
- **Results:**
  - LODO 97.72 / 97.70 % (R5 97.67 / 97.70).
  - Fake phones, small offsets: natural 88.9 → 92.3 %, static 83.7 → 89.6 %, walking 84.6 → 91.0 %. Big offsets: walking-only 84.7 → 92.2 %, natural 95.5 → 95.8 %. Controls unchanged.
  - Stress suite: block +5 on 0-100 77.4 → 97.6 %; worst cell −0.4 pp (generic affine 2 sd).
  - Speed unchanged (1.10-1.16 vs 1.07-1.13 ms/sample, same laptop).
- **Rejected in the same push:** Sit/Stand second stage, class-conditional correction, augmentation (EXP-010).
- **Fallback:** `FINAL_CONFIG = R5_CONFIG` + `uv run poe train`, or check out tag `r5`.

## R5: clean offset reference
- **Session / task:** [S006](../sessions/2026-12-08-S006-v2-baseline-fakephones.md), [T-022](../archive/tasks-closed/T-022-retune-lodo-speed.md). **Decision:** [ADR-017](../decisions/ADR-017-offset-reference-and-fakephones.md). **Evidence:** [EXP-009](../experiments/EXP-009-v2-baseline-fakephones.md)
- **Config change vs R4:** `offset_reference="Device_B"`.
- **Why:** the corrector compares each record with a reference device. R4 used Device_A, which carries +12.5 on features 15-135. A new device with a second shifted block then showed two offset levels, and the correction was rejected.
- **Results:**
  - LODO 97.67 / 97.70 % (unchanged by construction).
  - Fake phones, ref B vs ref A: static-only 91.4 vs 71.2 %, Sit+Stand-only 89.3 vs 61.9 %, walking-only 84.7 vs 72.1 %. The same holds with phones built from Device_A rows.
  - Speed 0.889 ms/sample (R4: 0.911 on the same laptop).
- **Known weak spots:** small offsets (natural mix 88.9 %), walking-only folders with a big offset (84.7 %), and Sit↔Stand (93.1 % with no shift at all).
- **New tooling:** `uv run poe fakephones`.

## R4: retrained on dataset v2
- **Session / task:** [S005](../sessions/2026-11-28-S005-dataset-v2-and-task-format.md), T-027. **Decision:** [ADR-015](../decisions/ADR-015-dataset-v2-and-validation.md)
- **Config change vs R3:** none. Retrained on every row of Device_A + Device_B from the TA re-release.
- **Why:** the TA said to use only `Student_Release_v2`. R3, trained on old Device_B, scored 84.6 % on the new holdout (Device_A 72.9 %), because A's shift sat on a different block.
- **Results:** LODO 97.67 % (held-out A) / 97.70 % (held-out B). The holdout score (100 %) is a contract check only: the model has seen those rows.

## R3: per-sample offset correction
- **Session / task:** [S004](../sessions/2026-11-16-S004-audit-stress-offset-correction.md), T-021. **Decision:** [ADR-014](../decisions/ADR-014-per-sample-offset-correction.md). **Evidence:** [EXP-008](../experiments/EXP-008-audit-and-stress.md) (= "model v2" there)
- **Config change vs R2:** `offset_correction=True`, `gate=0.1`, fallback model RBF SVM instead of logistic regression.
- **Why:** R2 z-scored each test device with its own statistics. That breaks when a folder is dominated by one activity (12-65 %), when the folder is tiny, or when it contains outlier records.
- **Results:**
  - Validation 97.38 %.
  - Skewed folders 93-100 %.
  - 20 % outlier records 96.7 % (R2: 86.2 %).
  - LODO 96.4-98.1 %.
  - Worse than R2 on drift and generic affine devices (−3 to −6 pp), neither of which is in the data.
  - 0.63 ms/sample (cloud machine).

## R2: small-test fallback (tag `v1-webchat-baseline`)
- **Session / task:** S003, T-015. **Decision:** [ADR-013](../decisions/ADR-013-small-test-set-fallback.md). **Evidence:** [EXP-007](../experiments/EXP-007-small-test-sets.md) (= "model v1" in EXP-008)
- **Config change vs R1:** clusters from 5 records, own statistics from 12, logistic-regression fallback for smaller groups.
- **Why:** test folders under ~100 files scored 74-84 %.
- **Results:** validation 97.31 % (unchanged); small folders 85-95 %.

## R1: first end-to-end pipeline
- **Session / task:** [S002](../sessions/2026-11-04-S002-end-to-end-build.md), T-001..T-013. **Decisions:** [ADR-004](../decisions/ADR-004-unlabeled-test-time-adaptation.md), ADR-006, ADR-007. **Evidence:** EXP-001..EXP-006
- **Config:** per-device z-scoring with unsupervised device discovery, clip ±3, ANOVA F ≥ 100, RBF SVM (C = 100).
- **Results:**
  - Validation 97.31 %; 72 of 83 errors are Sitting ↔ Standing ([EXP-006](../experiments/EXP-006-final.md)).
  - 0.49 ms/sample.
  - The same pipeline without adaptation or selection: 24.7 % ([EXP-003](../experiments/EXP-003-ablation.md)).

## Adding a release
When `models/model.pkl` changes on `main`, add a row and a section here: the commit, the data, the config change, why, and the numbers with their EXP link.
