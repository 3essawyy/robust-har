# ADR-018: Our training data is public UCI HAR; the public dataset stays unused until the TA approves

- **Status:** Accepted (user, S007)
- **Date:** 2026-12-09
- **Session:** S007
- **Related:** [ADR-015](ADR-015-dataset-v2-and-validation.md), [EXP-008](../experiments/EXP-008-audit-and-stress.md) §1 (row-count inference), [staff questions](../source-of-truth/staff-questions.md) A9, A10, REQ-G5

## Context
- EXP-008 *inferred* from row counts that the course data comes from the public UCI HAR dataset (10,299 rows). The user wanted that verified, and suggested using the public data as an extra, real test set.
- The check was run outside the repo on the public `X_train.txt` / `X_test.txt` (features only). **No label or subject file was opened, and no model was scored on the public data.**

## Findings
| Check | Result |
|---|---|
| Our Device_A rows with a public twin | 3604 / 3604 |
| Our Device_B rows with a public twin | 3605 / 3605 |
| Twin distance (features 300-560) | ~5×10⁻⁶ (rounding), vs ~1.56 between two *different* public rows |
| Public rows **not** in our data | **3090**, the same count as the retired first-release `eval_data` |
| Perturbation vs the public originals | Device_A: every row, features 15-265, differences −21.5…+32.8 (median 10.8). Device_B: 3102 / 3605 rows, features 65-265, median −0.5 (range ±21) |

- Every training row is a public row with a TA-applied perturbation. The only thing the public dataset adds is 3090 labelled rows. The TA withdrew exactly that block from the student release, so it is very likely the hidden test pool, or its unperturbed source. That is likely, not proven.
- Device_B is **not** clean. ADR-017's "clean reference" is relative: B is much closer to the originals than A, which is why it still wins as the reference.

## Decision
1. The public dataset is **not used** for training, tuning, model selection or scoring. The downloaded copy is kept unused, outside the repo, until the TA answers A10 (user's choice).
2. Selection stays **LODO + fake phones** (ADR-017).
3. If the TA allows the public data, it may be added as an evaluation stage with its own ADR. Otherwise the copy is deleted.

## Why
- Scoring or selecting on rows that are probably the hidden test set is tuning on the test set. That breaks this repo's rules and the brief's FAQ 4 ("a held-out test set that you have not seen during training… unbiased comparison"). The brief's §6.4 penalty covers "cheating or plagiarism".
- The public data also cannot act as an independent real-device check, because our two devices are already its rows.

## Consequences
- Oral-exam point: we verified where our data comes from instead of assuming it.
- The shift we model (block offset) is an approximation of what the TA applied. EXP-009's fake phones remain a stress test, not ground truth.
