# ADR-015: Dataset v2 (TA re-release) and the validation protocol that replaces eval_data

- **Status:** Accepted (user, S005 grill-me)
- **Date:** 2026-11-28
- **Session:** [S005](../sessions/2026-11-28-S005-dataset-v2-and-task-format.md)
- **Related:** REQ-D1, REQ-D2, REQ-G5, T-027, T-022; supersedes [ADR-003](ADR-003-data-usage-policy.md) and [ADR-005](ADR-005-validation-protocol.md)

## Context
TA post, 2026-11-28 (paraphrased): the first upload lacked one device's file; use **only** the dataset in the new link and ignore the previous link completely. The new data is the **train set only**; split it into train and validation if needed. The test-set format is the one in the project document (brief §9, unchanged).

Measured on the new release (S005; class-conditional means, so the class mix does not confound the comparison):
- `Student_Release_v2/Device_A/train_data.csv` 3604 rows, `Device_B/train_data.csv` 3605 rows; 561 features + `target`; no missing values.
- New Device_B is **not** the old Device_B (no shared rows), and neither device shares rows with the old `eval_data`.
- Device shift is still a constant offset on one contiguous block of features, but the block moves per device: new B ≈ clean, new A = **+12.5 on features 15-135**, old B was +10 on 0-100 (within-block spread 0.05).
- The S004 model (trained on old Device_B) scores 72.9 % on new Device_A and 96.3 % on new Device_B: relative to old B's calibration, new A's shift is three blocks (-10 / +2.5 / +12.5), which the single-offset correction (ADR-014) cannot undo.

## Decision
1. **Only `Student_Release_v2` is used.** The first release (including its labelled `eval_data`) is dropped from code, tests, tasks and docs, and deleted from disk.
2. **Validation split:** 20 % of each device, stratified by class, fixed seed (`robust_har.data.split`, `VAL_FRACTION`, `SEED`). Used for model selection and tuning; held-out rows never fit the model that scores them.
3. **Headline unseen-device estimate:** leave-one-device-out (fit A → score B, fit B → score A). First measurement with the S004 config: 97.67 % / 97.70 %. `tests/test_dataset.py` guards it with a floor of 96.5 % (measured minus 1 pp; raise it as the model improves, never lower it to pass).
4. **Shipped model:** trained on all rows of A + B. Its score on the brief-format holdout folder (`poe holdout`) is a contract and timing check only (it has seen those rows).
5. Whether to align the two training devices to one reference before fitting (vs pooling raw rows) is decided in T-022 on LODO and a random-block stress test.

## Alternatives considered
| Option | Why not |
|---|---|
| Keep the old `eval_data` as an extra sanity device | The TA said to ignore the previous link completely; mixing releases would need explaining in the report |
| Stratified split only (no LODO) | Validation shares devices with training, so it does not measure the shift the hidden test will have |
| Hold one device out permanently | Wastes half the labels for the shipped model |

## Consequences
- Every number in `docs/reports/results/`, `docs/reports/generated/` and EXP-001..008 is from the first release until T-022 re-runs them.
- `poe infer` / `poe score` now run on `data/holdout/data`; TC-009/TC-010 updated.
- Staff questions Q1, A3 (Device_A) are answered; Q2, A1 (eval_data) are obsolete; A2 is partly answered (same kind of shift, different block). T-023 is obsolete.
