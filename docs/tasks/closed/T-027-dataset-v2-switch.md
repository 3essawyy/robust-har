# T-027: Switch to dataset v2 (TA re-release); retire eval_data

- **Status:** Done
- **Phase:** M1
- **Modules:** [data](../../modules/data/README.md), [experiments](../../modules/experiments/README.md), [models](../../modules/models/README.md)
- **Requirements:** REQ-D1, REQ-D2, REQ-I1..I4
- **Depends on:** T-026
- **Plan:** [PLAN-027](../../implementationPlans/PLAN-027-dataset-v2-switch.md)
- **TCs:** TC-009, TC-010
- **ADRs:** [ADR-015](../../decisions/ADR-015-dataset-v2-and-validation.md) (supersedes ADR-003, ADR-005)
- **Session:** [S005](../../sessions/2026-11-28-S005-dataset-v2-and-task-format.md)
- **Branch / PR:** `feat/T-027-dataset-v2` / PR #8

## Goal
Use only the TA re-release (`Student_Release_v2`: Device_A + Device_B, train only), carve validation out of it, and keep every command, test and contract check working without the old `eval_data`.

## Scope
- In: paths, extraction of the `.zip`, stratified per-device split, `poe holdout` (brief-format folder), experiments' data source, real leave-one-device-out in E8, dataset tests, retrain `models/model.pkl` on A+B, docs that name the old data, deleting the old data from disk.
- Out: re-running experiments for the report, re-tuning and the pool-vs-align decision (T-022); report/HLD rewrite (T-025).

## Acceptance criteria
- [x] No code, test or poe task reads `eval_data` or `radar_project_data`
- [x] `poe holdout && poe infer && poe score` runs end to end (1444 files)
- [x] `tests/test_split.py` (synthetic, runs in CI) and `tests/test_dataset.py` (real data, local) pass
- [x] All experiments run on the new data (`har-experiments --quick`, exit 0)
- [x] Old data deleted from disk (user approved the list, 2026-11-28)

## Notes / log
- 2026-11-28: the S004 model (trained on old B) scores 84.6 % on the new holdout (A 72.9 %, B 96.3 %); retrained on A+B with the same config → 100 % on the holdout (seen rows). LODO with that config: 97.67 % (held-out A), 97.70 % (held-out B).

## Explain it (code-defense prep)
- **What changed:** `robust_har.config` points at `data/Student_Release_v2`; `robust_har.data.split` holds out 20 % of each (device, class) group with a fixed seed and can write it as `1.csv…N.csv` + `ground_truth.txt`; experiments get `Data(train, X_val, y_val, val_devices, full)`; E8's leave-one-device-out now fits on one real device and scores the other.
- **Why this design:** one split function shared by experiments and `poe holdout` means the two can never disagree on which rows are held out. LODO is the only estimate that measures a device the model never saw, which is what the hidden test is.
- **How it works:** `split_indices` loops over devices and classes and draws `round(n * frac)` rows without replacement (`src/robust_har/data/split.py`); `write_holdout` shuffles the order like the released eval folder was shuffled.
- **Likely examiner questions + answers:**
  - *Why is the holdout score 100 %?* The shipped model trains on every row, including the holdout. That folder only checks the file contract and timing; accuracy comes from LODO.
  - *Why stratify per device and per class?* So both devices and all six classes keep their proportions in the validation split; a plain random split could under-sample a class on one device.
