# Session S005 — 2026-11-28 — Dataset v2 alignment + ARCHP task format

- **Tasks touched:** T-026 (Done); T-017 closed (absorbed by T-021); files written for T-021..T-025
- **Branches / PRs:** `docs/T-026-task-format-open-closed` -> PR (this one)

## Trigger
TA post (2026-11-28): the first release lacked one device's file; use **only** the new link (`Student_Release_v2`, Device_A + Device_B), ignore the previous link completely. The new data is a train set only; split it into train/validation as needed. The test-set format is the one in the project document (brief §9, unchanged).

## Done
- Grill-me alignment with the user (decisions below).
- Inspected the new release (not yet in `data/`): Device_A 3604 rows, Device_B 3605 rows, 561 features + `target`, no NaNs.
  - New Device_B is not the old Device_B (no row overlap); no overlap with the old eval set either.
  - The device shift is still a constant offset on a contiguous block of features, but the block moves: new B ≈ clean, new A = +12.5 on features 15-135, old B was +10 on 0-100. `preprocessing/offset.py` hard-codes neither the value nor the block.
- **T-026:** task files now live in `docs/tasks/open/` (not Done) and `docs/tasks/closed/` (Done), as in ARCHP. Template gains `ADRs:` and `Session:`; CLAUDE.md gains the open/closed rule and DoD item. All relative links checked (0 broken).

## Decisions (user, grill-me)
| # | Decision |
|---|---|
| D1 | Old `eval_data` dropped everywhere and the old data deleted from disk |
| D2 | Validation = leave-one-device-out (A↔B) as the headline + stratified within-device split for tuning; ship a model trained on A+B. New ADR-015 will supersede ADR-003/ADR-005 |
| D3 | Task-format PR first, then the dataset switch |
| D4 | T-011 and T-012 stay open; T-021/T-024 get closed/ files |
| D5 | `poe holdout` writes a brief-format folder from the validation split (contract and timing check only: the shipped model has seen those rows) |
| D6 | Manual unzip to `data/Student_Release_v2/`; brief PDF unchanged |

## Open items / blockers
- Every number in `experiments/results/`, `report/generated/`, EXP-001..008 and `models/model.pkl` is from the old data.
- The CLAUDE.md rule about `eval_data/ground_truth.txt` is outdated until the dataset-switch PR.

## Next steps (in order)
1. Dataset switch (config, `poe holdout`, experiments' data source, dataset test, delete old data after showing the list).
2. ADR-015, retrain on A+B, re-run experiments, T-022 re-tune under LODO.
3. Close T-023 as obsolete; record the TA post in `staff-questions.md`.
