# PLAN-027: Switch to dataset v2 (for T-027)

- **Task:** [T-027](../tasks/closed/T-027-dataset-v2-switch.md)
- **Status:** Executed
- **Date:** 2026-11-28

## Approach
Keep the experiments' interface (`data.train`, `data.X_val`, `data.y_val`) so every experiment still runs, but build it from a stratified per-device split of the new release. Add the real leave-one-device-out as the honest unseen-device estimate. Keep the brief-format folder alive with a generator, so `infer.py`, `poe score`, the timing check and TC-009/010 still run end to end. Decisions: S005 grill-me, recorded in ADR-015.

## Steps
1. `config.py`: `TRAIN_DIR = data/Student_Release_v2`; `HOLDOUT_*`; `VAL_FRACTION = 0.2`; drop `DATASET_DIR`, `VALIDATION_*`, `DATASET_URL`.
2. `data/split.py` (new): `split_indices`, `split_training`, `subset`, `write_holdout`, CLI `har-holdout`; `poe holdout`.
3. `data/download.py`: no URL (Drive folder); `--archive` takes `.zip` (stdlib) or `.7z`.
4. `experiments/common.py`: `Data(train, X_val, y_val, val_devices, full)`; `stress.py` and `smalln.py`: device boundaries from `val_devices` instead of the hard-coded 1545; `stress.lodo` on real devices.
5. Tests: `tests/test_split.py` (synthetic); `tests/test_dataset.py` replaced by device presence + LODO floor + shipped model on the holdout.
6. Retrain `models/model.pkl` on A+B (same config) so the shipped model matches the data.
7. Docs: ADR-015 (supersedes ADR-003/005), README data statement, SG-001/002/004, REQ-D1/D2, TC-009/010, data module, staff questions, CLAUDE.md rule.
8. Delete `data/radar_project_data/` and `data/radar_project_data.7z` after the user approves the list.

## Risks
- The holdout score is not an accuracy estimate (seen rows); stated in `poe score`'s help, SG-001 and the tests.
- Pooling raw A+B may widen the offset-correction envelope; decided in T-022.
