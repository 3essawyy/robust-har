# T-029: Rename the project NNP → Robust HAR (package `robust_har`)

- **Status:** Done
- **Phase:** M1
- **Modules:** all
- **Depends on:** T-022
- **Session:** S007
- **Branch / PR:** `chore/T-029-rename-robust-har`

## Goal
Use the brief's project name, "Robust Human Activity Recognition (HAR) System", everywhere instead of the working name NNP (user decision, S007).

## Acceptance criteria
- [x] `git mv src/nnp src/robust_har` (history kept); every import, `pyproject.toml` (name `robust-har`, scripts, packages, import-linter contracts), `Dockerfile`, CI image (`robust-har`), `infer.py`, `app/`, `tools/` updated
- [x] CLI entry points `nnp-*` → `har-*` (`har-infer`, `har-train`, `har-download`, `har-holdout`, `har-experiments`); env var `NNP_TEAM` → `HAR_TEAM`; bundle metadata `nnp_version` → `har_version`
- [x] Docs: code paths and commands rewritten everywhere so they keep working; current-facing titles say Robust HAR. Historical narrative (session logs, closed tasks) keeps the old name.
- [x] `models/model.pkl` retrained (the pickle stores module paths); same config, so the numbers are R5's exactly: LODO 97.67 / 97.70 %, holdout contract 99.93 %
- [x] `uv run poe check` green (75 passed); `requirements.txt` re-exported

## Explain it
- **What changed:** names only, no behaviour. The model is the same R5 configuration retrained, so it is not a new release.
- **Why retrain:** `pickle` stores the class path (`nnp.models.pipeline.HARPipeline`). After the rename that path no longer exists, so the old file cannot be loaded.
- **Examiner question:** "Why is it called robust_har?" It is the brief's project name, robust HAR under device shift.
