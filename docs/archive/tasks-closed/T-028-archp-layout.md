# T-028: Align the repository layout with ARCHP

- **Status:** Done
- **Phase:** M1
- **Modules:** docs, deploy, experiments, report
- **Depends on:** T-027
- **ADRs:** [ADR-016](../../decisions/ADR-016-archp-repository-layout.md)
- **Session:** [S005](../../sessions/2026-11-28-S005-dataset-v2-and-task-format.md)
- **Branch / PR:** `chore/T-028-archp-layout` / PR #9

## Goal
Remove the "three experiments folders" confusion and match ARCHP: `report/` → `docs/reports/`, `experiments/results/` → `docs/reports/results/`, `scripts/` → `tools/`.

## Acceptance criteria
- [x] `git mv` only (history kept); no root `report/`, `experiments/`, `scripts/` left
- [x] `robust_har.config` paths, poe tasks, mypy/ruff config, `.gitignore`, submission packer updated
- [x] Every relative link resolves (0 broken); `uv run poe check` green
- [x] `har-experiments --only eda --quick` writes under `docs/reports/`; `tools/package_submission.py` builds the zip

## Explain it
- **What changed:** locations only. LaTeX uses relative paths (`figures/`, `generated/`), so the report builds unchanged from its new folder.
- **Why:** one root for generated output (`REPORTS_DIR`), and the same layout as ARCHP so either repo reads the same way.
