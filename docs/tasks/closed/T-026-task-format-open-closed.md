# T-026: Task docs in open/ and closed/ (ARCHP format)

- **Status:** Done
- **Phase:** M1
- **Modules:** docs
- **Depends on:** —
- **ADRs:** —
- **Session:** [S005](../../sessions/2026-11-28-S005-dataset-v2-and-task-format.md)
- **Branch / PR:** `docs/T-026-task-format-open-closed` / PR #7

## Goal
Use the same task layout as the ARCHP project: `docs/tasks/open/` holds every task that is not Done, `docs/tasks/closed/` holds Done ones, so the open folder is the live to-do list.

## Scope
- In: move the task files, fix every relative link, add `ADRs:` and `Session:` lines to the template, CLAUDE.md rules, task files for T-021..T-025 (rows that had none).
- Out: any status change except T-017 (Done, absorbed by T-021, as the S004 row already said).

## Acceptance criteria
- [x] Every `T-NNN` row in `docs/tasks/README.md` links to an existing file
- [x] Every relative link in the moved files still resolves
- [x] `uv run poe check` green

## Explain it
- **What changed:** file locations only, plus link paths. Content of existing task files is untouched apart from link depth and T-017's status line.
- **Why:** consistency with ARCHP; the open/ folder answers "what is left?" without reading the table.
