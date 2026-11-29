# Session S005 — 2026-11-28 — Dataset v2 alignment + ARCHP task format

- **Tasks touched:** T-026, T-027, T-028 (Done); T-023 closed as obsolete; T-017 closed (absorbed by T-021); files written for T-021..T-025
- **Branches / PRs:** `docs/T-026-task-format-open-closed` -> PR #7; `feat/T-027-dataset-v2` -> PR #8; `chore/T-028-archp-layout` -> PR #9; `docs/T-023-close-obsolete` -> PR #10; all squash-merged to `main`

## Trigger
TA post (2026-11-28): the first release lacked one device's file; use **only** the new link (`Student_Release_v2`, Device_A + Device_B), ignore the previous link completely. The new data is a train set only; split it into train/validation as needed. The test-set format is the one in the project document (brief §9, unchanged).

## Done
- Grill-me alignment with the user (decisions below).
- Inspected the new release (not yet in `data/`): Device_A 3604 rows, Device_B 3605 rows, 561 features + `target`, no NaNs.
  - New Device_B is not the old Device_B (no row overlap); no overlap with the old eval set either.
  - The device shift is still a constant offset on a contiguous block of features, but the block moves: new B ≈ clean, new A = +12.5 on features 15-135, old B was +10 on 0-100. `preprocessing/offset.py` hard-codes neither the value nor the block.
- **T-026:** task files now live in `docs/tasks/open/` (not Done) and `docs/tasks/closed/` (Done), as in ARCHP. Template gains `ADRs:` and `Session:`; CLAUDE.md gains the open/closed rule and DoD item. All relative links checked (0 broken).

- **T-027:** dataset v2 switch ([ADR-015](../decisions/ADR-015-dataset-v2-and-validation.md)): stratified 20 % per-device split, `poe holdout` brief-format folder, real leave-one-device-out, dataset tests rewritten (LODO floor 0.965, user-approved), `models/model.pkl` retrained on A+B, old data deleted from disk (user-approved list).

- **T-028:** layout aligned with ARCHP ([ADR-016](../decisions/ADR-016-archp-repository-layout.md)): `report/` → `docs/reports/`, `experiments/results/` → `docs/reports/results/`, `scripts/` → `tools/`.
- **Skill:** `wf-grill-me-v4` adapted to Claude Code (`.claude/grill`, `.claude/plans`; pushed to the skills repo). This session's ledger and blueprint live in `.claude/` (git-excluded).

## Feedback loop
| Check | Finding | Change |
|---|---|---|
| S004 model on the new holdout | 84.6 % (A 72.9 %, B 96.3 %): relative to old B's calibration, new A's shift is three blocks | Retrained on A+B; pool-vs-align decision opened for T-022 |
| Retrained model on the holdout | 100 % (seen rows) | Holdout documented as a contract/timing check only |
| Leave-one-device-out, current config | 97.67 % (held-out A) / 97.70 % (held-out B) | Test floor 0.965 |
| All experiments, quick mode | exit 0 on the new data | Outputs not committed; full re-run in T-022 |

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
- Every number in `docs/reports/results/`, `docs/reports/generated/` and EXP-001..008 is from the first release until T-022 re-runs them.
- Pool raw A+B vs align both devices to one reference before fitting (ADR-015 §5): the offset correction's training envelope matters for hidden devices with a shifted block that overlaps A's.

## Next steps (in order)
1. T-022: pool-vs-align decision (LODO + random-block stress), re-tune, full `poe experiments`, new EXP record.
2. T-025: report/HLD rewrite with the new numbers (after T-022, so the numbers are final).
3. Revisit `LODO_FLOOR` (0.965) if T-022 improves leave-one-device-out; never lower it.

## Handoff notes
- `docs/architecture/learning-map.drawio` was committed directly to `main` at the user's request (`95471dd`), then updated for dataset v2 and the ARCHP layout (`b663635`). Its page 1 still quotes the first release's 99.1% -> 24.7% baseline.
- Grill ledger and blueprint for this session: `.claude/grill/dataset-v2-and-task-format.md`, `.claude/plans/dataset-v2-and-task-format-plan.md` (git-excluded). The blueprint's point 10 describes the pool-vs-align experiment for T-022.
- Run `uv run poe holdout` once after a fresh unzip before `poe infer` / `poe score`.
