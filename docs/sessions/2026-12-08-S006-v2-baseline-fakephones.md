# Session S006 — 2026-12-07/08 — Dataset-v2 baseline: offset reference, fake phones (T-022)

- **Tasks touched:** T-022 (Done)
- **Branches / PRs:** `feat/T-022-v2-baseline` → PR #11, squash-merged as `ebd87d3` after the session

## Done
- Grill-me alignment with the user (decisions below). The grill ledger and blueprint are in `.claude/grill/` and `.claude/plans/` (git-excluded).
- Harvest of the dataset-v1 approaches written as an **internal reference outside the repo** (user's choice): course folder `Project/NNP - dataset-v1 harvest.notes.md`.
- Found that the offset corrector's reference was `np.unique(devices)[0]`, i.e. Device_A, the shifted device. Added `PipelineConfig.offset_reference` and shipped `"Device_B"` (ADR-017).
- New fake-phones harness: `robust_har.evaluation.shift.random_block_phones` / `apply_block`, stage `fakephones`, `uv run poe fakephones` (EXP-009).
- Retrained `models/model.pkl`. Ran all of `poe experiments` on dataset v2: every `docs/reports/results/*.json` and `generated/*.tex` now comes from dataset v2 (exit 0).
- `poe check` green (73 tests, dataset tests included).

## Feedback loop
| Check | Finding | Change |
|---|---|---|
| Pool raw vs align (fake phones) | Pool-raw 97.4 % natural mix, 31 % walking-only; ref A < ref B on every shape | Align to Device_B (ADR-017) |
| Gate sweep 0.02-0.4 | 0.1 is the best compromise | Kept 0.1 |
| LODO | 97.67 / 97.70 % (unchanged by construction) | `LODO_FLOOR` stays 0.965 |
| Harness vs session scripts | Identical numbers (control 97.4, big natural 95.5 / 89.5) | — |
| Speed, same machine | old 0.911 → new 0.889 ms/sample | No speed work needed (T-019 for slow machines) |
| `poe holdout/infer/score` | 99.93 % (seen rows: contract check only) | — |

## Decisions (user, grill-me)
| # | Decision |
|---|---|
| D1 | Scope: harvest + T-022 baseline + harness; report/submission (T-025, T-012, T-013) later, after the user's enhancement experiments |
| D3 | Harvest = internal reference for the user and Claude, not team-facing |
| D4 | Lean ceremony this push (branch, EXP, ADR, session log); an ARCHP restructure may follow |
| D5 | Selection = LODO + fake phones ([ADR-017](../decisions/ADR-017-offset-reference-and-fakephones.md)) |
| D6 | Offset reference = Device_B; gate 0.1; C, F, clip unchanged |
| D7 | Fake phones reported as big (\|d\| ≥ 5, headline) and small (\|d\| < 5, stress) |

## Open items / blockers
- The **text** of EXP-002..EXP-008 still quotes dataset-v1 numbers. Their JSON is now dataset v2. Rewrite in T-025.
- HLD's "−10 on features 0-250" is wrong (EXP-001/008 say 0-99/0-100). Fix in T-025.
- The user's enhancement experiments: Sit/Stand (T-018), a small-offset corrector, shift augmentation, walking-only folders with a big offset (EXP-009 "Enhancement levers").

## Next steps (in order)
1. The user tries enhancements: add a config to `CANDIDATES` in `src/robust_har/experiments/fakephones.py`, run `uv run poe fakephones`, compare with the baseline row.
2. Freeze the model, then T-025 (report/HLD/EXP text rewrite with the final numbers).
3. T-012/T-013 report and submission pack.

## Notes for next session
- `poe fakephones` takes ~80 s per candidate (30 phones + LODO); `--quick` is not wired through `poe` (use `uv run har-experiments --only fakephones --quick`).
