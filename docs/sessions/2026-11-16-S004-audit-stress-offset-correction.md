# Session S004 — 2026-11-16 — Local re-alignment, audit, stress suite, per-sample offset correction

- **Tasks touched:** T-021 (Done), T-024 (Done), T-022, T-023, T-025 (created); T-017 absorbed
- **Branches / PRs:** `exp/T-021-audit-lodo-stress` -> PR #4; `docs/T-024-drawio-diagrams` -> PR #5; both squash-merged to `main`
- **First local session** (Windows, Claude Code). Earlier sessions were cloud web chats.

## Alignment (grill-me interview with the user)
| Topic | Decision |
|---|---|
| Phase goal | Re-audit data and approach, stress-test, then chase accuracy first and speed second. Submission is course week 13 (now week 9) |
| Eval labels | Build both a Device_B-only and a train-on-everything model; ship per staff answer (T-023) |
| Speed budget | Any measurable accuracy gain wins while per-sample time stays under about 5 ms |
| Must-survive cases | Claude leads and documents every cut (ADR-014) |
| Staff questions | Not sent now; kept in `docs/RefrenceDocs/staff-questions.md`, with a new "risky assumptions" table |
| Git (local sessions) | Branch per task, PR, squash-merge to `main`; pull first (teammates may push) |
| Docs | Lean: EXP per experiment, ADR per shipped-model decision, task table, one session log |
| Old version | Preserved as tag `v1-webchat-baseline` and branch `baseline/v1-webchat` |

## Done
- Dataset downloaded locally (`uv run poe data`); S003 result reproduced exactly (97.31 %).
- **Audit (EXP-008):** the released device shift is one constant +10 offset on features 0-100; the S003 model collapses (12-65 %) when a device's activity mix is skewed, and on minority devices, tiny folders and outliers.
- **v2 shipped (ADR-014):** per-sample offset correction + training statistics + RBF SVM; batch z-scoring only behind a gate. Validation 97.38 %, skewed mixes 93-100 %, per-file runs 97 %, 20 % outliers 96.7 %.
- **T-024 draw.io diagrams (Done, PR #5):** `docs/architecture/system-architecture.drawio` and `HLD.drawio` (inference + training pages). Valid XML, but the layout has not been reviewed in draw.io yet.
- New experiment stage `stress` (E8), new module `preprocessing/offset.py`, 1 new test, `models/model.pkl` retrained (5.5 MB).

## Feedback loop
| Check | Finding | Change |
|---|---|---|
| Skewed-mix scenarios | v1 12-65 % | per-sample correction; the default route no longer uses device statistics |
| Port vs prototype | identical predictions, batch vs single sample | - |
| Python edit on Windows | default cp1252 write corrupted a UTF-8 source file | restored from git; always pass `encoding="utf-8"` |
| `smalln` stage | built its variants from the shipped config, which changed | pinned to `V1_CONFIG` (it documents v1) |
| Timing | 0.50 -> 0.63 ms per sample | accepted for now; T-022 |

## Watch
- v2 is worse than v1 under drift and mild generic affine shifts (ADR-014 cuts). Revisit if staff say such devices exist (assumption A2).
- Hyperparameters are still v1's, tuned on validation. The honest unseen-device estimate is 96.4-98.1 % (leave-one-device-out).
- **The report PDF and several docs still describe v1** (T-025). The final numbers in `report/generated/` are already v2.
- Most remaining errors are Sitting vs Standing; that is the main accuracy lever left (T-018).

## Next
1. T-022: re-tune under leave-one-device-out; speed.
2. T-023: train-on-everything variant.
3. T-018: Sitting/Standing second stage, judged by leave-one-device-out.
4. T-016: Python compatibility. T-025: report rewrite.
5. User: confirm the risky assumptions with the TAs (A2, A1, A9, A6 first).
