# T-031: Release R6 (block fill + gate 0.15)

- **Status:** Done
- **Phase:** M1
- **Modules:** models, experiments, docs
- **Depends on:** T-030
- **ADRs:** [ADR-019](../../decisions/ADR-019-block-fill-and-gate.md)
- **Session:** S007
- **Branch:** `release/T-031-r6`

## Goal
Ship the T-030 winner as R6 with a fallback one step away.

## Acceptance criteria
- [x] `FINAL_CONFIG = FILL_G15_CONFIG`; `models/model.pkl` retrained (7209 rows, A + B)
- [x] `uv run poe check` green (78 passed); holdout contract 99.93 %; speed same as R5 (3 alternating runs)
- [x] `uv run poe experiments` re-run: every `docs/reports/results/*.json` and `generated/*.tex` now come from R6
- [x] [EXP-010](../../experiments/EXP-010-levers-and-block-fill.md), ADR-019, [releases.md](../../source-of-truth/releases.md) R6 section
- [x] Tags: `r5` (fallback, `9d4a37c`) and `r6` (this release)

## Explain it
- **What:** the shipped model now corrects whole shifted blocks, and uses a gate of 0.15.
- **Fallback:** if anything goes wrong, set `FINAL_CONFIG = R5_CONFIG` in `models/final.py` and run `uv run poe train`, or check out tag `r5`.
- **Examiner question:** "How did you decide to ship it?" With a rule fixed before the runs: LODO may not drop by more than 0.1 pp, at least +1 pp somewhere, no cell worse by more than 1 pp.
