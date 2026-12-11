# T-033: Update both notebooks for R7

- **Status:** In review (PR #17)
- **Phase:** P2
- **Target:** before submission
- **Modules:** notebooks, docs
- **Depends on:** T-032
- **ADRs:** ADR-020
- **Session:** S008
- **Branch / PR:** `feat/oob-assessment` / PR #17 (the user chose one PR for T-032..T-034)

## Goal
`notebooks/robust_har_pipeline.ipynb` (deliverable, goes in the zip) and `robust_har_walkthrough_detailed.ipynb` (oral prep) say "shipped model R6" and walk through the HARPipeline only. Add the R7 path: corrector → lean preprocessor (blocks, row-centring, OOB guard) → LightGBM + SVM, plus the EXP-011 comparison, built through `notebooks/_build_notebooks.py`.

## Acceptance criteria
- [x] Both notebooks name R7 as shipped and run end to end on `data/` (executed in S008: no errors, no unexecuted cells)
- [x] A section per new component with an owner and examiner questions (detailed notebook: sections 5, 6, 9)
- [x] Numbers come from `docs/reports/results/assessment.json`, not typed by hand (the EXP-011 table cell); prose quotes EXP-011

## Notes / log
- 2026-12-11: `_build_notebooks.py` rewritten: new cells `LEAN_PRE`, `R7_FIT`, `EXP011`; `NAIVE`/`LODO` compare R5, R6 and R7 via `final.build`; R6's classifier kept as background (`SELECT_R6`). Live results: cross-device naive 58.2 / 64.0 %, R6 97.7 / 97.7 %, R7 98.4 / 98.5 %; R7 validation 99.24 %; LODO R7 98.53 / 98.39 %; phones mean R7 96.49 % vs R6 88.05 % (matches EXP-011).

## Explain it (code-defense prep)
- **What changed:** both notebooks now walk through R7 (corrector → lean preprocessor → LightGBM + SVM) and show EXP-011; R1-R6 stay as background.
- **Why this design:** the notebooks import `robust_har` and build every model with `final.build`, so they cannot drift from the shipped code.
- **Likely examiner question:** *Why does the notebook show R6 at all?* R7 reuses R6's corrector, and R6 is the fallback; the contrast explains what each part adds.
