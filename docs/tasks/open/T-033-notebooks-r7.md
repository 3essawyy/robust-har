# T-033: Update both notebooks for R7

- **Status:** Todo
- **Phase:** P2
- **Target:** before submission
- **Modules:** notebooks, docs
- **Depends on:** T-032
- **ADRs:** ADR-020
- **Branch / PR:** `docs/T-033-notebooks-r7` / —

## Goal
`notebooks/robust_har_pipeline.ipynb` (deliverable, goes in the zip) and `robust_har_walkthrough_detailed.ipynb` (oral prep) say "shipped model R6" and walk through the HARPipeline only. Add the R7 path: corrector → lean preprocessor (blocks, row-centring, OOB guard) → LightGBM + SVM, plus the EXP-011 comparison, built through `notebooks/_build_notebooks.py`.

## Acceptance criteria
- [ ] Both notebooks name R7 as shipped and run end to end on `data/`
- [ ] A section per new component with an owner and examiner questions (detailed notebook)
- [ ] Numbers come from `docs/reports/results/assessment.json`, not typed by hand
