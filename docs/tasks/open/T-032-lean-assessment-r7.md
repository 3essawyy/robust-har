# T-032: Assess the lean pipeline (feat/oob-adaptive) against R6; release R7

- **Status:** In review (PR open on `feat/oob-assessment`; moves to `archive/tasks-closed/` when merged)
- **Phase:** P2
- **Target:** S008
- **Modules:** models, experiments, inference, deploy
- **Requirements:** REQ-* (accuracy under device shift, per-record time)
- **Depends on:** T-031
- **Plan:** in this file (Notes / log); agreed with the team in chat before coding
- **TCs:** TC-010 (Docker build + run; re-run 2026-12-11 with R7)
- **ADRs:** ADR-020
- **Session:** S008
- **Branch / PR:** `feat/oob-assessment` (named by the team) / PR opened in S008

## Goal
A team member (Mohamed Ashraf) rebuilt the pipeline on an orphan branch and reported LODO 98.52 % against R6's 97.71 %. Verify the claim from source, compare it with R6 on one harness, try hybrids, and ship the best model if it earns it.

## Scope
- In: faithful port (`models/lean.py`), shared harness (`experiments/assessment.py`), hybrids, nested weight tuning, R7 config + training + inference + Docker, docs.
- Out: rewriting the notebooks and the report text for R7 (T-033, T-025); the Hugging Face Space update (later, bonus).

## Acceptance criteria
- [x] His number reproduced from source (98.49 %; nested weights 98.52 %)
- [x] One harness for every candidate: LODO, fake phones (+ tiny stratum), attacks, latency
- [x] Rule applied as locked; the post-hoc amendment recorded (EXP-011 §5)
- [x] R7 trained, `infer.py` contract check on the holdout folder, Docker build + run
- [x] `poe check` green; dataset tests raised to the R7 floor (0.974)
- [ ] PR merged (team decision), tag `r7`

## Notes / log
- 2026-12-11: port + reproduction; harness run (54 min, 9 candidates); attack bias found (LODO-fold attacks stack a second offset level for R6), attacks re-scored on clean Device_B rows; no candidate passes the locked rule; the team amends it; second round (rule fixed in advance) picks LGB+SVM + corrector; R7 wired into training/inference; LightGBM made a runtime dependency; Docker links scikit-learn's libgomp (Debian mirror unreachable from the build network).

## Explain it (code-defense prep)
- **What changed:** the shipped model is a new family. It is single-sample: each record is classified on its own, with no folder statistics. It keeps R6's offset corrector, then the lean preprocessor and a LightGBM + SVM soft vote.
- **Why this design:** it wins LODO by 0.75 pp and every fake-phone cell (EXP-011). It no longer depends on folder shape, which was R6's weak spot (one-activity folders). LightGBM is what lifts LODO (alone 98.42 %).
- **How it works:** `models/lean.py`: `LeanEnsemble.fit` → `OffsetCorrector` fitted on Device_B → `LeanPreprocessor` (`extract_and_mask`: keep 0-14 and 266-560, row-centre 15-64, flag |x| > 1.05) → `StandardScaler` → flagged entries set to 0 → LightGBM and SVC trained on the 360 features. `predict_proba` averages them 0.65/0.35. `models/final.py`: `R7_CONFIG`, `SHIPPED_CONFIG`, `build`. The inference path calls `adapt` (does nothing) and `predict_one` per record.
- **Likely examiner questions + answers:**
  - *Why zero the out-of-bounds values?* After z-scoring, 0 is the training mean: an entry pushed out of [-1, 1] by a shift is replaced by "no information" instead of a wild value.
  - *Why row-centre 15-64?* Device_A carries a constant +12.5 there. Subtracting the record's own block mean cancels any constant offset on that block, without needing a reference.
  - *Isn't hard-coding 15-64 / 65-265 overfitting?* Partly, and LODO is flattered by it (EXP-011 Q1). That is why the decision used fake phones on random blocks, and why R6's corrector stays in front for shifts elsewhere.
  - *Why no MLP?* Weights tuned inside the training device gave it 0. Dropping it removes PyTorch from training at no cost.
  - *What does R7 still get wrong?* Offsets below the OOB guard on 450-549 (91 %), and heavy noise on 15-64 (72 %).
