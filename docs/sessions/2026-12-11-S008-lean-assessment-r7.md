# Session S008 — 2026-12-11 — Lean pipeline assessed against R6; release R7

- **Tasks touched:** T-032 (in review), T-033 (new)
- **Branches / PRs:** `feat/oob-assessment` from `main` → PR (open, not merged: team decision). Source branches: `origin/feat/lean-pipeline`, `origin/feat/oob-adaptive` (Mohamed Ashraf; orphan history, no common commit with `main`).

## Done
- Reviewed the team member's branches: a from-scratch single-sample pipeline (hard-coded blocks, row-centring, OOB guard, LightGBM + residual MLP + SVM) with its own evaluator; same data (Device_A + Device_B, 7209 rows).
- Ported it faithfully to `robust_har.models.lean` and reproduced it from source: LODO 98.49 % (his 98.52 %). Nested weights 98.52 %; MLP seeds ±0.01 pp.
- Built one harness (`har-experiments --only assessment`, EXP-011): LODO, fake phones plus a tiny-offset stratum, his six attacks plus five of ours, latency, nested weights.
- Found a bias in the LODO-fold attacks (a second offset level for R6) and re-scored the attacks on clean Device_B rows.
- No candidate passed the rule locked before the run. The team amended it after seeing the results (EXP-011 §5). A second round with a rule fixed in advance picked **R7 = lean LightGBM + SVM (0.65/0.35) behind R6's offset corrector**.
- R7: LODO 98.53 / 98.39 %. Wins all 24 fake-phone cells (mean 88.0 → 96.5 %). Loses one tiny-offset attack (−6.1 pp). 2.3 ms/record.
- Wired R7 in: `LeanConfig`, `R7_CONFIG`, `SHIPPED_CONFIG`, `build()`; the bundle and inference accept either family; `poe train` retrained `models/model.pkl`; `infer.py` holdout contract check; Docker build + run (TC-010).
- LightGBM became a runtime dependency (PyTorch: separate `assessment` extra, kept out of CI). Docker links scikit-learn's libgomp, because the Debian mirror was unreachable from this network.
- Credit: the port commit is co-authored by Mohamed Ashraf.

## Decisions (with ADR links)
- [ADR-020](../decisions/ADR-020-ship-lean-corrector-r7.md): ship R7 (proposed until the PR is merged).
- Adoption-rule amendment for R7 (post hoc), recorded in [EXP-011](../experiments/EXP-011-lean-head-to-head-r7.md) §5.

## Open items / blockers
- Notebooks and report text still describe R6 (T-033, T-025).
- `SVC(probability=True)` is deprecated in scikit-learn 1.9 (pinned; fix before upgrading).
- The Hugging Face Space (bonus) still serves R6: update it after the merge (the team asked to do this later).
- Staff question A10 (public UCI HAR) still open (ADR-018).

## Next steps (in order)
1. Team reviews the PR; merge, then tag `r7` on `main` and move T-032 to `closed/`.
2. T-033 notebooks for R7; T-025 report + module docs.
3. HF Space on R7 (bonus).
4. Possible R8 lever: the OOB-adaptive switch fixes noise on 15-64 (72 → 95 %) but costs the combined attack (EXP-011).

## Notes for next session
- `har-experiments --only assessment` takes about 55 min (9 candidates) and needs the `research` and `assessment` extras (PyTorch). `--only` runs merge into the existing `assessment.json`.
- `FINAL_CONFIG` still means R6 (the HARPipeline reference); the shipped config is `SHIPPED_CONFIG`.
