# Session S008 — 2026-12-11 — Lean pipeline assessed against R6; release R7

- **Tasks touched:** T-032, T-033, T-034 (all in review, PR #17), T-025 (in progress)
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
- CI fix: mypy now treats torch as optional (CI has no `assessment` extra); PR #17 green.
- **T-033:** both notebooks rebuilt for R7 (`_build_notebooks.py`) and executed without errors; numbers match EXP-011.
- **T-034 / ADR-021:** docs centralized (117 files in 12 folders → `START-HERE.md`, `hld.md`, `lld/`, `source-of-truth/`, `decisions/`, `experiments/`, `tasks/`, `sessions/`, `guides/`, `reports/`, `archive/`). HLD and all LLD files rewritten for R7. Link checker in `poe check`. HLD + LLD compile to `docs/reports/design/design.pdf` (`poe design`, Docker). Root README updated for R7.

## Decisions (with ADR links)
- [ADR-020](../decisions/ADR-020-ship-lean-corrector-r7.md): ship R7 (proposed until the PR is merged).
- [ADR-021](../decisions/ADR-021-centralized-docs.md): centralized docs; plans move into task files.
- Adoption-rule amendment for R7 (post hoc), recorded in [EXP-011](../experiments/EXP-011-lean-head-to-head-r7.md) §5.

## Open items / blockers
- Report text and Explain-it sections still describe R6 (T-025).
- `SVC(probability=True)` is deprecated in scikit-learn 1.9 (pinned; fix before upgrading).
- The Hugging Face Space (bonus) still serves R6: update it after the merge (the team asked to do this later).
- Staff question A10 (public UCI HAR) still open (ADR-018).

## Next steps (in order)
1. Team reviews PR #17; merge, then tag `r7` on `main` and move T-032..T-034 to `docs/archive/tasks-closed/`.
2. T-025: report text for R7; then rebuild the zip (TC-013).
3. HF Space on R7 (bonus).
4. Possible R8 lever: the OOB-adaptive switch fixes noise on 15-64 (72 → 95 %) but costs the combined attack (EXP-011).

## Notes for next session
- **Where things are now (ADR-021):** start at `docs/START-HERE.md`; design = `docs/hld.md` + `docs/lld/`; status = `docs/tasks/README.md`; old tasks/plans/v1 HLD = `docs/archive/`. Done tasks move to `docs/archive/tasks-closed/`; plans go in the task file's Plan section.
- After any edit to `hld.md` or `lld/*.md`: `uv run poe design` (needs Docker running) rebuilds `docs/reports/design/design.{tex,pdf}`; commit both. `poe check` includes the link checker (`tests/test_docs.py`).
- PR #17 holds T-032, T-033, T-034 (commits up to `df8ea73`); at session end the Docker CI job passed and the Python job was still running: check `gh pr checks 17` first.
- An empty `docs/RefrenceDocs/` folder may remain locally (it was held open by another program); it is untracked; delete it.
- Rebuild `dist/code_4.zip` (`HAR_TEAM=4 uv run poe package`) only after T-025 updates the report text.
- `har-experiments --only assessment` takes about 55 min (9 candidates) and needs the `research` and `assessment` extras (PyTorch). `--only` runs merge into the existing `assessment.json`.
- `FINAL_CONFIG` still means R6 (the HARPipeline reference); the shipped config is `SHIPPED_CONFIG`.
