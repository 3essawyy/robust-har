# Working agreement for Claude on Robust HAR

Read this first in every session. It is the operating manual for whoever (Claude or a human) continues the work. Mirrors the GATP repo's system, adapted to an ML project.

## Roles
- Team 4, three members (names and module owners: [docs/lld/README.md](docs/lld/README.md)). Claude plans, implements, experiments and tests.
- No PR review. Claude opens and squash-merges its own PRs.
- Each module has a component owner (recorded in [docs/lld/README.md](docs/lld/README.md)). Owners prepare for the oral discussion through the task docs' **Explain it** sections.

## Session protocol
**Start of session**
1. Read [docs/START-HERE.md](docs/START-HERE.md) once, then the latest file in `docs/sessions/` (handoff + next steps).
2. Read `docs/tasks/README.md` (status = source of truth).
3. Read the task file (including its **Plan** section), the [HLD](docs/hld.md) and the LLD files (`docs/lld/<module>.md`) it touches.

**During**
- **Test every step and let the result steer the next one** (user instruction, S001). After each change: run the relevant tests, and — whenever the dataset is available — re-run the affected experiment or `infer.py` on `data/holdout/data` (`poe holdout`) and compare with the last recorded numbers in `docs/reports/results/`. Report regressions instead of hiding them.
- New task files start in `docs/tasks/open/` (from `docs/tasks/_TEMPLATE.md`); a task file moves to `docs/archive/tasks-closed/` in the PR that marks it Done.
- Cloud sessions push to their designated `claude/*` branch and squash-merge PRs from it (ADR-011); local work uses `<type>/T-NNN-short-slug` branches.
- Write or update the task file's **Plan** section before coding non-trivial tasks (old `PLAN-NNN` files are in `docs/archive/plans/`).
- Record any new decision as an ADR in `docs/decisions/`. Record every experiment run that changes a conclusion in `docs/experiments/`.

**End of session**
1. Update task status in `docs/tasks/README.md` and the task file.
2. Write `docs/sessions/YYYY-MM-DD-SNNN-slug.md` using the template (done, decisions, open items, next steps).
3. Push, open the PR, squash-merge to `main`.

## Definition of Done (every task)
- [ ] Code implemented; tests written and passing (`uv run poe check`, CI green)
- [ ] Verified on the real dataset when it is relevant (numbers recorded in `docs/reports/results/` or the task log)
- [ ] Design docs updated: `docs/lld/<module>.md`, and `docs/hld.md` if the pipeline, flows or module map changed; design PDF rebuilt (`uv run poe design`)
- [ ] Task doc complete, including the **Explain it** section (what, why, how it works, likely examiner questions)
- [ ] Acceptance TCs in `docs/source-of-truth/acceptance-tests.md` updated (IDs + status)
- [ ] ADR added if a decision was made
- [ ] Guides (`docs/guides/`) updated if setup or usage changed
- [ ] Session log written
- [ ] Task file moved from `docs/tasks/open/` to `docs/archive/tasks-closed/`
- [ ] PR merged (squash) to `main`

## Conventions
- IDs: `T-NNN` task, `PLAN-NNN` plan (archived; plans now live in the task file), `ADR-NNN` decision, `TC-NNN` acceptance test case, `REQ-NN` requirement, `SG-NNN` system guide, `EXP-NNN` experiment record, `SNNN` session.
- Docs layout ([ADR-021](docs/decisions/ADR-021-centralized-docs.md)): `START-HERE.md`, `hld.md`, `lld/`, `source-of-truth/`, `decisions/`, `experiments/`, `tasks/`, `sessions/`, `guides/`, `reports/`, `archive/`. Do not add new top-level docs folders.
- Every docs folder has a `README.md` index. Add a row whenever you add a file. `tools/check_doc_links.py` (in `poe check` via `tests/test_docs.py`) must stay green.
- Cross-link by ID and relative link. Never duplicate content; link to it.
- Report numbers come from `docs/reports/generated/*.tex`, written by `uv run poe experiments`. Never type a result into the report by hand.
- Release: tag `submission` on `main` when the zip is handed in.
- Commit messages: `T-NNN: imperative summary` (a PR closing several tasks: `T-NNN..T-MMM: …`).

## Non-negotiable project rules (from the brief + kickoff decisions)
- **Only the TA re-release `data/Student_Release_v2/Device_*` is used** (ADR-015); the first release and its `eval_data` are retired. Held-out rows (the 20 % split, a leave-one-device-out fold, `data/holdout`) never fit the model that scores them. Leave-one-device-out is the accuracy estimate; the shipped model (trained on all rows) scoring the holdout is a contract check only.
- Test-time adaptation may use the **unlabeled** test features only (ADR-004); its cost is amortized into every line of `time.txt`, never hidden.
- The dataset is never committed (`data/` is gitignored). The model bundle `models/model.pkl` is committed (ADR-008).
- `infer.py` must keep the brief's contract (§9): numeric file order, one integer 0–5 per line in `results.txt`, one 3-decimal time per line in `time.txt`, both in the working directory. `tests/test_inference.py` guards this.
- Accuracy dominates the ranking, then runtime: don't trade accuracy for speed without an ADR.
- Never weaken a test or an assertion to make it pass; never tune on the hidden test set (we don't have it).
- No paid services or secrets in the repo.
