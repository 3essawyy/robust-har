# Working agreement for Claude on Robust HAR

Read this first in every session. It is the operating manual for whoever (Claude or a human) continues the work. Mirrors the GATP repo's system, adapted to an ML project.

## Roles
- Team 4, three members (names: [docs/ws/design/lld/overview.tex](docs/ws/design/lld/overview.tex)). The brief requires a Workload Distribution section in the report (contributions), not module ownership; do not add owner labels to deliverables. Claude plans, implements, experiments and tests.
- No PR review. Claude opens and squash-merges its own PRs.
- Every member must understand every phase for the oral discussion (REQ-G2); they prepare through the task docs' **Explain it** sections (in `docs/ws/log/tasks.md`) and the study guide in `docs/ws/log/guides.md`.

## Session protocol
**Start of session**
1. Read [docs/ws/README.md](docs/ws/README.md) once, then the latest file in `docs/ws/sessions/` (handoff + next steps).
2. Read the status table at the top of [docs/ws/log/tasks.md](docs/ws/log/tasks.md) (status = source of truth).
3. Read the task's section in that file (including its **Plan**), and the HLD / LLD chapters it touches (`docs/ws/design/hld/`, `docs/ws/design/lld/<module>.tex`).

**During**
- **Test every step and let the result steer the next one** (user instruction, S001). After each change: run the relevant tests, and — whenever the dataset is available — re-run the affected experiment or `infer.py` on `data/holdout/data` (`poe holdout`) and compare with the last recorded numbers in `docs/ws/report/results/`. Report regressions instead of hiding them.
- A new task is a new section in `docs/ws/log/tasks.md` plus a row in its status table. When it is Done, shrink its section to the table row (history is in git).
- Cloud sessions push to their designated `claude/*` branch and squash-merge PRs from it (ADR-011); local work uses `<type>/T-NNN-short-slug` branches.
- Write or update the task section's **Plan** before coding non-trivial tasks.
- Record any new decision as an ADR section in `docs/ws/log/decisions.md` (add its table row). Record every experiment run that changes a conclusion in `docs/ws/log/experiments.md`.

**End of session**
1. Update task status in the table of `docs/ws/log/tasks.md` and the task's section.
2. Write `docs/ws/sessions/YYYY-MM-DD-SNNN-slug.md` using the template (done, decisions, open items, next steps).
3. Push, open the PR, squash-merge to `main`.

## Definition of Done (every task)
- [ ] Code implemented; tests written and passing (`uv run poe check`, CI green)
- [ ] Verified on the real dataset when it is relevant (numbers recorded in `docs/ws/report/results/` or the task log)
- [ ] Design docs updated: `docs/ws/design/lld/<module>.tex` (incl. its code map), and `docs/ws/design/hld/` if the pipeline, flows or module map changed; diagrams re-exported if touched; `docs/Design.pdf` rebuilt (`uv run poe design`)
- [ ] Task section complete, including **Explain it** (what, why, how it works, likely examiner questions)
- [ ] Acceptance TCs in `docs/ws/log/acceptance.md` updated (IDs + status)
- [ ] ADR added if a decision was made
- [ ] Guides (`docs/ws/log/guides.md`) updated if setup or usage changed
- [ ] Session log written
- [ ] PR merged (squash) to `main`

## Conventions
- IDs: `T-NNN` task, `PLAN-NNN` plan (archived; plans now live in the task file), `ADR-NNN` decision, `TC-NNN` acceptance test case, `REQ-NN` requirement, `SG-NNN` system guide, `EXP-NNN` experiment record, `SNNN` session.
- Docs layout (ADR-022 in `docs/ws/log/decisions.md`): `docs/` holds `Report.pdf`, `Design.pdf`, `source-of-truth/` (only what we were *given*) and `ws/` (`sessions/`, `log/`, `design/`, `report/`). Do not add top-level folders to `docs/` or `docs/ws/`; new records are sections in the matching `ws/log/*.md` file. See [docs/ws/README.md](docs/ws/README.md).
- **Internal vs deliverable:** `ws/log/` and `ws/sessions/` may cite IDs; `ws/design/` (HLD + LLD, LaTeX) and `ws/report/` never cite IDs or link into the logs; they state the reasoning in full. `tests/test_docs.py` enforces this and the link check (`tools/check_doc_links.py`).
- Diagrams are `.drawio` in `docs/ws/design/diagrams/` (use the doc-arch-drawio-v2 skill, export PNG, inspect it).
- Cross-link by ID and relative link inside the logs. Never duplicate content; link to it.
- Report numbers come from `docs/ws/report/generated/*.tex`, written by `uv run poe experiments`. Never type a result into the report by hand.
- Release: tag `submission` on `main` when the zip is handed in.
- Commit messages: `T-NNN: imperative summary` (a PR closing several tasks: `T-NNN..T-MMM: …`).

## Non-negotiable project rules (from the brief + kickoff decisions)
- **Only the TA re-release `data/Student_Release_v2/Device_*` is used** (ADR-015); the first release and its `eval_data` are retired. Held-out rows (the 20 % split, a leave-one-device-out fold, `data/holdout`) never fit the model that scores them. Leave-one-device-out is the accuracy estimate; the shipped model (trained on all rows) scoring the holdout is a contract check only.
- Test-time adaptation may use the **unlabeled** test features only (ADR-004); its cost is amortized into every line of `time.txt`, never hidden.
- The dataset is never committed (`data/` is gitignored). The model bundle `models/model.pkl` is committed (ADR-008).
- `infer.py` must keep the brief's contract (§9): numeric file order, one integer 0–5 per line in `results.txt`, one 3-decimal time per line in `time.txt`, both in the working directory. `tests/test_infer.py` guards this.
- Accuracy dominates the ranking, then runtime: don't trade accuracy for speed without an ADR.
- Never weaken a test or an assertion to make it pass; never tune on the hidden test set (we don't have it).
- No paid services or secrets in the repo.
