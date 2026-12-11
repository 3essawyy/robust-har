# Tasks

Status table (the source of truth for status) followed by the open task files. A task that is Done keeps only its row; its history is in git. Weeks are relative (W+0 = week of 2026-11-04).

Milestone: **M1 = submission** (report PDF, `code_<team>.zip`, model, Dockerfile, optional HF link) · **M2 = oral discussion**

| ID | Title | Modules | Depends on | Target | Status |
|---|---|---|---|---|---|
| T-001 | Docs scaffold, REQs, HLD, ADRs, task breakdown | docs | — | W+0 | Done |
| T-002 | Repo skeleton, tooling, CI | all | T-001 | W+0 | Done |
| T-003 | Data module: loaders, numeric ordering, download | data | T-002 | W+0 | Done |
| T-004 | EDA + shift diagnosis (E1) | experiments | T-003 | W+0 | Done |
| T-005 | Per-device standardization, clipping, device discovery | preprocessing | T-004 | W+0 | Done |
| T-006 | Feature selection / reduction | features | T-004 | W+0 | Done |
| T-007 | Model zoo, pipeline, CV protocols, comparison + tuning (E2–E4) | models, experiments | T-005, T-006 | W+0 | Done |
| T-008 | Metrics, error analysis, robustness curves (E5–E6) | evaluation, experiments | T-007 | W+0 | Done |
| T-009 | `infer.py`: ordering, formats, amortized timing, fast SVM path | inference, models | T-007 | W+0 | Done |
| T-010 | Dockerfile + CI build-and-run | deploy | T-009 | W+0 | Done |
| [T-011](tasks.md#t-011) | Bonus: Gradio app + HF Space bundle | deploy | T-009 | W+0 | Done (deploy by team: Todo) |
| [T-012](tasks.md#t-012) | LaTeX report wired to generated results | report | T-008 | W+0 | Draft compiled; team block filled (S007); workload table, course template and T-025 text pending |
| [T-013](tasks.md#t-013) | Submission zip, README, final checks, tag | deploy, docs | T-010, T-012 | before deadline | Todo (script + TC-013 verified; team 4: `HAR_TEAM=4`; notebook in the zip) |
| [T-014](tasks.md#t-014) | Literature survey: verify every citation, extend related work | report | T-012 | before deadline | Todo (team) |
| T-015 | Small test sets: LR fallback + lower split/stats minimums (E7) | models, preprocessing, experiments | T-009 | W+0 | Done |
| [T-016](tasks.md#t-016) | Python-version compatibility of the non-Docker path | deploy, inference | T-013 | next session | Todo |
| T-017 | Outlier-robust (trimmed) per-device statistics | preprocessing | T-005 | next session | Done (absorbed by T-021) |
| [T-018](tasks.md#t-018) | Sitting/Standing second stage (optional) | models | T-016, T-017 | optional | Todo |
| [T-019](tasks.md#t-019) | Timing check on the slowest team machine | inference | — | before submission | Todo (team) |
| [T-020](tasks.md#t-020) | Oral discussion preparation (SG-006) | docs | — | before discussion | Todo (team) |
| T-021 | Audit + stress suite + per-sample offset correction (EXP-008, ADR-014) | preprocessing, models, experiments | T-015 | S004 | Done (absorbs T-017: 20 % outliers 86 → 97 %) |
| T-022 | Re-tune with leave-one-device-out + fake phones; pool vs align (EXP-009, ADR-017) | models, experiments | T-021 | S006 | Done (reference = Device_B, gate 0.1; no speed regression) |
| T-023 | Train-on-everything variant (Device_B + eval) beside the B-only model; ship per staff answer A1 | models | T-022 | S005 | Done (obsolete: superseded by T-027, ADR-015) |
| T-024 | draw.io diagrams: system architecture + HLD (`docs/architecture/`) | docs | T-021 | S004 | Done (layout not yet reviewed visually; `HLD.md` text still describes v1, see T-025) |
| [T-025](tasks.md#t-025) | Rewrite report, module docs and Explain-it sections for v2 (they still describe v1) | report, docs | T-022 | before submission | In progress (HLD + LLD rewritten for R7 in T-034; report text, Explain-it left) |
| T-026 | Task docs in open/ and closed/ (ARCHP format) | docs | — | S005 | Done |
| T-027 | Switch to dataset v2 (TA re-release); retire eval_data | data, experiments, models | T-026 | S005 | Done |
| T-028 | Align repository layout with ARCHP (report → docs/reports, results, scripts → tools) | docs, deploy | T-027 | S005 | Done |
| T-029 | Rename NNP → Robust HAR (package `robust_har`, CLI `har-*`) | all | T-022 | S007 | Done (R5 retrained, numbers identical) |
| T-030 | Contiguous block fill in the offset corrector (levers 2 + 4), named release configs | preprocessing, experiments | T-029 | S007 | Done (fill + gate 0.15 = R6 candidate) |
| T-031 | Release R6: ship fill + gate 0.15, retrain, full experiments, tags r5/r6 | models, experiments, docs | T-030 | S007 | Done |
| [T-032](tasks.md#t-032) | Assess the lean pipeline (feat/oob-adaptive) vs R6 on one harness; release R7 (lean LGB+SVM + R6 corrector) | models, experiments, inference, deploy | T-031 | S008 | Done (PR #17) |
| [T-033](tasks.md#t-033) | Update both notebooks for R7 | notebooks, docs | T-032 | S008 | Done (PR #17) |
| [T-034](tasks.md#t-034) | Centralize the docs (ADR-021): START-HERE, one HLD, LLD per module, source-of-truth, archive; HLD + LLD as one LaTeX/PDF | docs, tools | T-032 | S008 | Done (PR #17) |
| [T-035](tasks.md#t-035) | Submission cleanup: descriptive config names, no internal IDs / release names / workspace paths in shipped code and notebooks; zip = code + model | models, experiments, notebooks, deploy, tools | T-034 | S009 | In progress |
| T-036 | Teammate's block-masked trigger for the OOB-adaptive ensemble (EXP-012); adopt only under the locked rule | models, experiments | T-035 | S009 | Done (not adopted: phones 96.28 < 96.99; R7 stays) |
| [T-037](tasks.md#t-037) | Compress the code to the submitted pipeline (42 → 8 modules); report metrics from held-out predictions (Ahmed's issue) | all | T-036 | S009 | Review (PR #20) |
| [T-038](tasks.md#t-038) | Rewrite the report and the design document around the shipped model | docs, evaluate | T-037 | S009 | Review |


<a id="t-011"></a>

## T-011: Bonus — Gradio app + Hugging Face Space bundle

- **Status:** Done (code) · Deploy: Todo (team account)
- **Phase:** M1
- **Modules:** [deploy](../design)
- **Requirements:** REQ-S5
- **Depends on:** T-009
- **ADRs:** [ADR-010](decisions.md#adr-010)
- **Guides:** [SG-004](guides.md#sg-004)
- **TCs:** TC-011

### Acceptance criteria
- [x] `uv run poe app` serves the UI locally
- [x] `tools/build_space.py` assembles a self-contained Space folder
- [ ] A team member deploys it and adds the link to README + report (TODO(team))

### Explain it (code-defense prep)
- **What:** a web demo of the same pipeline.
- **Likely questions:** *Does it adapt?* → yes when ≥ 60 files are uploaded together; otherwise training reference statistics (shown in the UI).

---


<a id="t-012"></a>

## T-012: LaTeX report wired to generated results

- **Status:** Draft — team info + course template pending
- **Phase:** M1
- **Modules:** [report](../design)
- **Requirements:** REQ-S1, REQ-G2
- **Depends on:** T-008
- **ADRs:** [ADR-012](decisions.md#adr-012)
- **TCs:** TC-012

### Acceptance criteria
- [x] All brief sections present (Abstract … Workload Distribution)
- [x] Every number from `docs/reports/generated/`; figures from `docs/reports/figures/`
- [x] Compiles with TeX Live (`latexmk -pdf main.tex`): 6 pages, no undefined references; `docs/reports/main.pdf` committed as the current draft
- [ ] Team names, number, workload table (TODO(team))
- [ ] Moved into the course Overleaf template (TODO(team): share template)
- [ ] Citations verified (T-014)

### Explain it (code-defense prep)
- **How are numbers kept correct?** `uv run poe experiments` rewrites `docs/reports/generated/macros.tex` and tables; the report only references macros like `\FinalAcc`.

---


<a id="t-013"></a>

## T-013: Submission pack

- **Status:** Todo (script done)
- **Phase:** M1
- **Modules:** [deploy](../design), docs
- **Requirements:** REQ-S2…S5, REQ-G6
- **Depends on:** T-010, T-012
- **Guides:** [SG-005](guides.md#sg-005)
- **TCs:** TC-013

### Acceptance criteria
- [x] `HAR_TEAM=<n> uv run poe package` builds `dist/code_<n>.zip` with `readme.md` (TC-013 passed with a test team number: unzipped `infer.py` → 97.31 % in a plain-pip env)
- [ ] Team number filled; zip + report PDF uploaded to the course Drive (TODO(team))
- [ ] `submission` tag on `main`

---


<a id="t-014"></a>

## T-014: Literature survey — verify citations, extend related work

- **Status:** Todo (team)
- **Phase:** M1
- **Modules:** [report](../design)
- **Requirements:** REQ-M8, REQ-G5
- **Depends on:** T-012

### Goal
Every entry in [literature.md](literature.md) / `docs/reports/refs.bib` was listed from memory; a team member must open each source (EKB, IEEE Xplore, Google Scholar), confirm bibliographic data, and add 2–4 HAR-specific domain-adaptation papers they actually read.

### Acceptance criteria
- [ ] Each `refs.bib` entry checked (mark ✓ in literature.md)
- [ ] Related-work paragraph in `sections/introduction.tex` reviewed by the citing member

---


<a id="t-016"></a>

## T-016: Python-version compatibility of the non-Docker path

- **Status:** Todo (next session)
- **Phase:** M1
- **Modules:** [deploy](../design), [inference](../design)
- **Requirements:** REQ-S2, REQ-S3
- **Source:** S002 handoff risk R1

### Goal
`pip install -r requirements.txt && python infer.py data` must work for graders who don't use Docker. Today the pins (numpy 2.5, pandas 3.1, scikit-learn 1.9) target Python 3.12–3.13 only.

### Plan
1. Create venvs for Python 3.10, 3.11, 3.12 and 3.13; try installing `requirements.txt`; record which fail.
2. If 3.10/3.11 fail: find the newest scikit-learn/numpy versions supporting them. Lower `requires-python`, re-lock, **retrain** (pickles are version-bound), re-run `poe experiments --only final`, and confirm 97.31 % ± noise.
3. Either way: README "Requirements" line naming the supported Python versions, with Docker as the guaranteed path.
4. Optional: CI matrix job running `infer.py` on synthetic data for each supported version.

### Acceptance criteria
- [ ] Documented supported Python versions, each verified
- [ ] TC-016 added (fresh venv per version → infer.py runs)

---


<a id="t-018"></a>

## T-018: Sitting/Standing second stage (optional)

- **Status:** Todo (optional; only after T-016/T-017)
- **Modules:** [models](../design)
- **Requirements:** REQ-G1
- **Source:** S002 handoff risk R5; [EXP-006](experiments.md#exp-006)

### Goal
72 of the 83 validation errors are Sitting ↔ Standing. Test a second-stage binary classifier, trained only on classes 3/4 with its own ANOVA selection, applied when the main model predicts 3 or 4. Expected gain ≤ 1 pp; must not cost more than ~0.1 ms/sample.

### Plan
1. Experiment in a new stage. Report the 3/4 confusion before and after; check that 3/4 F-scores pick different features (gravity angle features 554–560 are the likely carriers).
2. Adopt only with a validation gain ≥ 0.3 pp *and* no simulated-shift CV loss (ADR).

---


<a id="t-019"></a>

## T-019: Timing check on the slowest team machine

- **Status:** Todo (team, before submission)
- **Modules:** [inference](../design)
- **Requirements:** REQ-G1, REQ-I3

### Goal
Our latency (≈ 0.5 ms/sample) was measured on a 4-vCPU cloud container; graders' hardware is unknown.

### Steps
1. On the slowest laptop: `uv sync`, `uv run poe data`, `uv run poe infer`, `uv run poe score`.
2. Record `time_mean_ms` and the `adapt` seconds printed by `infer.py` in this file.
3. If mean > 2 ms: profile `predict_one` (support-vector count, BLAS threads) before touching the model; any accuracy-for-speed trade needs an ADR (CLAUDE.md rule).

### Results
| Machine | OS / CPU | mean ms | adapt s | accuracy |
|---|---|---|---|---|
| Cloud container (S002) | Linux, 4 vCPU | 0.47–0.49 | 0.3–0.4 | 97.31 % |

---


<a id="t-020"></a>

## T-020: Oral discussion preparation

- **Status:** Todo (team)
- **Requirements:** REQ-G2, REQ-G4
- **Guide:** [SG-006](guides.md#sg-006)

### Goal
Every member can answer the five core questions without notes, and each owner can go deep on their phase (REQ-G2: all members are graded on all phases).

### Acceptance criteria
- [ ] Each member has read the reading list in SG-006
- [ ] One mock session where each member answers the five core questions
- [ ] Owners rehearse their phase's Explain-it sections

---


<a id="t-025"></a>

## T-025: Rewrite report, module docs and Explain-it sections for v2

- **Status:** In progress (module docs + HLD done in S008 / T-034; report text and Explain-it sections left)
- **Phase:** M1
- **Modules:** [report](../design), docs
- **Depends on:** T-022
- **Session:** S004 (created)

Row created in S004; file written in T-026.

### Goal
The report PDF, `docs/architecture/HLD.md`, module docs and Explain-it sections still describe v1 (batch adaptation as the default route). Rewrite them for v2 (ADR-014) and for dataset v2 numbers once T-022 lands.

---


<a id="t-032"></a>

## T-032: Assess the lean pipeline (feat/oob-adaptive) against R6; release R7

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

### Goal
A team member (Mohamed Ashraf) rebuilt the pipeline on an orphan branch and reported LODO 98.52 % against R6's 97.71 %. Verify the claim from source, compare it with R6 on one harness, try hybrids, and ship the best model if it earns it.

### Scope
- In: faithful port (`models/lean.py`), shared harness (`experiments/assessment.py`), hybrids, nested weight tuning, R7 config + training + inference + Docker, docs.
- Out: rewriting the notebooks and the report text for R7 (T-033, T-025); the Hugging Face Space update (later, bonus).

### Acceptance criteria
- [x] His number reproduced from source (98.49 %; nested weights 98.52 %)
- [x] One harness for every candidate: LODO, fake phones (+ tiny stratum), attacks, latency
- [x] Rule applied as locked; the post-hoc amendment recorded (EXP-011 §5)
- [x] R7 trained, `infer.py` contract check on the holdout folder, Docker build + run
- [x] `poe check` green; dataset tests raised to the R7 floor (0.974)
- [ ] PR merged (team decision), tag `r7`

### Notes / log
- 2026-12-11: port + reproduction; harness run (54 min, 9 candidates); attack bias found (LODO-fold attacks stack a second offset level for R6), attacks re-scored on clean Device_B rows; no candidate passes the locked rule; the team amends it; second round (rule fixed in advance) picks LGB+SVM + corrector; R7 wired into training/inference; LightGBM made a runtime dependency; Docker links scikit-learn's libgomp (Debian mirror unreachable from the build network).

### Explain it (code-defense prep)
- **What changed:** the shipped model is a new family. It is single-sample: each record is classified on its own, with no folder statistics. It keeps R6's offset corrector, then the lean preprocessor and a LightGBM + SVM soft vote.
- **Why this design:** it wins LODO by 0.75 pp and every fake-phone cell (EXP-011). It no longer depends on folder shape, which was R6's weak spot (one-activity folders). LightGBM is what lifts LODO (alone 98.42 %).
- **How it works:** `models/lean.py`: `LeanEnsemble.fit` → `OffsetCorrector` fitted on Device_B → `LeanPreprocessor` (`extract_and_mask`: keep 0-14 and 266-560, row-centre 15-64, flag |x| > 1.05) → `StandardScaler` → flagged entries set to 0 → LightGBM and SVC trained on the 360 features. `predict_proba` averages them 0.65/0.35. `models/final.py`: `R7_CONFIG`, `SHIPPED_CONFIG`, `build`. The inference path calls `adapt` (does nothing) and `predict_one` per record.
- **Likely examiner questions + answers:**
  - *Why zero the out-of-bounds values?* After z-scoring, 0 is the training mean: an entry pushed out of [-1, 1] by a shift is replaced by "no information" instead of a wild value.
  - *Why row-centre 15-64?* Device_A carries a constant +12.5 there. Subtracting the record's own block mean cancels any constant offset on that block, without needing a reference.
  - *Isn't hard-coding 15-64 / 65-265 overfitting?* Partly, and LODO is flattered by it (EXP-011 Q1). That is why the decision used fake phones on random blocks, and why R6's corrector stays in front for shifts elsewhere.
  - *Why no MLP?* Weights tuned inside the training device gave it 0. Dropping it removes PyTorch from training at no cost.
  - *What does R7 still get wrong?* Offsets below the OOB guard on 450-549 (91 %), and heavy noise on 15-64 (72 %).

---


<a id="t-033"></a>

## T-033: Update both notebooks for R7

- **Status:** In review (PR #17)
- **Phase:** P2
- **Target:** before submission
- **Modules:** notebooks, docs
- **Depends on:** T-032
- **ADRs:** ADR-020
- **Session:** S008
- **Branch / PR:** `feat/oob-assessment` / PR #17 (the user chose one PR for T-032..T-034)

### Goal
`notebooks/robust_har_pipeline.ipynb` (deliverable, goes in the zip) and `robust_har_walkthrough_detailed.ipynb` (oral prep) say "shipped model R6" and walk through the HARPipeline only. Add the R7 path: corrector → lean preprocessor (blocks, row-centring, OOB guard) → LightGBM + SVM, plus the EXP-011 comparison, built through `notebooks/_build_notebooks.py`.

### Acceptance criteria
- [x] Both notebooks name R7 as shipped and run end to end on `data/` (executed in S008: no errors, no unexecuted cells)
- [x] A section per new component with an owner and examiner questions (detailed notebook: sections 5, 6, 9)
- [x] Numbers come from `docs/reports/results/assessment.json`, not typed by hand (the EXP-011 table cell); prose quotes EXP-011

### Notes / log
- 2026-12-11: `_build_notebooks.py` rewritten: new cells `LEAN_PRE`, `R7_FIT`, `EXP011`; `NAIVE`/`LODO` compare R5, R6 and R7 via `final.build`; R6's classifier kept as background (`SELECT_R6`). Live results: cross-device naive 58.2 / 64.0 %, R6 97.7 / 97.7 %, R7 98.4 / 98.5 %; R7 validation 99.24 %; LODO R7 98.53 / 98.39 %; phones mean R7 96.49 % vs R6 88.05 % (matches EXP-011).

### Explain it (code-defense prep)
- **What changed:** both notebooks now walk through R7 (corrector → lean preprocessor → LightGBM + SVM) and show EXP-011; R1-R6 stay as background.
- **Why this design:** the notebooks import `robust_har` and build every model with `final.build`, so they cannot drift from the shipped code.
- **Likely examiner question:** *Why does the notebook show R6 at all?* R7 reuses R6's corrector, and R6 is the fallback; the contrast explains what each part adds.

---


<a id="t-034"></a>

## T-034: Centralize the docs; HLD + LLD as one LaTeX report

- **Status:** In review (PR #17)
- **Phase:** P2
- **Modules:** docs, tools
- **Requirements:** REQ-G2
- **Depends on:** T-032
- **ADRs:** [ADR-021](decisions.md#adr-021)
- **Session:** S008
- **Branch / PR:** `feat/oob-assessment` / PR #17

### Goal
Teammates were "drowning" in 117 Markdown files. Give the docs one entry point, one HLD, one LLD file per module, a source-of-truth folder and an archive (layout inspired by Conc-ML-App), and compile the HLD + LLD into one LaTeX/PDF report.

### Plan
1. `git mv` per a fixed mapping; rewrite every relative link in the same pass (scripted).
2. Write `START-HERE.md` and a fresh `hld.md` for R7; rewrite each `lld/<module>.md` from the code.
3. Valid-for-R7 column in the ADR index; ADR-021; `CLAUDE.md` rules and the task template (Plan section) to the new layout.
4. `tools/check_doc_links.py` + `tests/test_docs.py`; `tools/build_design_report.py` + `poe design` (pandoc/XeLaTeX and mermaid-cli in Docker).

### Acceptance criteria
- [x] No broken relative link outside `docs/archive/` (`poe links`, `tests/test_docs.py`)
- [x] Nothing deleted: closed tasks, plans, v1 HLD and diagrams in `docs/archive/`
- [x] `docs/reports/design/design.pdf` (31 pages: Part I HLD, Part II LLD) and `design.tex` built from the Markdown
- [x] `CLAUDE.md`, root README, docstrings and comments point at the new paths

### Explain it (code-defense prep)
- **What changed:** where the docs live, not what they say about earlier releases; the HLD and LLD were rewritten for R7.
- **Why this design:** one entry point and one file per concern; history kept but out of the way; a link test so the structure cannot silently rot.
- **How it works:** `build_design_report.py` concatenates `hld.md` and `lld/*.md`, renders Mermaid blocks to PDF with mermaid-cli, turns relative links into GitHub links and unsupported glyphs into LaTeX math, then runs pandoc with XeLaTeX.
- **Likely examiner question:** *Is the PDF a second source that can drift?* No: it is generated; the Markdown is the only source (ADR-021).

## T-035: Submission cleanup (no internal references in the zip)

- **Status:** In progress
- **Phase:** P2
- **Modules:** models, experiments, notebooks, deploy, tools
- **Requirements:** REQ-S2, REQ-S3
- **Depends on:** T-034
- **Session:** S009
- **Branch / PR:** `chore/T-035-submission-cleanup`

### Goal
The Classroom submission holds only the code and the model. A reader of `code_<team>.zip` must not meet internal record IDs (ADR/EXP/T/SG/S...), release nicknames (R1-R7) or paths into the team workspace (`docs/ws`, `tools/`, `CLAUDE.md`), which the zip does not contain.

### Plan
1. Descriptive config names in `models/final.py`: `SVM_CORRECTED_CONFIG` (was R5), `FILL_CONFIG`, `ADAPTIVE_SVM_CONFIG` (was R6 / `FINAL_CONFIG`), `SVM_VARIANTS` (was `RELEASES`), `LEAN_CONFIG` (was R7), `ModelConfig` (was `ReleaseConfig`); `SHIPPED_CONFIG` unchanged. Experiment labels follow (`adaptive-svm`, `svm-corrected`, `adaptive-svm+soft3`, `svm-fill`); the keys in `assessment*.json` / `fakephones.json` renamed to match (numbers untouched, no re-run).
2. Strip ID citations from every shipped docstring/comment, keeping the reasoning; reword R-names; drop dead `docs/lld/*.md` pointers.
3. Notebooks: reword `_build_notebooks.py`, regenerate and execute both.
4. README rewritten as a self-contained setup/run guide (it ships as `readme.md`); `app/README.md` likewise.
5. Packager: zip = brief files + pipeline notebook + `app/` + `tests/` (minus `test_docs.py`, `test_submission.py`) + `Report.pdf`; never `docs/`, `tools/`, `data/`, `CLAUDE.md`.
6. `tests/test_submission.py` guards both (contents, and a ghost-reference scan; only `config.py` and `pyproject.toml` may name `docs/` / `tools/` paths, which they drive).
7. Verify: `poe check`, `poe package`, unzip into a clean folder, run `infer.py` there on the holdout.

### Acceptance criteria
- [x] `tests/test_submission.py` passes (and fails on the old files: 26-52 hits each)
- [x] `uv run poe check` green (96 passed)
- [x] Unzipped copy (69 files, 6.4 MB) runs `infer.py` on `data/holdout/data` in a plain pip venv: predictions identical to the repo, 1444/1444, 2.1 ms/record; the shipped tests pass there too (85 passed, 6 dataset tests skipped)
- [x] Design docs name the new identifiers (releases.tex, models.tex, deploy.tex); `Design.pdf` rebuilt (24 pages)
- [x] Both notebooks regenerated and executed: 0 errors; numbers equal the recorded ones (LODO 98.53 / 98.39, phones mean 96.49)
- [x] The shipped notebook re-runs from the unzipped copy (dataset copied in for the test): 0 errors; without the results JSON the comparison cell says so instead of crashing. No absolute local paths in outputs (guarded)

### Explain it (code-defense prep)
- **What changed:** names and comments, not behaviour. The shipped model bundle is unchanged (its metadata never held release names), so no retrain.
- **Why:** the zip is read by people who never saw our logs; an ID or a release nickname there points at nothing. The internal logs keep their IDs for the team; the mapping R5/R6/R7 -> config names is in the HLD releases chapter.
- **How the guard works:** it asks the packager for the exact file list it would zip and scans every text file with one regex (record IDs, R1-R7, stage prefixes, workspace paths). Session IDs are matched as `S0NN` so ruff's `S1xx`-`S7xx` rule codes do not trip it.
- **Likely examiner question:** *Why are tests in the zip but not `test_docs.py`?* It checks the team workspace, which is not shipped; it would fail on a grader's machine for a reason unrelated to the code.

## T-037: Compress the code to the submitted pipeline

- **Status:** Review (PR #20)
- **Modules:** all
- **Depends on:** T-036
- **Session:** S009
- **Branch / PR:** `refactor/T-037-compress`

### Goal
Teammates are "drowning": 42 source files for a model that needs two of them. Keep only the shipped pipeline (offset corrector → lean preprocessor → LightGBM + SVM) and what it uses, in 8 flat modules; and fix the report metrics, which scored the shipped model on the rows it trained on (100 %, raised by Ahmed).

### Plan
Signed-off blueprint (grill session, decisions D1-D8): `src/robust_har/{config,data,preprocess,model,train,infer,evaluate}.py`; adaptive-SVM family, MLP/OOB/trigger, fake-phones/attack harness and 12 experiment stages removed (results stay in `docs/ws/report/results/` and this log); report metrics = held-out within-device split + LODO, timing from the shipped model; saved comparisons read from JSON; `models/model.pkl` retrained at the new module path and committed only if all 1,444 holdout predictions are identical; tests 16 → 5 (+ repo-only `test_docs.py`); `tools/tasks.py`; both notebooks rewritten for the lean model.

### Acceptance criteria
- [x] Retrained model: holdout predictions identical to the previous bundle (all 1,444)
- [x] `poe experiments`: validation 99.24 % (10/11 errors Sitting↔Standing), LODO 98.53 / 98.39; nothing at 100 %
- [x] Both notebooks re-executed, 0 errors (owner column removed: the brief asks for a workload section, not module owners)
- [x] `poe check` green (52 passed); unzipped copy (27 files): identical predictions, 43 tests pass (4 dataset skips), notebook code re-runs
- [x] README quick start (where records go, where outputs appear)

### Follow-ups
- Report text rewrite around the shipped model (T-025): workload section as contributions, no module owners; LLD prose still describes removed modules (code maps updated only); Design.pdf not rebuilt.

## T-038: Rewrite the report and the design document

- **Status:** Review
- **Modules:** docs, evaluate
- **Depends on:** T-037
- **Session:** S009
- **Branch / PR:** `docs/T-038-report-design-rewrite`

### Goal
The report text dated from the first model (Nov 4-5) and the design document described the 42-module code. Rewrite both around the shipped model; earlier work is mentioned briefly as history.

### Plan / done
- Report: new abstract and all sections (problem, device shift, single-sample pipeline, protocol with no seen-row scoring, LODO + held-out split + saved comparison, failure modes, limitations). Workload section lists contributions, no module ownership (the brief requires the section, not owners); the team must confirm each line.
- `evaluate.py`: naive cross-device baseline, device-shift macros, macros from the saved comparison and attacks, full-width comparison table; `macros.tex` now holds only current macros; obsolete adaptive-SVM tables and figures removed.
- `poe report` installs the IEEE class and fonts in the slim LaTeX image.
- Design: LLD chapters per new module (data, preprocess, model, inference, evaluate, deploy); HLD modules table without owners; outdated module-layers diagram removed. Report.pdf (4 pages) and Design.pdf (19 pages) rebuilt.

### Acceptance criteria
- [x] Every report number from `generated/` (all macros defined; no hand-typed results)
- [x] `test_docs.py`, links, ghost guard pass; both PDFs build
- [ ] Team confirms the workload lines and adds the Hugging Face link
