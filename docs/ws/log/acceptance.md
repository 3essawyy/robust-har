# Acceptance Test Cases

These prove the system meets the brief. Definitions: [acceptance.md](acceptance.md). Template for long TCs: _TEMPLATE.md. Update **Status** with date + commit whenever a TC is run.

## Traceability matrix

| Requirement | TCs | Tasks |
|---|---|---|
| REQ-S1 report sections | TC-012 | T-012 |
| REQ-S2 code zip, readme, requirements, infer.py | TC-002, TC-009, TC-013 | T-002, T-009, T-013 |
| REQ-S3 model file loaded automatically | TC-009 | T-009 |
| REQ-S4 Dockerfile | TC-010 | T-010 |
| REQ-S5 HF Space (bonus) | TC-011 | T-011 |
| REQ-I1…I4 inference contract | TC-004, TC-009 | T-003, T-009 |
| REQ-M1, M5, M7 preprocessing | TC-005 | T-005 |
| REQ-M2 feature selection | TC-006 | T-006 |
| REQ-M3 model selection / CV | TC-007 | T-007 |
| REQ-M4 error analysis | TC-008 | T-008 |
| REQ-G1 accuracy + runtime | TC-015 | Small test folders: fallback used only when adaptation falls back; full validation unchanged | Automated (`tests/test_pipeline.py::test_fallback_*`) + E7 | Pass (2026-11-05) |
| TC-014 | T-007, T-009 |
| REQ-G2 docs / explainability | TC-001 | T-001, T-020 |
| REQ-I1 small / unknown-size test folders | TC-015 | T-015 |

## Index

| ID | Title | Type | Status |
|---|---|---|---|
| TC-001 | Every brief requirement traced to a task and a design doc | Manual | Pass (2026-11-04) |
| TC-002 | Fresh clone: `uv sync` + `uv run poe check` green | Automated (CI) | Pass (2026-11-04, CI) |
| TC-003 | Import contracts hold; requirements.txt in sync | Automated (`tests/test_infer.py`) | Pass (2026-11-04) |
| TC-004 | Numeric ordering + parser edge cases | Automated (`tests/test_data.py`) | Pass (2026-11-04) |
| TC-005 | Affine calibration cancelled; devices discovered; no false devices | Automated (`tests/test_preprocessing.py`) | Pass (2026-11-04) |
| TC-006 | Noise features removed by train-only selector | Automated (`tests/test_features.py`) | Pass (2026-11-04) |
| TC-007 | Adaptation beats global scaler; batch = single; fast SVM exact; every family trains | Automated (`tests/test_pipeline.py`) | Pass (2026-11-04) |
| TC-008 | Metrics, shifts, score CLI | Automated (`tests/test_evaluate.py`) | Pass (2026-11-04) |
| TC-009 | `infer.py` writes brief-format files in CWD, numeric order, amortized timing, robust to bad files | Automated (`tests/test_infer.py`) | Pass (2026-11-04) |
| TC-010 | Docker image builds and runs offline; outputs correct | Automated (CI docker job) + Manual | Pass (2026-11-04, manual in session; CI on PR). Re-run 2026-12-11 with R7 (T-032): image builds, model loads, holdout folder → 1444 lines, 2.4 ms mean |
| TC-011 | HF Space serves predictions | Manual | Partial: app tested end-to-end locally via `gradio_client` (80 files → 2 devices); public deploy on Railway verified (3 samples, correct labels) |
| TC-012 | Report contains every brief section; numbers generated | Manual | Partial: compiles (6 pages, no undefined refs); team sections + course template TODO |
| TC-013 | Submission zip contents | Manual | Pass (2026-11-04, `HAR_TEAM=TEST`: 179 files, 4.1 MB; unzipped `infer.py` in a plain-pip venv → 97.31 %); re-run with the real team number. Re-run 2026-12-11 with R7 (T-032): `HAR_TEAM=4` → `code_4.zip` 250 files, 8.1 MB; unzipped `infer.py` in a plain-pip venv on the holdout folder → 1444 lines, 1.9 ms mean (contract check) |
| TC-015 | Small test folders: fallback used only when adaptation falls back; full validation unchanged | Automated (`tests/test_pipeline.py::test_fallback_*`) + E7 | Pass (2026-11-05) |
| TC-014 | Shipped model ≥ 95 % on validation through `infer.py` | Automated (`tests/test_evaluate.py`, dataset only) + `poe infer && poe score` | Pass (2026-11-04: 97.31 %) |

## Definitions
Short TCs live here; long ones get their own file from _TEMPLATE.md.

### TC-001 — Traceability
**Steps:** for each row of [REQ-requirements](../../source-of-truth/REQ-requirements.md), find the task(s) in [tasks/README](tasks.md) and the module doc. **Expected:** none missing.

### TC-002 — Fresh clone
**Steps:** `git clone …; cd robust-har; uv sync --extra research; uv run poe check`. **Expected:** lint, mypy, pytest green (dataset tests skipped).

### TC-009 — Inference contract
**Steps:** `uv run poe holdout && uv run poe infer && uv run poe score`. **Expected:** `results.txt`/`time.txt` with one line per holdout file (1444 on dataset v2); only `[0-5]` / `\d+\.\d{3}`; accuracy printed. Automated part: `tests/test_infer.py`.

### TC-010 — Docker
**Steps:** `docker build -t robust-har .`; `docker run --rm --network none -v $PWD/data/holdout/data:/data:ro -v $PWD/out:/out robust-har`; `uv run python -m robust_har.evaluate score out/results.txt data/holdout/ground_truth.txt out/time.txt`. **Expected:** both files, one line per holdout file. (Evidence below is from the first release; re-run in T-022.)
**Evidence (2026-11-04, final model):** 3090 lines each, 97.31 %, 0.49 ms/sample unrounded, `--network none`, image 654 MB.

### TC-011 — HF Space
**Steps:** [SG-004](guides.md#sg-004); upload ≥ 60 validation CSVs. **Expected:** table of predictions, "2 device(s) discovered" when both halves are included.

### TC-012 — Report
**Steps:** build `docs/reports/`; check sections Abstract, Introduction, System Overview, Experimental Setup, Results, Conclusion, Workload Distribution; grep `docs/reports/sections` for hard-coded percentages (should be macros). **Expected:** all present; no `TODO(team)` left at submission.

### TC-013 — Submission zip
**Steps:** `HAR_TEAM=<n> uv run poe package`; unzip in an empty folder; `pip install -r requirements.txt`; `python infer.py <data>`. **Expected:** `readme.md`, `requirements.txt`, `infer.py`, `models/model.pkl`, `Dockerfile` at the zip root; inference works without uv.

### TC-014 — Score
**Steps:** `uv run pytest -m dataset` (with data). **Expected:** ≥ 95 % validation accuracy, two discovered devices.
