# Tasks — source of truth for status

Update this table in the same PR that changes a task's status. Task files live in [open/](open/) (any status other than Done) or [archive/tasks-closed/](../archive/tasks-closed) (Done); move the file, and fix its links, in the PR that changes which side it is on. New task files start in `open/`. Template: [_TEMPLATE.md](_TEMPLATE.md). Weeks are relative (W+0 = week of 2026-11-04); the submission deadline is **TODO(team)**.

Milestone: **M1 = submission** (report PDF, `code_<team>.zip`, model, Dockerfile, optional HF link) · **M2 = oral discussion**

| ID | Title | Modules | Depends on | Target | Status |
|---|---|---|---|---|---|
| [T-036](open/T-036-audit-corrections.md) | Correct evaluation provenance, fallback routing, timing and packaging | experiments, inference, tools | T-032 | submission | In progress; regression checks added, real-data runs pending |
| [T-001](../archive/tasks-closed/T-001-docs-scaffold.md) | Docs scaffold, REQs, HLD, ADRs, task breakdown | docs | — | W+0 | Done |
| [T-002](../archive/tasks-closed/T-002-repo-skeleton-ci.md) | Repo skeleton, tooling, CI | all | T-001 | W+0 | Done |
| [T-003](../archive/tasks-closed/T-003-data-module.md) | Data module: loaders, numeric ordering, download | data | T-002 | W+0 | Done |
| [T-004](../archive/tasks-closed/T-004-eda-shift-diagnosis.md) | EDA + shift diagnosis (E1) | experiments | T-003 | W+0 | Done |
| [T-005](../archive/tasks-closed/T-005-preprocessing-adaptation.md) | Per-device standardization, clipping, device discovery | preprocessing | T-004 | W+0 | Done |
| [T-006](../archive/tasks-closed/T-006-feature-selection.md) | Feature selection / reduction | features | T-004 | W+0 | Done |
| [T-007](../archive/tasks-closed/T-007-models-cv-tuning.md) | Model zoo, pipeline, CV protocols, comparison + tuning (E2–E4) | models, experiments | T-005, T-006 | W+0 | Done |
| [T-008](../archive/tasks-closed/T-008-evaluation-error-analysis.md) | Metrics, error analysis, robustness curves (E5–E6) | evaluation, experiments | T-007 | W+0 | Done |
| [T-009](../archive/tasks-closed/T-009-inference.md) | `infer.py`: ordering, formats, amortized timing, fast SVM path | inference, models | T-007 | W+0 | Done |
| [T-010](../archive/tasks-closed/T-010-docker.md) | Dockerfile + CI build-and-run | deploy | T-009 | W+0 | Done |
| [T-011](open/T-011-hf-space.md) | Bonus: Gradio app + HF Space bundle | deploy | T-009 | W+0 | Done (deploy by team: Todo) |
| [T-012](open/T-012-report.md) | LaTeX report wired to generated results | report | T-008 | W+0 | Draft compiled; team block filled (S007); workload table, course template and T-025 text pending |
| [T-013](open/T-013-submission-pack.md) | Submission zip, README, final checks, tag | deploy, docs | T-010, T-012 | before deadline | Todo (script + TC-013 verified; team 4: `HAR_TEAM=4`; notebook in the zip) |
| [T-014](open/T-014-literature-verification.md) | Literature survey: verify every citation, extend related work | report | T-012 | before deadline | Todo (team) |
| [T-015](../archive/tasks-closed/T-015-small-test-fallback.md) | Small test sets: LR fallback + lower split/stats minimums (E7) | models, preprocessing, experiments | T-009 | W+0 | Done |
| [T-016](open/T-016-python-compatibility.md) | Python-version compatibility of the non-Docker path | deploy, inference | T-013 | next session | Todo |
| [T-017](../archive/tasks-closed/T-017-outlier-robust-device-stats.md) | Outlier-robust (trimmed) per-device statistics | preprocessing | T-005 | next session | Done (absorbed by T-021) |
| [T-018](open/T-018-sit-stand-second-stage.md) | Sitting/Standing second stage (optional) | models | T-016, T-017 | optional | Todo |
| [T-019](open/T-019-timing-on-slow-machine.md) | Timing check on the slowest team machine | inference | — | before submission | Todo (team) |
| [T-020](open/T-020-oral-exam-prep.md) | Oral discussion preparation (SG-006) | docs | — | before discussion | Todo (team) |
| [T-021](../archive/tasks-closed/T-021-audit-stress-offset-correction.md) | Audit + stress suite + per-sample offset correction (EXP-008, ADR-014) | preprocessing, models, experiments | T-015 | S004 | Done (absorbs T-017: 20 % outliers 86 → 97 %) |
| [T-022](../archive/tasks-closed/T-022-retune-lodo-speed.md) | Re-tune with leave-one-device-out + fake phones; pool vs align (EXP-009, ADR-017) | models, experiments | T-021 | S006 | Done (reference = Device_B, gate 0.1; no speed regression) |
| [T-023](../archive/tasks-closed/T-023-train-on-everything.md) | Train-on-everything variant (Device_B + eval) beside the B-only model; ship per staff answer A1 | models | T-022 | S005 | Done (obsolete: superseded by T-027, ADR-015) |
| [T-024](../archive/tasks-closed/T-024-drawio-diagrams.md) | draw.io diagrams: system architecture + HLD (`docs/architecture/`) | docs | T-021 | S004 | Done (layout not yet reviewed visually; `HLD.md` text still describes v1, see T-025) |
| [T-025](open/T-025-v2-docs-rewrite.md) | Rewrite report, module docs and Explain-it sections for v2 (they still describe v1) | report, docs | T-022 | before submission | In progress (HLD + LLD rewritten for R7 in T-034; report text, Explain-it left) |
| [T-026](../archive/tasks-closed/T-026-task-format-open-closed.md) | Task docs in open/ and closed/ (ARCHP format) | docs | — | S005 | Done |
| [T-027](../archive/tasks-closed/T-027-dataset-v2-switch.md) | Switch to dataset v2 (TA re-release); retire eval_data | data, experiments, models | T-026 | S005 | Done |
| [T-028](../archive/tasks-closed/T-028-archp-layout.md) | Align repository layout with ARCHP (report → docs/reports, results, scripts → tools) | docs, deploy | T-027 | S005 | Done |
| [T-029](../archive/tasks-closed/T-029-rename-robust-har.md) | Rename NNP → Robust HAR (package `robust_har`, CLI `har-*`) | all | T-022 | S007 | Done (R5 retrained, numbers identical) |
| [T-030](../archive/tasks-closed/T-030-block-fill.md) | Contiguous block fill in the offset corrector (levers 2 + 4), named release configs | preprocessing, experiments | T-029 | S007 | Done (fill + gate 0.15 = R6 candidate) |
| [T-031](../archive/tasks-closed/T-031-release-r6.md) | Release R6: ship fill + gate 0.15, retrain, full experiments, tags r5/r6 | models, experiments, docs | T-030 | S007 | Done |
| [T-032](open/T-032-lean-assessment-r7.md) | Assess the lean pipeline (feat/oob-adaptive) vs R6 on one harness; release R7 (lean LGB+SVM + R6 corrector) | models, experiments, inference, deploy | T-031 | S008 | In review (PR open) |
| [T-033](open/T-033-notebooks-r7.md) | Update both notebooks for R7 | notebooks, docs | T-032 | S008 | In review (PR #17) |
| [T-034](open/T-034-centralized-docs.md) | Centralize the docs (ADR-021): START-HERE, one HLD, LLD per module, source-of-truth, archive; HLD + LLD as one LaTeX/PDF | docs, tools | T-032 | S008 | In review (PR #17) |
