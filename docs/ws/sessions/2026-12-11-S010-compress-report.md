# Session S010 — 2026-12-11 — Compress the code, held-out metrics, report + design rewrite

- **Tasks touched:** T-036, T-037, T-038
- **Branches / PRs:** #19 (T-036, merged), #20 (T-037, merged `683e381`), #21 (closed, superseded), #22 (T-038, merged `a76516e`)

## Done
- **T-036 / EXP-012:** Mohamed's block-masked OOB trigger tested on our harness: LODO 98.49, fake-phones mean 96.28 < 96.99 required → not adopted, R7 stays. Its one real gain: noise on block 15-64 (95.0 vs 71.7 % for R7).
- **T-037 (grill session, signed-off blueprint):** 42 source files → 8 flat modules (`config, data, preprocess, model, train, infer, evaluate`); tests 16 → 6 files; four tools scripts → `tools/tasks.py`; MLP/OOB/trigger, adaptive-SVM family and fake-phones harness removed (saved results stay in `docs/ws/report/results/`). `models/model.pkl` retrained at the new module paths: all 1,444 holdout predictions identical. Zip 69 → 27 files; passes in a clean pip venv.
- **Ahmed's issue (verified):** the report scored the shipped model on rows it trained on (100 %). Now: held-out split 99.24 % (10/11 errors Sitting↔Standing) and LODO 98.53 / 98.39 (mean 98.46), with a regression test that no reported accuracy scores a fitted row.
- **T-038:** report rewritten around the shipped model (4 pages, every number from `generated/`; naive cross-device baseline is now 18.1 / 19.5 %); workload section = contributions, no owners. Design doc: LLD chapter per new module, owners removed (19 pages). `poe report` installs IEEEtran + fonts in the slim image. README quick start (inputs / outputs).
- Post-merge: read Mohamed's `feat/blk-adaptive` (1e36be6): it is the EXP-012 trigger (`blk_mask_min=50` = block fully masked). His table compares only his own branches, none with our offset corrector, and has no LODO or fake phones. Verdict: strict improvement over his `oob-adaptive`, not over R7; parked ("check later", user).

## Decisions (with ADR links)
- Compress to the submitted pipeline only (user decisions D1-D8 in the T-037 grill; no ADR, the blueprint is in the T-037 PR body).
- No module ownership in deliverables; the brief requires only a Workload Distribution section (REQ-S1); every member understands every phase (REQ-G2). Recorded in CLAUDE.md.

## Open items / blockers
- Team must confirm the workload lines in `docs/ws/report/sections/workload.tex` (drafted from old roles; Ahmed's line partly inferred).
- Hugging Face Space link: TODO in README and report.
- PR #19 was merged before CI confirmed (TLS timeout read as pass); CI later passed; the wait loop now treats errors as unknown.
- `feat/blk-adaptive`: parked; revisit only if the hidden phones may carry heavy noise on block 15-64.

## Next steps (in order)
1. Team confirms workload lines; add HF link (deploy with `uv run poe space` if wanted).
2. `HAR_TEAM=4 uv run poe package`, unzip-and-run check, upload, tag `submission`.
3. Oral prep from `docs/Design.pdf` and the detailed notebook.

## Notes for next session
- Code map: `src/robust_har/<module>.py`; `poe experiments` = `robust_har.evaluate` (writes results/final.json, generated/*.tex, figures); `poe report` / `poe design` build the PDFs via Docker.
- Report numbers: validation 99.24, LODO 98.53 / 98.39, naive 18.1 / 19.5, timing ≈1.85 ms/record.
