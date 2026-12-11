# Session S009 — 2026-12-11 — Docs restructure (ADR-022)

- **Tasks touched:** T-034 follow-up (supersedes its layout)
- **Branches / PRs:** local on `feat/oob-assessment`, nothing committed yet (staged moves + working-tree edits)

## Done
- `docs/` is now `Report.pdf`, `Design.pdf`, `README.md`, `source-of-truth/` (given material only) and `ws/` (`sessions/`, `log/`, `design/`, `report/`). 118 md files became 23.
- Logs merged one file per kind in `ws/log/`: decisions, experiments, tasks, guides (full text kept, IDs are anchors), plus releases, acceptance (TCs + definitions merged), literature. Links re-pointed by script; link check at 0 broken.
- HLD + LLD rewritten as LaTeX chapters in `ws/design/` (`hld/`, `lld/` one chapter per module with a code map: symbol, file, test). Self-contained: no internal IDs, reasoning written out. Five new draw.io diagrams (doc-arch-drawio-v2), vision-audited; PNG exports included. `docs/Design.pdf` builds (40 pages) via Docker pdflatex.
- Code/config: `REPORTS_DIR` -> `docs/ws/report` (config, experiments), `pyproject.toml` (paths, ruff exclude, new `poe report`), `tools/build_design_report.py` (LaTeX build, `--report`), `tools/check_doc_links.py` (no archive special case), `tests/test_docs.py` (links, fixed docs top level, **no internal IDs in design/report**). `CLAUDE.md` rewritten for the new layout.
- `docs/archive/` deleted with the user's approval (36 files; history in git).
- Full suite: 94 passed.

## Decisions (with ADR links)
- ADR-022 (in `ws/log/decisions.md`) supersedes ADR-021.

## Open items / blockers
- `docs/Report.pdf` is a copy of the old `main.pdf`; `poe report` (IEEEtran in the pandoc/latex image, bibtex) is untested.
- Some LLD prose was paraphrased from the old docs, not re-verified against code (models "why a soft vote", preprocessing "why the agreement test").
- Docker Desktop was started for the build and left running. Untracked `data.zip` is the user's, not touched.
- Report title, workload table, T-025 text rewrite still pending (unchanged from S008).

## Next steps (in order)
1. User skims `Design.pdf`; fix wording; check the two paraphrased paragraphs.
2. Try `uv run poe report`; if IEEEtran is missing use `--image` with a fuller texlive image.
3. Commit (ask first; stage paths explicitly, not `data.zip`), PR, squash-merge.
4. Resume submission work: report text, `HAR_TEAM=4 uv run poe package`, upload, tag `submission`.

## Notes for next session
- New records are sections in `ws/log/*.md`, never new files; design/report never cite IDs.
