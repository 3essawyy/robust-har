# T-034: Centralize the docs; HLD + LLD as one LaTeX report

- **Status:** In review (PR #17)
- **Phase:** P2
- **Modules:** docs, tools
- **Requirements:** REQ-G2
- **Depends on:** T-032
- **ADRs:** [ADR-021](../../decisions/ADR-021-centralized-docs.md)
- **Session:** S008
- **Branch / PR:** `feat/oob-assessment` / PR #17

## Goal
Teammates were "drowning" in 117 Markdown files. Give the docs one entry point, one HLD, one LLD file per module, a source-of-truth folder and an archive (layout inspired by Conc-ML-App), and compile the HLD + LLD into one LaTeX/PDF report.

## Plan
1. `git mv` per a fixed mapping; rewrite every relative link in the same pass (scripted).
2. Write `START-HERE.md` and a fresh `hld.md` for R7; rewrite each `lld/<module>.md` from the code.
3. Valid-for-R7 column in the ADR index; ADR-021; `CLAUDE.md` rules and the task template (Plan section) to the new layout.
4. `tools/check_doc_links.py` + `tests/test_docs.py`; `tools/build_design_report.py` + `poe design` (pandoc/XeLaTeX and mermaid-cli in Docker).

## Acceptance criteria
- [x] No broken relative link outside `docs/archive/` (`poe links`, `tests/test_docs.py`)
- [x] Nothing deleted: closed tasks, plans, v1 HLD and diagrams in `docs/archive/`
- [x] `docs/reports/design/design.pdf` (31 pages: Part I HLD, Part II LLD) and `design.tex` built from the Markdown
- [x] `CLAUDE.md`, root README, docstrings and comments point at the new paths

## Explain it (code-defense prep)
- **What changed:** where the docs live, not what they say about earlier releases; the HLD and LLD were rewritten for R7.
- **Why this design:** one entry point and one file per concern; history kept but out of the way; a link test so the structure cannot silently rot.
- **How it works:** `build_design_report.py` concatenates `hld.md` and `lld/*.md`, renders Mermaid blocks to PDF with mermaid-cli, turns relative links into GitHub links and unsupported glyphs into LaTeX math, then runs pandoc with XeLaTeX.
- **Likely examiner question:** *Is the PDF a second source that can drift?* No: it is generated; the Markdown is the only source (ADR-021).
