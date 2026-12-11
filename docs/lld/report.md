# Module: report

- **Owner:** all three
- **Status:** Draft (text update for R7: T-025)
- **Code:** `docs/reports/main.tex`, `sections/*.tex`, `refs.bib`; generated: `generated/*`, `figures/*`, `results/*`; design PDF: `docs/reports/design/`
- **ADRs:** [ADR-012](../decisions/ADR-012-report-in-latex.md)

## Responsibility
1. The formal PDF report ([REQ-S1](../source-of-truth/REQ-requirements.md)) with every section the brief asks for, wired to generated numbers.
2. The design PDF: the [HLD](../hld.md) and this LLD folder compiled into one LaTeX document.

## Report structure
| Brief section | File |
|---|---|
| Abstract | `main.tex` |
| Introduction | `sections/introduction.tex` |
| System Overview | `sections/system.tex` |
| Experimental Setup | `sections/setup.tex` |
| Results (comparison, ablation, robustness, error analysis) | `sections/results.tex` |
| Conclusion | `sections/conclusion.tex` |
| Workload Distribution | `sections/workload.tex` |

Numbers come from `generated/macros.tex` and `generated/*.tex`, written by `uv run poe experiments`; never typed by hand.

## Builds
| PDF | Command | Needs |
|---|---|---|
| Report `main.pdf` | `cd docs/reports && latexmk -pdf main.tex`, or upload `docs/reports/` to Overleaf | a LaTeX install |
| Design `design/design.pdf` | `uv run poe design` | Docker (pandoc/latex and mermaid-cli images); writes `design.tex` and `design.pdf` |

The design PDF is generated from the Markdown: edit `docs/hld.md` and `docs/lld/*.md`, never `design.tex`.
