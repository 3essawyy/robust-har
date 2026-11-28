# Reports (submission report + generated results)

Same place as ARCHP's `docs/reports/`. Everything here except `main.tex`, `sections/` and `refs.bib` is **generated**: never edit numbers by hand (CLAUDE.md conventions, ADR-012).

| Path | What | Written by | Task |
|---|---|---|---|
| `main.tex`, `sections/*.tex`, `refs.bib` | LaTeX report (course template placeholder) | hand | T-012, T-014, T-025 |
| `main.pdf` | Built report | `latexmk -pdf main.tex` (or Overleaf) | T-012 |
| `generated/*.tex` (+ `macros.tex`) | Every number and table the report shows | `uv run poe experiments` | T-008 |
| `figures/*.{pdf,png}` | Report figures | `uv run poe experiments` | T-008 |
| `results/*.json` | Raw experiment outputs (one file per stage) | `uv run poe experiments` | T-008, T-022 |

Results are from the first data release until T-022 re-runs them on dataset v2 ([ADR-015](../decisions/ADR-015-dataset-v2-and-validation.md)).
