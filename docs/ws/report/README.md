# Report sources and generated results

Built into [../../Report.pdf](../../Report.pdf) by `uv run poe report`. Everything here except `main.tex`, `sections/` and `refs.bib` is **generated**: never edit numbers by hand.

| Path | What | Written by |
|---|---|---|
| `main.tex`, `sections/*.tex`, `refs.bib` | LaTeX report (course template placeholder) | hand |
| `main.pdf` | Built report (copied to `docs/Report.pdf`) | `uv run poe report`, or Overleaf |
| `generated/*.tex` (+ `macros.tex`) | Every number and table the report shows | `uv run poe experiments` |
| `figures/*.{pdf,png}` | Report figures | `uv run poe experiments` |
| `results/*.json` | Raw experiment outputs, one file per stage | `uv run poe experiments` |

The report never cites internal log IDs and never links into `../log/` or `../sessions/` (enforced by `tests/test_docs.py`).
