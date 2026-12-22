# Document sources

| Folder | Holds |
|---|---|
| [design/](design/) | LaTeX sources of `docs/Design.pdf`: `hld/` chapters, `lld/` chapters (one per module with a code map), `diagrams/` (`.drawio` + PNG exports) |
| [report/](report/README.md) | LaTeX sources of `docs/Report.pdf` and everything `uv run poe experiments` writes (`generated/`, `figures/`, `results/`) |

Build with `uv run poe report` and `uv run poe design` (both need Docker). Numbers in the report come from `report/generated/*.tex` and are never typed by hand.
