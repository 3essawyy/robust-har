# Workspace

Internal working files. Read in this order when you start:
1. The newest file in [sessions/](sessions/README.md) (handoff and next steps).
2. [log/tasks.md](log/tasks.md) (status is the source of truth).
3. The design sources you will touch: [design/](design/) (chapter per module in `design/lld/`).

| Folder | Holds |
|---|---|
| [sessions/](sessions/README.md) | One dated log per working session, plus the template |
| [log/](log/) | Internal logs, one file per kind: [decisions](log/decisions.md) (ADRs, with a Valid column), [experiments](log/experiments.md), [tasks](log/tasks.md), [guides](log/guides.md) (setup, workflow, reproduce, submit, oral study), [releases](log/releases.md), [acceptance](log/acceptance.md) (TCs), [literature](log/literature.md) |
| [design/](design/) | LaTeX sources of `docs/Design.pdf`: `hld/` chapters, `lld/` chapters (one per module with a code map), `diagrams/` (`.drawio` + PNG exports) |
| [report/](report/README.md) | LaTeX sources of `docs/Report.pdf` and everything `uv run poe experiments` writes (`generated/`, `figures/`, `results/`) |

## Rules
- **Internal vs deliverable.** `log/` and `sessions/` may cite IDs (`ADR-NNN`, `EXP-NNN`, `T-NNN`, `TC-NNN`, `SNNN`). `design/` and `report/` never do and never link into `log/` or `sessions/`: they state their reasoning in full. `tests/test_docs.py` enforces it.
- Do not add top-level folders to `docs/` or `docs/ws/`. A new decision, experiment, task or guide is a new section in the matching `log/` file (headings carry the ID; keep the table at the top in sync).
- Numbers in the report come from `report/generated/*.tex`, never typed by hand.
- Diagrams: edit the `.drawio`, re-export the PNG, rebuild with `uv run poe design`.
