# ADR-016: Repository layout follows ARCHP

- **Status:** Accepted (user, S005: "don't deviate from the ARCHP directory structure, maybe small differences if you need to")
- **Date:** 2026-11-28
- **Session:** [S005](../sessions/2026-11-28-S005-dataset-v2-and-task-format.md)
- **Related:** T-028, T-026, ADR-001, ADR-012

## Context
Three different things were called "experiments" (`src/robust_har/experiments/` code, `experiments/results/` JSON, `docs/experiments/` records), generated output was split between `experiments/results/` and `report/`, and helper scripts sat in `scripts/` while ARCHP (the sister project with the same docs system) uses `tools/` and keeps reports in `docs/reports/`.

## Decision
| Before | After | ARCHP equivalent |
|---|---|---|
| `report/` (LaTeX, `figures/`, `generated/`) | `docs/reports/` | `docs/reports/` |
| `experiments/results/*.json` | `docs/reports/results/` | `docs/reports/quartus/` (tool outputs next to the report) |
| `scripts/` | `tools/` | `tools/` |
| `docs/*` folder names | unchanged (incl. `RefrenceDocs`) | identical |

Deliberate differences from ARCHP: `docs/experiments/` (EXP records, ML-specific), `app/` (HF Space bonus), and `infer.py`, `Dockerfile`, `requirements.txt`, `models/` at the root (the brief §5 expects them there).

## Alternatives considered
| Option | Why not |
|---|---|
| Regroup `docs/` into reference/design/work/evidence | Breaks the ARCHP mirroring the user asked for |
| Fix the `RefrenceDocs` typo | ARCHP has the same name; rename both repos together or neither |

## Consequences
- `robust_har.config.REPORTS_DIR` is the one root for every generated file; `poe experiments` writes only under `docs/reports/`.
- The submission zip includes the report and results through `docs/`.
