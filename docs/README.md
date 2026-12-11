# Robust HAR documentation

Lost? Read [START-HERE.md](START-HERE.md) first.

## Map
| Path | Holds | Index |
|---|---|---|
| `START-HERE.md` | The five things to read, in order | [START-HERE.md](START-HERE.md) |
| `hld.md` | **High-level design** (one file): problem, R7 pipeline, flows, modules, validation, releases, risks | [hld.md](hld.md) |
| `lld/` | **Low-level design**, one file per module | [lld/README.md](lld/README.md) |
| `source-of-truth/` | The brief, `REQ-*` requirements, acceptance tests (`TC-NNN`), staff answers, literature, **releases** (what is shipped) | [source-of-truth/README.md](source-of-truth/README.md) |
| `decisions/` | Architecture Decision Records (`ADR-NNN`), with a Valid column | [decisions/README.md](decisions/README.md) |
| `experiments/` | Experiment records (`EXP-NNN`): question → setup → result → decision | [experiments/README.md](experiments/README.md) |
| `tasks/` | Status table (source of truth for status) and open task files (`T-NNN`) | [tasks/README.md](tasks/README.md) |
| `sessions/` | Session logs and handoffs (`YYYY-MM-DD-SNNN-slug.md`) | [sessions/README.md](sessions/README.md) |
| `guides/` | How-to guides (`SG-NNN`): setup, workflow, reproduce, HF deploy, submission, oral exam | [guides/README.md](guides/README.md) |
| `reports/` | LaTeX report, generated results, figures and tables; the design PDF in `reports/design/` | [reports/README.md](reports/README.md) |
| `archive/` | History: closed tasks, implementation plans, v1 HLD and diagrams. Not current | [archive/README.md](archive/README.md) |

## How the pieces connect
```mermaid
flowchart LR
  REQ["REQ-* requirements"] --> T["T-NNN task"]
  T --> LLD["lld/ module file"]
  T --> TC["TC-NNN acceptance test"]
  EXP["EXP-NNN experiment"] -. evidence .-> ADR["ADR-NNN decision"]
  ADR -. constrains .-> HLD["hld.md"]
  T --> S["session log"]
  EXP --> R["reports/generated"]
  TC -. traces back .-> REQ
```

## Conventions
See [../CLAUDE.md](../CLAUDE.md).
