# Architecture

| Doc | What |
|---|---|
| [HLD.md](HLD.md) | High-level design: pipeline (train vs inference), module map, why this shape, artefacts, dependency direction, resources, limitations |
| [system-architecture.drawio](system-architecture.drawio) | draw.io diagram: data, package modules, entry points and artefacts, CI/report/docs (v2, ADR-014). Open at app.diagrams.net or with the VS Code draw.io extension |
| [HLD.drawio](HLD.drawio) | draw.io diagram, two pages: inference flow (per-sample offset correction, gate, two routes) and training flow |

Low-level design per module lives in [../modules/](../modules/README.md).
