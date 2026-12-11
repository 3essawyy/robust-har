# Architecture

| Doc | What |
|---|---|
| [HLD.md](HLD-v1.md) | High-level design: pipeline (train vs inference), module map, why this shape, artefacts, dependency direction, resources, limitations |
| [system-architecture.drawio](system-architecture.drawio) | draw.io diagram: data, package modules, entry points and artefacts, CI/report/docs (v2, ADR-014). Open at app.diagrams.net or with the VS Code draw.io extension |
| [HLD.drawio](HLD.drawio) | draw.io diagram, two pages: inference flow (per-sample offset correction, gate, two routes) and training flow |
| [learning-map.drawio](learning-map.drawio) | draw.io, four pages written for a newcomer: the problem, train/infer pipeline, directory map, commands and artefacts. Each page lists the course concepts it needs |

Low-level design per module lives in [../modules/](../../lld/README.md).
