# ADR-021: Centralized docs (START-HERE, one HLD, LLD per module, source-of-truth, archive)

- **Status:** Accepted (user, S008)
- **Date:** 2026-12-11
- **Session:** S008
- **Related:** [ADR-001](ADR-001-team-workflow-and-docs.md), [ADR-016](ADR-016-archp-repository-layout.md), T-025, T-033

## Context
`docs/` had grown to 117 Markdown files in 12 folders. Status, design and history were mixed: 24 closed tasks and 7 implementation plans sat beside the current design, the design was split between `architecture/` (a v1 HLD describing the retired first dataset) and `modules/`, and the requirements, acceptance tests and releases lived in three different places. Teammates reported "drowning" in the docs.

## Decision
Layout inspired by the team's GP-1 repository (Conc-ML-App), with the user's choices in S008:
1. `docs/START-HERE.md`: the five things to read, in order, and a "do not read" list.
2. `docs/hld.md`: **one** high-level design, written fresh for R7 (replaces `architecture/`).
3. `docs/lld/<module>.md`: one low-level design file per module (replaces `modules/<module>/README.md`).
4. `docs/source-of-truth/`: brief, `REQ-*`, acceptance tests (was `TCs/`), staff answers, literature, releases.
5. `docs/guides/` (was `SystemGuides/`); `decisions/`, `experiments/`, `sessions/`, `reports/` unchanged; the decisions index gains a **Valid for R7?** column.
6. `docs/archive/`: closed tasks, implementation plans, the v1 HLD and its diagrams. Nothing is deleted (all moves are `git mv`); Done tasks move to `archive/tasks-closed/`.
7. Plans go into a **Plan** section of the task file instead of a separate `PLAN-NNN` file.
8. HLD + LLD compile into one LaTeX/PDF document (`uv run poe design` → `docs/reports/design/`); the Markdown is the only source.
9. `tools/check_doc_links.py` (run by `tests/test_docs.py`) fails on any broken relative link outside `archive/`.

## Alternatives rejected
- Also archiving the experiment records: fewer visible files, but the evidence behind every number would sit one level deeper.
- Deleting closed tasks and plans: smallest tree, but breaks the trail from sessions and ADRs.

## Consequences
- The visible design surface is 1 HLD + 9 LLD files; status stays in `tasks/README.md`.
- `CLAUDE.md` (session protocol, Definition of Done) and the docstrings that pointed at `docs/modules/` were updated in the same change.
