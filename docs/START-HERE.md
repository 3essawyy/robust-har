# Start here

New to Robust HAR, or lost in the docs? Read these five things, in this order. Everything else is detail, evidence or history.

| # | Read | Why |
|---|---|---|
| 1 | [hld.md](hld.md) | **The design (HLD):** problem, the shipped R7 pipeline, flows, modules, validation, releases, risks. One file |
| 2 | [lld/](lld/README.md) | **How each module works (LLD):** interfaces, algorithms, parameters, failure modes. One file per module |
| 3 | [source-of-truth/](source-of-truth/README.md) | **What we must deliver and what is shipped:** the brief, `REQ-*` requirements, acceptance tests, staff answers, releases |
| 4 | [tasks/README.md](tasks/README.md) | What is open now and who owns it (source of truth for status) |
| 5 | [sessions/](sessions/README.md) (newest file) | What happened last and what comes next |

HLD + LLD as one PDF: [reports/design/design.pdf](reports/design/design.pdf) (`uv run poe design` rebuilds it from the Markdown).

## The project in three lines
- **Problem:** classify one smartphone record (561 features) into 6 activities, on phones the model has never seen.
- **Our answer (R7):** remove each record's calibration offset, keep only offset-insensitive features with an out-of-range guard, and classify with a LightGBM + SVM soft vote. No statistics of the test folder are needed.
- **Evidence:** 98.5 % on a whole unseen device (leave-one-device-out) and 96.5 % on simulated phones ([EXP-011](experiments/EXP-011-lean-head-to-head-r7.md)).

## When you need more
| Question | Go to |
|---|---|
| Why did we decide X? Is it still valid? | [decisions/](decisions/README.md) (Valid column) |
| What does the experiment behind a number say? | [experiments/](experiments/README.md) |
| How do I set up, run, reproduce, submit, study for the oral? | [guides/](guides/README.md) |
| Where do the report and its numbers live? | [reports/](reports/README.md) |
| Notebook walkthrough (owner per section) | [../notebooks/robust_har_walkthrough_detailed.ipynb](../notebooks/robust_har_walkthrough_detailed.ipynb) |

## Do not read for the current design
[archive/](archive/README.md): closed tasks, old implementation plans, the v1 HLD and its diagrams. Kept for traceability; they describe earlier releases.

Rules for the docs: [../CLAUDE.md](../CLAUDE.md).
