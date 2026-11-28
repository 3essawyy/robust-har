# T-023: Train-on-everything variant (Device_B + eval) beside the B-only model

- **Status:** Done (closed as obsolete in S005: the 2026-11-28 TA post retired the old eval set)
- **Phase:** M1
- **Modules:** [models](../../modules/models/README.md)
- **Depends on:** T-022
- **ADRs:** [ADR-015](../../decisions/ADR-015-dataset-v2-and-validation.md)
- **Session:** S004 (created), S005 (closed)

Row created in S004; file written in T-026.

## Goal
Build a model trained on Device_B plus the labelled eval set and ship it if staff allowed it (staff answer A1). The new release (Device_A + Device_B, train only) replaces this: the shipped model will train on A+B.

## Outcome
No code. [T-027](T-027-dataset-v2-switch.md) already ships a model trained on every labelled row the TA allows (Device_A + Device_B of `Student_Release_v2`), which is what this task was for. The old eval set no longer exists ([ADR-015](../../decisions/ADR-015-dataset-v2-and-validation.md)).
