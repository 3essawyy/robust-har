# T-023: Train-on-everything variant (Device_B + eval) beside the B-only model

- **Status:** Todo (expected to close as obsolete: the 2026-11-28 TA post retires the old eval set)
- **Phase:** M1
- **Modules:** [models](../../modules/models/README.md)
- **Depends on:** T-022
- **Session:** S004 (created)

Row created in S004; file written in T-026.

## Goal
Build a model trained on Device_B plus the labelled eval set and ship it if staff allowed it (staff answer A1). The new release (Device_A + Device_B, train only) replaces this: the shipped model will train on A+B.
