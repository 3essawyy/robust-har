# T-022: Re-tune under leave-one-device-out; recover the speed loss

- **Status:** Todo
- **Phase:** M1
- **Modules:** [models](../../modules/models/README.md), [experiments](../../modules/experiments/README.md)
- **Depends on:** T-021
- **Session:** S004 (created)

Row created in S004; file written in T-026. **Scope changes with dataset v2** (TA re-release, 2026-11-28): see the dataset-switch task once it exists.

## Goal
Re-tune C, the F threshold, clipping, the gate and the offset settings with leave-one-device-out instead of the old validation set, and recover the 0.13 ms per-sample speed loss from v2.
