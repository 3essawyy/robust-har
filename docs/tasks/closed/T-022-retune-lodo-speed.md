# T-022: Re-tune under leave-one-device-out; recover the speed loss

- **Status:** Done
- **Phase:** M1
- **Modules:** [models](../../modules/models/README.md), [experiments](../../modules/experiments/README.md)
- **Depends on:** T-021
- **ADRs:** [ADR-017](../../decisions/ADR-017-offset-reference-and-fakephones.md) (resolves ADR-015 §5)
- **Experiments:** [EXP-009](../../experiments/EXP-009-v2-baseline-fakephones.md)
- **Session:** S004 (created), [S006](../../sessions/2026-12-08-S006-v2-baseline-fakephones.md) (done)
- **Branch / PR:** `feat/T-022-v2-baseline`

## Goal
Re-tune C, the F threshold, clipping, the gate and the offset settings with leave-one-device-out instead of the old validation set, and recover the 0.13 ms per-sample speed loss from v2.

## Outcome
- LODO alone could not decide: it has two folds, both at 97.7 %, and it cannot see the reference choice. The selection criterion became **LODO + fake phones** (`uv run poe fakephones`, ADR-017).
- **Pool vs align:** align to the clean device. The new `PipelineConfig.offset_reference` is set to `"Device_B"`. The old default (alphabetical, Device_A) was worse on every folder shape. Raw pooling fails on skewed folders.
- **Gate:** kept at 0.1 after a sweep over 0.02-0.4. C, F threshold and clip were kept: they sat on EXP-004's broad plateau and the user chose not to re-sweep them.
- **Speed:** no regression on the same machine (0.911 → 0.889 ms/sample). The 0.63 ms in EXP-008 came from different hardware; slow-machine timing stays with T-019.
- Model retrained, all experiments re-run on dataset v2.

## Acceptance criteria
- [x] Pool-vs-align decided with evidence (EXP-009 §1)
- [x] Gate re-checked (EXP-009 §2)
- [x] `poe check` green; LODO ≥ floor 0.965 (97.67 / 97.70)
- [x] `models/model.pkl` retrained; `poe holdout && poe infer && poe score` run (contract check)
- [x] `poe experiments` re-run on dataset v2

## Explain it
- **What:** pick the final settings on a measure that reflects unseen phones.
- **Why fake phones:** two real devices give only two test scores. Fake phones copy the real shift pattern (one constant on one feature block) at random positions and sizes, so a setting has to win on dozens of unseen devices.
- **Why reference = Device_B:** the corrector subtracts what looks like a shared offset relative to the reference. If the reference is itself shifted (A), a clean record looks shifted. A new device then shows two offset levels, and the corrector gives up.
- **Likely examiner questions:**
  - Why not a random split? Validation would share devices with training and hide the shift.
  - Why not z-score every test device? It breaks on folders dominated by one activity (31 % walking-only).
  - What is still weak? Sit↔Stand, small offsets, and walking-only folders.
