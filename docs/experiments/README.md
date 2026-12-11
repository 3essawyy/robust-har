# Experiment records

One record per question that changed (or confirmed) a design decision. Raw outputs: `docs/reports/results/*.json` (written by `uv run poe experiments`); figures/tables: `docs/reports/`.

| ID | Question | Stage | Outcome | Decision |
|---|---|---|---|---|
| [EXP-001](EXP-001-shift-diagnosis.md) | What is the shift between Device_B and the validation devices? | E1 + S001/S002 exploration | per-feature affine offsets; 2 devices; noise block 40–239 | ADR-004, ADR-006 |
| [EXP-002](EXP-002-model-comparison.md) | Which model family transfers best? | E2 | see record | ADR-007 |
| [EXP-003](EXP-003-ablation.md) | What does each preprocessing step buy? | E3 | see record | ADR-004, ADR-006 |
| [EXP-004](EXP-004-tuning.md) | Best C / F-threshold / γ? | E4 | see record | ADR-007 |
| [EXP-005](EXP-005-robustness.md) | How does accuracy degrade under controlled shifts? | E5 | see record | limitations |
| [EXP-006](EXP-006-final.md) | Shipped model through infer.py: accuracy, errors, timing | E6 | 97.31 %; 72/83 errors Sit↔Stand | — |
| [EXP-007](EXP-007-small-test-sets.md) | How accurate are small test folders, and how do we fix them? | E7 | 74–84 % → 85–95 % for N < 100; full set unchanged | ADR-013 |
| [EXP-008](EXP-008-audit-and-stress.md) | What is the real device shift, what breaks the model, and what is the honest unseen-device accuracy? | E8 | shift = one block offset; v1 12–65 % under skewed mix, v2 93–100 %; leave-one-device-out 96.4–98.1 % | ADR-014 |
| [EXP-009](EXP-009-v2-baseline-fakephones.md) | Dataset v2: pool vs align, offset reference, gate; how does the shipped model do on fake phones? | E9 | ref B > ref A on every folder shape; pool-raw 31 % walking-only; LODO 97.67/97.70; big-offset phones 95.5 % natural | ADR-017 |
| [EXP-010](EXP-010-levers-and-block-fill.md) | Four enhancement levers; why walking-only folders failed; contiguous block fill | E10 | Sit/Stand, class-conditional, augmentation rejected; fill + gate 0.15: small natural 88.9 → 92.3, big walking 84.7 → 92.2, LODO 97.71 | ADR-019 |
| [EXP-011](EXP-011-lean-head-to-head-r7.md) | Does the team member's lean single-sample pipeline reproduce and beat R6? Hybrids? | E11 (`--only assessment`) | reproduced 98.49 %; + R6 corrector wins LODO and all 24 fake-phone cells; loses one tiny-offset attack; R7 = LGB+SVM + corrector, LODO 98.46, phones mean 88.0 → 96.5 | ADR-020 |
