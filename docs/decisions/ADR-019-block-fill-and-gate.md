# ADR-019: Contiguous block fill (density ≥ 0.5) and gate 0.15 (R6)

- **Status:** Accepted (S007, adoption rule agreed with the user beforehand)
- **Date:** 2026-12-10
- **Session:** S007
- **Related:** [EXP-010](../experiments/EXP-010-levers-and-block-fill.md), [ADR-014](ADR-014-per-sample-offset-correction.md), [ADR-017](ADR-017-offset-reference-and-fakephones.md), [ADR-018](ADR-018-uci-har-provenance.md), T-030, T-031

## Context
R5's weak spots were small offsets and walking-only folders with a big offset (EXP-009). EXP-010 found two causes. (a) Features with a wide natural spread inside a shifted block never leave the envelope, so they keep the offset; this matters most for small offsets. (b) On one-activity folders the leftover shift pushes the gate score just past 0.1, and per-device statistics then wreck the folder.

## Decision
1. `OffsetConfig(fill_block=True, fill_min_density=0.5)`: once a shared offset is found, correct every feature from the first to the last carrier, if the carriers already cover at least half of that span.
2. Gate 0.1 → **0.15**. This fixes (b): big-offset walking 84.7 → 92.0 % on its own. Alone, it makes small-offset walking folders slightly worse (83.9 %), and the fill removes that side effect (91.0 %). Neither change is shipped without the other.
3. Shipped as **R6** (`FINAL_CONFIG = FILL_G15_CONFIG`). R5 stays available as `R5_CONFIG` and as tag `r5`.

## Alternatives rejected (EXP-010)
Sit/Stand second stage (LODO −0.3 to −1.1 pp), class-conditional second correction (smaller gain, double the work), block-offset augmentation (LODO −1.2 / −27 pp), fill without the density guard (−7 to −15 pp on generic/drift devices).

## Consequences
- Small offsets, natural mix 88.9 → 92.3 %; big offsets, walking-only 84.7 → 92.2 %; LODO 97.68 → 97.71 %; worst stress cell −0.4 pp; speed unchanged.
- A device that shifts a block and also scattered features gets the block filled only if the block dominates its carriers.
