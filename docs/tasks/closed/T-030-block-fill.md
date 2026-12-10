# T-030: Contiguous block fill in the offset corrector (levers 2 + 4)

- **Status:** Done (option added, off by default; shipped in the R6 release PR if adopted)
- **Phase:** M1
- **Modules:** [preprocessing](../../modules/preprocessing/README.md), experiments
- **Depends on:** T-022, T-029
- **Session:** S007
- **Branch:** `exp/T-030-block-fill`

## Goal
EXP-009's weak spots were small offsets (natural mix 88.9 %) and walking-only folders with a big offset (84.7 %). Find the cause and fix it.

## Diagnosis
On every failing walking-only phone the block lay in the high-index features (~260-500). The corrector fired, but only on some of the block's features: features with a wide natural spread never leave the envelope, so they kept the offset. The leftover shift pushed the gate score to 0.106-0.109 (gate 0.1), the gate opened per-device statistics, and a one-activity folder collapsed (33-39 %).

## Change
- `OffsetConfig.fill_block`: correct the whole span from the first to the last carrier (device offsets are contiguous blocks, EXP-008).
- `OffsetConfig.fill_min_density = 0.5`: fill only when the carriers already cover half of their span. Measured density: block phones ≥ 0.75 (5th percentile); generic or drifting devices ≤ 0.07. Without this guard, a generic affine device lost 7 pp and 2-sd drift lost 15 pp.
- Named configs in `models/final.py`: `R5_CONFIG`, `FILL_CONFIG`, `FILL_G15_CONFIG` (fill + gate 0.15), registered in `RELEASES` and scored automatically by `poe fakephones`.

## Results (`docs/reports/results/fakephones.json`)
| Config | LODO mean | big natural / walking | small natural / static / walking |
|---|---|---|---|
| R5 | 97.68 | 95.5 / 84.7 | 88.9 / 83.7 / 84.6 |
| fill | 97.71 | 95.8 / 86.4 | 92.3 / 89.6 / 91.0 |
| R5 + gate 0.15 (no fill) | 97.68 | 95.5 / 92.0 | 88.9 / 83.7 / 83.9 |
| fill + gate 0.15 | 97.71 | 95.8 / 92.2 | 92.3 / 89.6 / 91.0 |

Attribution: the gate fixes big-offset walking folders; the fill fixes small offsets and the gate's side effect on small-offset walking folders (EXP-010).

Stress suite (EXP-008 scenarios): block +5 on 0-100 77.4 → 97.6; drift 1 sd 86.1 → 90.7; worst cell −0.4 pp (generic affine, 2 sd). Rejected levers (Sit/Stand stage 2, class-conditional corrector, augmentation): EXP-010. Prototype scripts: `docs/experiments/prototypes/`.

## Explain it
- **What:** the corrector already finds a shared offset per record. It now also corrects the features *between* the ones it found, as long as they form a block.
- **Why:** a feature with a naturally large spread can hide an offset of 8-13, but it still belongs to the shifted block.
- **Why the density guard:** without it, a device that shifts scattered features would have the offset subtracted from hundreds of untouched features.
- **Examiner question:** "Isn't that over-fitted to your fake phones?" Both real devices have contiguous blocks, the 0.5 threshold sits halfway between the two measured groups, and LODO (real devices) did not drop.
