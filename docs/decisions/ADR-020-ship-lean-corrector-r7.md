# ADR-020: Ship the lean single-sample pipeline behind R6's offset corrector (R7)

- **Status:** Proposed (PR open; becomes Accepted when merged)
- **Date:** 2026-12-11
- **Session:** S008
- **Related:** T-032, EXP-011, ADR-014, ADR-017, ADR-019; modules models, inference, deploy

## Context
A team member's from-scratch pipeline (`feat/lean-pipeline`, `feat/oob-adaptive`) reported LODO 98.52 % against R6's 97.71 %. EXP-011 reproduced it from source (98.49 %, 98.52 % with nested weights) and scored it, R6 and hybrids on one harness. With R6's per-sample offset corrector in front, the lean pipeline beats R6 on LODO (+0.75 pp) and on all 24 fake-phone cells (mean 88.0 → 96.5 %). It loses one tiny-offset attack cell by 6.1 pp. The adoption rule locked before the run forbade any cell more than 2 pp worse; the team amended that criterion after seeing the results (recorded as post hoc in EXP-011 §5).

## Decision
Ship **R7** = `R7_CONFIG` in `src/robust_har/models/final.py`:
1. R6's per-sample offset corrector (block fill, reference Device_B);
2. the lean preprocessor (keep 0-14 and 266-560, row-centre 15-64, drop 65-265; z-score with training statistics; zero every out-of-bounds entry);
3. soft vote of LightGBM (0.65) and RBF SVM (0.35). No MLP, so no PyTorch to train.

The model is single-sample: `adapt()` does nothing, so folder shape and size no longer matter.

`SHIPPED_CONFIG` selects the shipped release (R7). `FINAL_CONFIG` keeps meaning the final HARPipeline config (R6) for the HARPipeline-family experiments. `build()` makes either family.

## Alternatives considered
| Option | Why not |
|---|---|
| Keep R6 (the locked rule) | Loses every fake-phone cell by 1.6-29 pp and LODO by 0.75 pp |
| His 3-model ensemble without the corrector | Big offsets 93.1 vs 98.2; the corrector adds +3 pp to the fake-phones mean |
| His 3-model / OOB-adaptive + corrector | Tie with R7 (within 0.5 pp) but needs PyTorch to train; OOB-adaptive trades the combined attack (82 %) for the noise attack |
| R6 front end + his members | LODO 98.17; collapses on big attacks R6's front end cannot remove |

## Consequences
- **LightGBM becomes a runtime dependency** (`pyproject.toml` dependencies, `requirements.txt`). The import contract still forbids `robust_har.inference` from importing it directly; it is loaded when the bundle is unpickled. PyTorch sits in its own `assessment` extra (EXP-011 reproduction only; not installed by CI, where Linux would pull the CUDA wheels).
- **Docker:** LightGBM needs `libgomp.so.1`. The image links scikit-learn's bundled copy into `/usr/lib` instead of `apt-get` (the build machine's network refused the Debian mirror; it also keeps one OpenMP runtime). The build's load check fails loudly if it is missing.
- Per record 2.3 ms (R6 1.3 ms); Docker mean 2.4 ms, well within the 5 ms budget.
- `SVC(probability=True)` is deprecated in scikit-learn 1.9 (removal in 1.11). It is pinned by `requirements.txt`; replace it with `CalibratedClassifierCV` before upgrading.
- Report text, module docs and both notebooks still describe R6 (T-025 plus a notebook follow-up).
- **Fallback:** `SHIPPED_CONFIG = R6_CONFIG` + `uv run poe train`, or tag `r6`.
