# ADR-014: Per-sample offset correction is the default route; batch adaptation only behind a gate

- **Status:** Accepted (decided by Claude under the S004 mandate "take the lead and document every cut"; for the team to review)
- **Date:** 2026-11-16
- **Session:** S004
- **Related:** REQ-P2, REQ-M5, REQ-M7, REQ-G1, EXP-008; amends ADR-004, ADR-007, ADR-013

## Context
EXP-008 measured two things:
- The device effect in the released data is one constant offset (+10) on features 0-100, present or absent. Nothing else differs between devices.
- The S003 model (cluster devices, z-score each with its own statistics) collapses to 12-65 % when a device's activity mix is skewed, and loses 10-40 pp on minority devices, tiny folders and outlier-contaminated devices.

## Decision
1. **Per-sample offset correction first** (`robust_har.preprocessing.offset.OffsetCorrector`). A record's features that lie far outside the training envelope and agree on one residual value are shifted back by that value. No batch, no clustering, no fixed offset value or block.
2. **Default route:** corrected record -> training (reference) statistics -> clip +/-3 -> ANOVA filter -> RBF SVM fitted on that standardization (`fallback_model="svc_rbf"`).
3. **Gate to the old route:** device clustering still runs on the corrected batch. A discovered device with at least 12 records is z-scored with its own statistics (ADR-004) only if more than 10 % of its selected-feature medians lie outside the training class envelope, i.e. it still looks shifted. A skewed activity mix does not trigger the gate, because its medians sit at one class's median.
4. The S003 model stays reproducible: tag `v1-webchat-baseline`, branch `baseline/v1-webchat`, `V1_CONFIG` in `src/robust_har/experiments/stress.py`.

## Cuts (what we accept losing, and why)
| Cut | Cost (EXP-008) | Why accepted |
|---|---|---|
| Drift over the file order | -3 to -5 pp vs v1; both models are poor (80-92 %) | File order is shuffled in the released data; no drift is present; neither model solves it |
| Mild generic affine device (2 sd offsets, gain 0.2) | 93.9 vs 97.2 % | Not in the released data; the gate catches strong shifts (97.5 %) and v1 remains available |
| 4 devices with 2 generic ones | 88.8 vs 94.5 % | Clustering merges devices; same reasoning |
| Other block offsets (+5, +25) | -0.4 to -1.0 pp | Residual estimation noise; candidate for tuning (T-022) |
| Speed | 0.50 -> 0.63 ms per sample | Far below the 5 ms budget agreed in S004; accuracy and robustness dominate |
| Generic shift **and** skewed mix on the same device | unhandled by both models | Needs pseudo-label alignment; only if staff confirm such devices |

## Alternatives considered
| Option | Why not |
|---|---|
| Keep v1 | Best only if every hidden device has a balanced activity mix, at least 100 files and few outliers; catastrophic otherwise |
| Hard-code "subtract 10 from features 0-100 when feature 0 > 5" | Same score on the released data, but breaks on any other offset or block and is hard to defend in the oral |
| Pseudo-label class-conditional alignment (handles generic shift and skew together) | More moving parts; no evidence the hidden data needs it; revisit after staff answers |

## Consequences
- Validation 97.31 -> 97.38 % (2 more correct); the gain is robustness, not validation accuracy.
- `models/model.pkl` grows to 5.5 MB (two SVMs).
- Report sections on adaptation, the ablation tables and the small-folder experiment describe v1 and must be rewritten for v2 before submission (T-025).
- Hyperparameters need re-tuning under leave-one-device-out (T-022).
