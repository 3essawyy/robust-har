# Decisions (ADRs)

Never delete or rewrite an accepted ADR. To change a decision, add a new ADR and mark the old one `Superseded by ADR-NNN`. Template: [_TEMPLATE.md](_TEMPLATE.md). **Valid for R7?** says whether a decision still governs the shipped model: read only the Yes and Partly rows to learn the current design.

| ID | Title | Status | Valid for R7? | Date |
|---|---|---|---|---|
| [ADR-001](ADR-001-team-workflow-and-docs.md) | Team workflow and documentation structure (mirrors GATP) | Accepted | Partly: docs layout replaced by ADR-021 | 2026-11-04 |
| [ADR-002](ADR-002-tech-stack-and-tooling.md) | Tech stack and tooling (Python 3.12, uv, CPU-only, scikit-learn) | Accepted | Yes (LightGBM added at runtime by ADR-020) | 2026-11-04 |
| [ADR-003](ADR-003-data-usage-policy.md) | Data usage: train on Device_* only; validation labels for selection only; Device_A missing | Superseded by ADR-015 | No: superseded by ADR-015 | 2026-11-04 |
| [ADR-004](ADR-004-unlabeled-test-time-adaptation.md) | Unlabeled test-time adaptation (per-device standardization + device discovery); amortized timing | Accepted | Partly: timing rule yes; batch adaptation R1-R6 only | 2026-11-04 |
| [ADR-005](ADR-005-validation-protocol.md) | Validation protocol: in-domain CV, simulated-shift CV, validation | Superseded by ADR-015 | No: superseded by ADR-015 | 2026-11-04 |
| [ADR-006](ADR-006-feature-selection.md) | Feature selection: train-only ANOVA F filter | Accepted | R1-R6 only (R7 uses fixed blocks) | 2026-11-04 |
| [ADR-007](ADR-007-final-model.md) | Final model: RBF SVM on per-device-standardized, ANOVA-selected features | Accepted | R1-R6 only (R7 model: ADR-020) | 2026-11-04 |
| [ADR-008](ADR-008-model-artifact.md) | Model artifact: committed pickle bundle | Accepted | Yes | 2026-11-04 |
| [ADR-009](ADR-009-docker-image.md) | Docker image for inference | Accepted | Yes | 2026-11-04 |
| [ADR-010](ADR-010-hf-space.md) | Bonus: Hugging Face Space, deployed by a team member | Accepted | Yes | 2026-11-04 |
| [ADR-011](ADR-011-git-flow.md) | Git flow in cloud sessions | Accepted | Yes | 2026-11-04 |
| [ADR-012](ADR-012-report-in-latex.md) | Report in LaTeX, numbers generated | Accepted | Yes | 2026-11-04 |
| [ADR-013](ADR-013-small-test-set-fallback.md) | Small test sets: lower split/stats minimums + logistic-regression fallback | Accepted | R1-R6 only | 2026-11-05 |
| [ADR-014](ADR-014-per-sample-offset-correction.md) | Per-sample offset correction by default; batch adaptation only behind a gate | Accepted | Yes (corrector kept in R7) | 2026-11-16 |
| [ADR-015](ADR-015-dataset-v2-and-validation.md) | Dataset v2 (TA re-release) only; per-device 20 % split + leave-one-device-out; ship on A+B | Accepted | Yes | 2026-11-28 |
| [ADR-016](ADR-016-archp-repository-layout.md) | Repository layout follows ARCHP (docs/reports, tools/) | Accepted | Partly: docs layout replaced by ADR-021 | 2026-11-28 |
| [ADR-017](ADR-017-offset-reference-and-fakephones.md) | Clean device (Device_B) as offset-correction reference; LODO + fake phones as selection criterion | Accepted | Yes | 2026-12-08 |
| [ADR-018](ADR-018-uci-har-provenance.md) | Training data verified as public UCI HAR rows; public dataset unused until the TA approves | Accepted | Yes | 2026-12-09 |
| [ADR-019](ADR-019-block-fill-and-gate.md) | Contiguous block fill (density ≥ 0.5) and gate 0.15: R6 | Accepted | Yes (block fill kept in R7; gate R6 only) | 2026-12-10 |
| [ADR-020](ADR-020-ship-lean-corrector-r7.md) | Ship the lean single-sample pipeline (LightGBM + SVM) behind R6's offset corrector: R7; LightGBM becomes a runtime dependency | Proposed (PR open) | Pending: valid once PR #17 merges | 2026-12-11 |
| [ADR-021](ADR-021-centralized-docs.md) | Centralized docs: START-HERE, one HLD, LLD per module, source-of-truth, archive | Accepted (user, S008) | Yes | 2026-12-11 |

## Open decisions
| Topic | Decide when |
|---|---|
| Second-order alignment (CORAL) or pseudo-label class-balanced stats | only if a new device shows prior/covariance shift |
