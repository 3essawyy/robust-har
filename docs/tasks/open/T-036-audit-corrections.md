# T-036 Audit corrections

- **Status:** In progress
- **Branch:** `sameh`

## Plan and implemented changes

Fit a separate evaluation model on the training partition when the final experiment is
explicitly invoked. Reject identical feature rows across training and validation before fitting.
The deployed bundle replay had scored training rows and its historical 100 percent result
must be treated as a contract check.

Update both main and fallback estimators during family comparison and parameter tuning.
The historical comparison and tuning outputs require regeneration before reuse.

Stream R7 CSV inference with one timed prediction per record. Preserve the legacy batch
adaptation path. Require the submission files and include both README filename variants.
Default packaging to Team 4. Include the last feature in synthetic block generation.

## Verification and remaining work

Five focused regression tests passed without fitting estimators. The selected suite completed
with 34 passing tests, including existing synthetic inference, data and evaluation checks.
Those existing inference tests fit temporary synthetic models. The v2 dataset and LightGBM are unavailable in
the current Python environment. Production retraining and experiment execution require the
user's approval. Existing bundle and result artifacts are preserved.

The report prose and compiled PDF still require revision after obtaining corrected results.
Linux installation, Docker execution and a complete release-package check remain pending.
