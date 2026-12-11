# Module: evaluation

- **Owner:** Mohamed Karamallah
- **Status:** Implemented
- **Code:** `src/robust_har/evaluation/`: `metrics.py`, `shift.py`, `score.py`
- **ADRs:** [ADR-015](../decisions/ADR-015-dataset-v2-and-validation.md), [ADR-017](../decisions/ADR-017-offset-reference-and-fakephones.md)

## Responsibility
Measure and explain performance, and simulate new phones: accuracy, macro-F1, per-class scores, confusion matrix; synthetic shifts and block "fake phones"; scoring a `results.txt` / `time.txt` pair.

## Interfaces
| Direction | Interface | Contract |
|---|---|---|
| Provides | `evaluate(y_true, y_pred) -> Evaluation` | `accuracy`, `macro_f1`, per class, `confusion` (rows = true class), `top_confusions` |
| Provides | `random_block_phones(n, n_features, seed=123, width=(20, 250), magnitude=(1, 15)) -> list[BlockPhone]` | one constant offset (random sign) on one random contiguous block per phone |
| Provides | `apply_block(X, phone)` | adds the phone's offset to its block |
| Provides | `apply_shift(X, ShiftSpec, rng)` | offset (× σ on a random fraction of features), log-normal gain, per-record noise, outlier records |
| Provides | `python -m robust_har.evaluation.score results.txt ground_truth.txt [time.txt]` / `poe score` | JSON summary; exit 1 on a length mismatch |

## Internal design
- **Fake phones** ([EXP-009](../experiments/EXP-009-v2-baseline-fakephones.md), [EXP-011](../experiments/EXP-011-lean-head-to-head-r7.md)): Device_B validation rows (never seen by the model) + one `BlockPhone` each. Strata by offset size: tiny (0.05-1, added in EXP-011, below the OOB guard), small, big; 30 phones per stratum. Folder shapes: natural mix, static only, sit+stand, walking only, small folders, mixed phones (built in `experiments/fakephones.py`).
- `ShiftSpec` defaults model a generic new phone: offsets 3σ on 50 % of the features, gain σ 0.2; the robustness experiment sweeps each factor.

## Tests
`tests/test_evaluation.py`, `tests/test_fakephones.py`.
