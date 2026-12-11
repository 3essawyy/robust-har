# Module: models

- **Owner:** Ahmed Moselhi; `lean.py` Mohamed Karamallah
- **Status:** Implemented
- **Code:** `src/robust_har/models/`: `lean.py` (R7), `pipeline.py` (R1-R6), `final.py`, `train.py`, `bundle.py`, `zoo.py`, `cv.py`, `fast.py`
- **ADRs:** [ADR-007](../decisions/ADR-007-final-model.md), [ADR-008](../decisions/ADR-008-model-artifact.md), [ADR-013](../decisions/ADR-013-small-test-set-fallback.md), [ADR-019](../decisions/ADR-019-block-fill-and-gate.md), [ADR-020](../decisions/ADR-020-ship-lean-corrector-r7.md)

## Responsibility
Turn raw records into labels: the shipped `LeanEnsemble` (R7) and the `HARPipeline` family (R1-R6, kept as reference and fallback). Also the named release configs, training, persistence, the model zoo and the CV protocols.

## Interfaces
| Direction | Interface | Contract |
|---|---|---|
| Provides | `build(config) -> LeanEnsemble \| HARPipeline` (`final.py`) | unfitted pipeline for a release config of either family |
| Provides | `R5_CONFIG`, `R6_CONFIG`, `R7_CONFIG`, `RELEASES`, `SHIPPED_CONFIG = R7_CONFIG`, `FINAL_CONFIG = R6_CONFIG` | `FINAL_CONFIG` is the HARPipeline reference used by the older experiments |
| Provides | `pipeline.fit(X, y, devices)` | both families; `LeanEnsemble` uses `devices` only to pick the corrector's reference rows |
| Provides | `pipeline.adapt(X) -> adaptation` | once per test folder, label-free; R7 returns `LeanAdaptation(n_records, n_devices=1)` and computes nothing |
| Provides | `pipeline.predict_one(x, adaptation) -> int` | the per-record step `infer.py` times; equals `predict` row by row (tested) |
| Provides | `pipeline.predict(X, adaptation=None)` | batch |
| Provides | `train(train_dir, config=SHIPPED_CONFIG)`, `har-train` / `poe train` | fits on all labelled rows, writes `models/model.pkl` |
| Provides | `save_bundle(pipeline, path, extra)`, `load_bundle(path) -> (pipeline, meta)` | joblib pickle + metadata (`config.describe()`, versions, feature count) |
| Provides | `make_model(name, params, seed)`, `in_domain_cv`, `shifted_cv`, `validate` | model zoo and protocols of the HARPipeline experiments |
| Consumes | preprocessing (`OffsetCorrector`, `DomainStats`, `DeviceClusterer`), features, scikit-learn, LightGBM | |

## R7: `LeanEnsemble` (`lean.py`)
**Fit** (`fit(X, y, devices)`):
1. `OffsetCorrector(OffsetConfig(fill_block=True))` fitted on the Device_B rows (the reference, [ADR-017](../decisions/ADR-017-offset-reference-and-fakephones.md)); all training rows are corrected with it.
2. `LeanPreprocessor.fit`: extract features (below), fit a `StandardScaler`.
3. Fit every member whose weight is above 0: R7 trains `lgb` and `svm` only.

**Predict one record** `x` (561 raw values):
1. `corrector_.transform(x)` (no-op when no offset is found).
2. `LeanPreprocessor.extract_and_mask`:
   - clean part: features `CLEAN_310_IDX` = 0-14 and 266-560; non-finite → 0;
   - block part: features 15-64 minus the record's own block mean (row-centring); non-finite entries are left out of the mean;
   - OOB mask: clean `|x| > 1.05`; block `|x - mean| > 2.05`, or the block's standard deviation `> 1.05` (then the whole block is out); any non-finite entry.
3. z-score the 360 values with the training scaler; set every OOB entry to 0.
4. Each member's `predict_proba`; weighted average with `weights` renormalized over the trained members; `argmax`.

With `oob_weights` set (not in R7), records with at least `oob_thresh = 15` OOB entries use the second weight set (the "OOB-adaptive" variant of EXP-011).

| Member | Settings | Note |
|---|---|---|
| `lgb` | `LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=23, colsample_bytree=0.5, subsample=0.8, min_child_samples=20, reg_lambda=1.0, n_jobs=1)` | single thread: fast for one record |
| `svm` | `SVC(C=100, kernel="rbf", gamma=0.001, probability=True)` | probabilities from Platt scaling |
| `mlp` | `NumpyResidualMLP`: residual MLP trained with PyTorch, inference in NumPy | weight 0 in R7; needs the `assessment` extra to train |

**Config:** `LeanConfig(weights, oob_weights=None, oob_thresh=15, seed=42, offset_correction=True, offset_reference="Device_B")`, frozen; `describe()` goes into the bundle (`"model": "lean"`). `needs_torch` is true only if the MLP has a weight. Weight sets: `LGB_SVM = {lgb 0.65, svm 0.35}` (R7), `STATIC_3`, `LGB_MLP_55`, `OOB_CODE`, `OOB_JSON` (EXP-011 candidates).

**Why these numbers:** the block indices and OOB thresholds come from the author's analysis of both devices (raw features live in [-1, 1]; Device_A's offset sits on 15-135). The weights 0.65 / 0.35 were tuned on LODO; tuning inside the training device gave the MLP weight 0 ([EXP-011](../experiments/EXP-011-lean-head-to-head-r7.md)).

## R1-R6: `HARPipeline` (`pipeline.py`)
`PipelineConfig` (frozen) chains: optional offset correction → standardization (one global scaler, or per device when `adapt=True`) → clip → ANOVA selection → optional reduction → classifier (`model`, `model_params`), plus an optional fallback model fitted on training-reference statistics.
- `adapt(X)`: corrects offsets, discovers devices in the test folder (`DeviceClusterer`), computes each device's statistics on the selected features. A device keeps the training statistics unless more than `gate` (R6: 0.15) of its feature medians lie outside the training class envelope; devices smaller than `min_stats_size` (12) use the fallback model ([ADR-013](../decisions/ADR-013-small-test-set-fallback.md)).
- `predict_one`: assign to a device → standardize → clip → fast predictor.
- R6 = `FILL_G15_CONFIG`: z-score, clip 3, ANOVA F ≥ 100, RBF SVM C = 100, γ = scale, corrector with block fill, gate 0.15.

**Fast predictors** (`fast.py`): `FastRBFSVC` evaluates all RBF kernels with one matrix-vector product and the one-vs-one vote with a precomputed weight matrix (about 0.3 ms instead of 1 ms per record), checked exact against `SVC.predict` at fit time; `FastLinear` for linear fallbacks. Dropped from the pickle and rebuilt on first use. R7 calls the scikit-learn / LightGBM models directly.

## Model zoo (HARPipeline experiments)
`gaussian_nb`, `lda`, `qda`, `logreg`, `linear_svc`, `svc_rbf`, `knn`, `random_forest`, `extra_trees`, `lightgbm`, `mlp`, `ensemble`, plus `lean_lgb` and `soft_vote` (the lean members on HARPipeline features, EXP-011).

## Tests
`tests/test_lean.py` (preprocessor and OOB mask, row-centring, NaN record, R7 config round trip, corrector, `predict_one == predict`, bundle and `infer` CLI with a lean bundle); `tests/test_pipeline.py` (HARPipeline: adaptation, batch = single, fast SVC exact, fallback, every family trains); `tests/test_dataset.py` (real data: shipped config LODO ≥ 97.4 %).

## Known limitations
- R7's weights were tuned on both LODO folds, so its LODO is slightly optimistic.
- Hard-coded block indices assume the brief's 561-feature layout.
- R7 is about 1 ms slower per record than R6 (LightGBM + SVM probabilities).
