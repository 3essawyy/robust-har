# Module: inference

- **Owner:** Mohamed Karamallah
- **Status:** Implemented
- **Code:** `src/robust_har/inference/`: `predictor.py`, `cli.py`; root `infer.py`
- **ADRs:** [ADR-004](../decisions/ADR-004-unlabeled-test-time-adaptation.md) (timing), [ADR-008](../decisions/ADR-008-model-artifact.md)

## Responsibility
Implement the brief's §9 contract: `python infer.py <data_dir>` → `results.txt` and `time.txt` in the working directory ([REQ-I1..I4](../source-of-truth/REQ-requirements.md)).

## Interfaces
| Direction | Interface | Contract |
|---|---|---|
| Provides | `infer.py DATA_DIR [--model PATH] [--out-dir DIR] [-q]` | default model `models/model.pkl` next to `infer.py`; default output = current directory; accepts the `data` folder or its parent |
| Provides | `infer_folder(data_dir, model_path, out_dir) -> InferenceRun`, `run(pipeline, X, files)`, `write_outputs` | used by experiments (final stage) and the HF app |
| Consumes | data (`list_sample_files`, `read_sample`), models (`load_bundle`; any pipeline with `adapt` / `predict_one`) | |

## Internal design (order of work)
1. **Untimed I/O:** list `<int>.csv` numerically and read every row. An unreadable file becomes an all-NaN row (logged), so line *i* still matches `i.csv`.
2. **Timed one-off:** `pipeline.adapt(X)` plus one warm-up `predict_one` → `T_adapt`. R7: about 4 ms in total (nothing to adapt; the warm-up loads the models' code paths).
3. **Timed loop:** `perf_counter` just before `predict_one(x)` (record already in memory) and just after. Charged time = `t_i + T_adapt / N`.
4. Write `"{label}\n"` and `"{seconds:.3f}\n"` per record.

`infer.py` prepends `src/` to `sys.path`, so it runs from a plain checkout or the unzipped submission without installing the package. The `forbidden` import contract keeps `experiments`, `evaluation` and plotting out of this module.

## Validation and failure modes
| Failure | Behaviour |
|---|---|
| Missing model | `FileNotFoundError` naming `poe train` |
| Empty folder | empty output files |
| Non-numeric `.csv` name | `DataFormatError` |
| NaN values in a record | handled by the model (R7: OOB mask) |

## Tests
`tests/test_inference.py` (CLI formats, numeric order, amortized timing, unreadable file, parent folder, empty folder); `tests/test_lean.py` (CLI with an R7 bundle); CI Docker job.

## Measured (R7, holdout, 1444 files)
About 2 ms mean per record locally, 2.4 ms in Docker; the holdout score is a contract check only, since the shipped model has seen those rows ([TC-009](../source-of-truth/acceptance-test-definitions.md), [TC-010](../source-of-truth/acceptance-test-definitions.md)).
