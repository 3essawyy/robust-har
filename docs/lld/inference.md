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
1. List sample files in numeric order.
2. For R7, read one CSV, start the timer, predict once, then stop the timer. Parse failures are logged and replaced with an all-missing record.
3. Historical R1-R6 pipelines read the folder and charge batch adaptation across samples.
4. Write one label and one three-decimal time per record. No warm-up prediction is performed.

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
