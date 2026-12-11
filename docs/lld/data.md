# Module: data

- **Owner:** Ahmed Moselhi
- **Status:** Implemented
- **Code:** `src/robust_har/data/`: `io.py`, `split.py`, `download.py`; constants in `src/robust_har/config.py`
- **ADRs:** [ADR-015](../decisions/ADR-015-dataset-v2-and-validation.md), [ADR-018](../decisions/ADR-018-uci-har-provenance.md)

## Responsibility
Turn files on disk into NumPy arrays with the brief's ordering guarantees, and split the labelled data. Does **not** clean, scale or interpret values.

## Interfaces
| Direction | Interface | Contract |
|---|---|---|
| Provides | `load_training(root) -> TrainingSet(X, y, devices, device_names)` | every `Device_*` sub-folder; empty folders skipped with a warning; labels must be 0-5 |
| Provides | `list_sample_files(folder) -> list[Path]` | `<int>.csv` sorted by **integer** stem; a non-numeric `.csv` name raises `DataFormatError`; other files ignored |
| Provides | `read_sample(path) -> (561,)` | header + exactly one data row; columns reordered by header names `"0"…"560"`; `target` dropped; empty cell → NaN |
| Provides | `load_samples(folder)`, `load_ground_truth(path)` | convenience |
| Provides | `split_training(ts) -> (train, val)`, `split_indices(y, devices)` | stratified 20 % per device (`VAL_FRACTION = 0.2`, `SEED = 0`) |
| Provides | `write_holdout(val)`, `har-holdout` / `poe holdout` | validation split as `data/holdout/data/1.csv…N.csv` + `ground_truth.txt` + `devices.txt` (1444 files) |
| Provides | `har-download --archive <zip>` / `poe data` | extracts the TA re-release into `data/Student_Release_v2/` |

## Data
- Training CSV: 561 float columns `"0"…"560"` + `target`; sample CSV: same header without `target`, one row.
- Dataset v2: Device_A 3604 rows, Device_B 3605 rows. `data/` is never committed.
- Constants (`config.py`): `N_FEATURES = 561`, `CLASS_NAMES`, `TRAIN_DIR`, `HOLDOUT_*`, `MODEL_PATH`, `REPORTS_DIR`, `RESULTS_DIR`, `SEED`.

## Internal design
`read_sample` is a hand-rolled parser (split lines and commas, `float()`): about 1 ms per file vs about 23 ms with `pandas.read_csv` for one 561-column row. I/O is not timed in `time.txt`, but the graders still wait for it.

## Validation and failure modes
| Failure | Behaviour |
|---|---|
| `10.csv` before `2.csv` | numeric sort (test `test_numeric_order_not_lexicographic`) |
| Stray `notes.txt` | ignored |
| `sample.csv` (non-numeric name) | `DataFormatError`: refuse to guess the order |
| Malformed sample at inference | the inference module substitutes an all-NaN row, so the line count stays N |
| Missing dataset | `FileNotFoundError` pointing to [SG-001](../guides/SG-001-setup-and-run.md) |

## Tests
`tests/test_data_io.py`, `tests/test_split.py`.
