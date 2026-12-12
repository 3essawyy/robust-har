# Robust Human Activity Recognition under device shift

Course project for **Pattern Recognition and Neural Networks** (Cairo University, Computer Engineering). **Team 4**: Yousef Mohamed Elessawy Elnaqieb, Ahmed Sameh Salah Moselhi, Mohamed Ashraf Mohamed Karamallah.

Classifies smartphone inertial telemetry (561 features per record) into six activities — 0 Walking, 1 Upstairs, 2 Downstairs, 3 Sitting, 4 Standing, 5 Laying — on phones **not seen during training**.

| Metric (shipped model) | Value |
|---|---|
| Held-out validation (20 % of each phone, never used for fitting) | **99.24 %** (10 of 11 errors Sitting ↔ Standing) |
| Leave-one-device-out (train on one phone, test on the other) | **98.53 % / 98.39 %** (unseen Device_A / Device_B) |
| Simulated new phones (offset on a random feature block; mean over all cells) | **96.5 %** |
| Time charged per record (`time.txt`) | about 2 ms (2.4 ms in Docker) |
| Conventional pipeline (one global scaler + RBF SVM, no device handling), cross-device | 18-20 % |

Live demo (bonus, hosted on Railway): https://robust-har-production.up.railway.app

The service sleeps when idle, so it takes time to start up. Open the URL once, wait about a minute, then reload and try again.

## Quick start: where inputs go, where outputs appear
1. **Install** (once): `pip install -r requirements.txt` (Python 3.12).
2. **Put the records in one folder**, one record per file, named by number:
   ```
   my_records/
     1.csv   2.csv   …   N.csv      # each: a header row ("0" … "560") + one row of values
   ```
   A `target` column, if present, is ignored. You can also pass the parent folder if the CSVs sit in a `data/` sub-folder.
3. **Run** from the folder where you want the results:
   ```bash
   python path/to/infer.py my_records
   ```
4. **Outputs** appear in that same (current) folder:
   - `results.txt`: one predicted label (0-5) per line, line *i* = `i.csv`;
   - `time.txt`: the time spent on each record, in seconds (3 decimals).

   Use `--out-dir DIR` to write them elsewhere. The trained model (`models/model.pkl`) is found automatically.

## How it works
Different phones add a calibration offset to blocks of features (Device_A: +12.5 on features 15-135). The model classifies **each record on its own**, so a test folder of one activity or of mixed phones is handled the same way. For each record:

1. a per-sample **offset corrector** compares it with the clean reference phone and, if many features share one offset, subtracts it from the whole contiguous block;
2. a **lean preprocessor** keeps features 0-14 and 266-560, row-centres 15-64 (a constant offset there cancels) and drops the noise block 65-265;
3. after z-scoring with training statistics, any value outside the training range is set to 0 (an **out-of-bounds guard**);
4. a **LightGBM + RBF SVM** soft vote (0.65 / 0.35) gives the label.

The report (`Report.pdf`) explains every design decision and the experiments behind it.

## Run inference (as the brief specifies)
```bash
pip install -r requirements.txt
python infer.py /path/to/data
```
Reads `1.csv … N.csv` in numeric order, loads `models/model.pkl` automatically, and writes `results.txt` (one label 0–5 per line) and `time.txt` (seconds per sample, 3 decimals) to the **current working directory**. Options: `--model PATH`, `--out-dir DIR`, `-q`.

Sample files may come with or without the header line. A single CSV holding every sample (passed directly, or as the only CSV in the folder) also works: one output line per row, in row order.

**Timing rule:** files are read first (disk I/O is untimed, per the brief). Any one-off step before the loop (here only a warm-up prediction, a few ms) is timed and divided equally over all lines. Each line = that record's preprocessing + prediction time + its share of the one-off step.

### Docker
```bash
docker build -t robust-har .
docker run --rm -v /path/to/data:/data:ro -v "$PWD/out":/out robust-har
```
`results.txt` and `time.txt` appear in `./out/`. The image needs no network at run time.

## Dependencies
- **Runtime** (`requirements.txt`, pinned): numpy, pandas, scipy, scikit-learn, joblib, lightgbm.
- **Development** (with [uv](https://docs.astral.sh/uv/), which installs Python 3.12): `uv sync --extra research` adds matplotlib and py7zr for the report figures; `--extra app` adds gradio for the demo.

## Reproduce
```bash
uv sync --extra research
uv run har-download --archive path/to/Student_Release_v2-....zip   # extracts to data/Student_Release_v2/
uv run poe train          # retrain models/model.pkl from both devices
uv run poe experiments    # held-out validation, leave-one-device-out, timing: the report's tables and figures
uv run poe holdout        # validation split as a brief-format folder (data/holdout/)
uv run poe infer          # infer.py on that folder
uv run poe score          # contract + timing check
```
The shipped model has seen the holdout rows (it is trained on both devices), so `poe score` checks the contract and timing, not accuracy. Reported accuracies come from models that never saw the scored rows: the 80/20 split and leave-one-device-out.

**Notebook:** [`notebooks/robust_har_pipeline.ipynb`](notebooks/robust_har_pipeline.ipynb) runs the whole pipeline end to end (data → shift → offset correction → lean preprocessor → LightGBM + SVM → held-out validation → leave-one-device-out → model comparison → `infer.py` contract), about 2 minutes. Needs `pip install matplotlib jupyter` on top of `requirements.txt`.

**Tests:** `uv sync --extra research` then `uv run pytest` runs the test suite (synthetic data; the dataset tests skip without `data/`).

## Layout
```
infer.py               submission entry point
models/model.pkl       trained pipeline (loaded automatically)
src/robust_har/        config · data · preprocess · model · train · infer · evaluate
tools/                 packaging and report generation (not shipped)
notebooks/             end-to-end pipeline notebook
tests/                 pytest suite
app/                   Gradio app for the Hugging Face Space (bonus)
Dockerfile             inference image
```

## Small test folders
The model uses no statistics of the test folder, so a folder of one file is classified exactly like a folder of thousands.

## Data
**Data usage statement:** only the TA re-release (`Student_Release_v2`, 2026-11-28: `Device_A` + `Device_B`) is used. 20 % of each device (stratified by class) is held out for validation; leave-one-device-out (A ↔ B) is the unseen-device estimate; the shipped model is trained on both devices. The first release (and its labelled `eval_data`) is not used.

The dataset is **not** included. Download the TA's `Student_Release_v2` zip and run `uv run har-download --archive <zip>`.
