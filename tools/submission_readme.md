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

Header rows are optional: a file with just the 561 values is read in order. A single CSV holding every sample (passed directly, or as the only CSV in the folder) also works: one output line per row, in row order.

**Timing rule:** files are read first (disk I/O is untimed). The only one-off step (a warm-up prediction) is timed and divided equally over all lines, so each line is that record's preprocessing + prediction time plus its share.

## Docker
```bash
docker build -t robust-har .
docker run --rm -v /path/to/data:/data:ro -v "$PWD/out":/out robust-har
```
`results.txt` and `time.txt` appear in `./out/`. The image needs no network at run time.

## Dependencies
`requirements.txt` (pinned): numpy, pandas, scipy, scikit-learn, joblib, lightgbm.

## How it works
Different phones add a calibration offset to blocks of features (Device_A: +12.5 on features 15-135). The model classifies **each record on its own**, so a test folder of one activity or of mixed phones is handled the same way. For each record:

1. a per-sample **offset corrector** compares it with the clean reference phone and, if many features share one offset, subtracts it from the whole contiguous block;
2. a **lean preprocessor** keeps features 0-14 and 266-560, row-centres 15-64 (a constant offset there cancels) and drops the noise block 65-265;
3. after z-scoring with training statistics, any value outside the training range is set to 0 (an **out-of-bounds guard**);
4. a **LightGBM + RBF SVM** soft vote (0.65 / 0.35) gives the label.

The report explains every design decision and the experiments behind it.

## Retraining and scoring (optional)
The shipped model is ready to use. To retrain it, put the course release in a folder with `Device_A/` and `Device_B/` and run, with `src` on `PYTHONPATH`:
```bash
PYTHONPATH=src python -m robust_har.train --train-dir path/to/Student_Release_v2 --out models/model.pkl
```
To score a `results.txt` against known labels:
```bash
PYTHONPATH=src python -m robust_har.evaluate score results.txt ground_truth.txt time.txt
```
The dataset is not included.

## Layout
```
infer.py               submission entry point
models/model.pkl       trained pipeline (loaded automatically)
src/robust_har/        config · data · preprocess · model · train · evaluate · infer
requirements.txt       pinned runtime dependencies
Dockerfile             inference image
```
