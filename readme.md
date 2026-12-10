# Robust Human Activity Recognition (HAR)

Single-sample, shift-resilient HAR classification pipeline for 561-feature smartphone inertial sensor telemetry.

## Architecture Overview
- **Spurious Shortcut Removal:** Drops columns `65–265` permanently (class-dependent variance $\sigma \approx y$ trap).
- **Offset-Invariant Recovery:** Row-centers block `15–64` per sample ($b - \bar{b}$) to eliminate constant calibration offsets across devices.
- **Single-Sample OOB Guard:** Standardizes the 360 retained features (`0–14`, `266–560`, and row-centered `15–64`) and neutralizes any out-of-bounds or non-finite values to `0.0` in z-space.

## Setup
```bash
pip install -r requirements.txt
# For local training/evaluation/plotting:
pip install -r requirements-dev.txt
```

## Training
```bash
python -m src.train
```
This runs a 2-fold LODO check (`Device_A` $\leftrightarrow$ `Device_B`), trains the final pipeline on 100% of `Device_A + Device_B`, and saves `artifacts/model.pkl`.

## Inference
```bash
python infer.py /path/to/data
```
Processes `1.csv, 2.csv, ..., N.csv` in strict numerical order and writes `results.txt` and `time.txt` into the current working directory.

## Mock Grading & Docker
```bash
# Local mock grading (500 single-row CSVs):
python -m tests.mock_grade

# Docker build & mock grading:
docker build -t robust-har:latest .
python -m tests.mock_grade --docker
```
