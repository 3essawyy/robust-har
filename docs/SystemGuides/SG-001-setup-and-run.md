# SG-001: Setup and run

- **Audience:** developer | examiner
- **Last verified:** 2026-11-04 on Linux (4 vCPU) — uv 0.11, Python 3.12.13, Docker 29.9

## Prerequisites
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (installs Python 3.12 itself). Windows: PowerShell `irm https://astral.sh/uv/install.ps1 | iex`.
- Optional: Docker.

## Steps
1. Install:
   ```bash
   uv sync --extra research
   ```
   R7 (ADR-020): LightGBM is a runtime dependency, installed by a plain `uv sync`. PyTorch is in its own `assessment` extra (`uv sync --extra research --extra assessment`), needed only to re-run EXP-011 (`har-experiments --only assessment`).
2. Get the dataset into `data/` (gitignored):
   ```bash
   uv run har-download --archive path/to/Student_Release_v2-....zip
   ```
   Download the zip by hand from the TA's link (2026-11-28 post; there is no stable direct URL). It extracts to `data/Student_Release_v2/Device_A|Device_B`. Use only this release (ADR-015).
   Then write the brief-format validation folder:
   ```bash
   uv run poe holdout
   ```
3. (Optional) retrain — `models/model.pkl` is already committed:
   ```bash
   uv run poe train
   ```
4. Predict the holdout folder `data/holdout/data` (writes `results.txt`, `time.txt` in the current directory):
   ```bash
   uv run poe infer
   ```
   or for any folder: `uv run python infer.py path/to/data`.
5. Score:
   ```bash
   uv run poe score
   ```

### Without uv (what graders do with the zip)
```bash
pip install -r requirements.txt
python infer.py /path/to/data
```

### Docker
```bash
docker build -t robust-har .
docker run --rm -v /path/to/data:/data:ro -v "$PWD/out":/out robust-har
```
Outputs land in `./out/`.

## Verify it worked
`uv run poe score` prints `"accuracy": 1.0` on the holdout (expected: the shipped model has seen those rows; it checks the contract and timing) and per-sample time ≈ 1 ms. The honest accuracy estimate is leave-one-device-out (`pytest -m dataset`, EXP records).

## Troubleshooting
| Symptom | Cause | Fix |
|---|---|---|
| `training root not found` | dataset missing | step 2 |
| `model bundle not found` | `models/model.pkl` missing | `uv run poe train` |
| `non-numeric sample file names` | a file like `a.csv` in the data folder | remove it (we refuse to guess the order) |
| `py7zr missing` | research extra not installed | `uv sync --extra research` |
| Docker build can't reach PyPI behind a corporate/TLS proxy | container doesn't trust the proxy CA | build with `--network host` and proxy build args; add the CA in a local copy of the build context (don't commit it) |
| `Cannot connect to the Docker daemon` | daemon not running | start Docker Desktop / `sudo systemctl start docker` |
