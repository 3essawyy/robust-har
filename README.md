# Robust Human Activity Recognition under device shift

Course project for **Pattern Recognition and Neural Networks** (Cairo University, Computer Engineering). **Team 4**: Yousef Mohamed Elessawy Elnaqieb, Ahmed Sameh Salah Moselhi, Mohamed Ashraf Mohamed Karamallah.

Classifies smartphone inertial telemetry (561 features per record) into six activities — 0 Walking, 1 Upstairs, 2 Downstairs, 3 Sitting, 4 Standing, 5 Laying — on phones **not seen during training**.

Shipped model: **R7** ([ADR-020](docs/decisions/ADR-020-ship-lean-corrector-r7.md), [EXP-011](docs/experiments/EXP-011-lean-head-to-head-r7.md)).

| Metric (dataset v2) | R7 |
|---|---|
| Leave-one-device-out (train on one phone, test on the other) | **98.53 % / 98.39 %** |
| Simulated new phones (offset on a random feature block; mean over all cells) | **96.5 %** |
| Time charged per record (`time.txt`) | about 2 ms (2.4 ms in Docker) |
| Conventional pipeline (one global scaler, no device handling), cross-device | 58-64 % |

Live demo (bonus): TODO(team) — see [SG-004](docs/guides/SG-004-hf-space.md).

## How it works (one paragraph)
Different phones add a calibration offset to blocks of features (Device_A: +12.5 on features 15-135). R7 classifies **each record on its own**, so a test folder of one activity or of mixed phones is handled the same way. For each record: (1) a per-sample **offset corrector** compares it with the clean reference phone, and if many features share one offset, subtracts it from the whole block; (2) a **lean preprocessor** keeps features 0-14 and 266-560, row-centres 15-64 (a constant offset there cancels) and drops the noise block 65-265; (3) after z-scoring with training statistics, any value outside the training range is set to 0 (an **out-of-bounds guard**); (4) a **LightGBM + RBF SVM** soft vote (0.65 / 0.35) gives the label. The lean pipeline was designed by Mohamed Ashraf; R6's corrector in front of it is what made it win every simulated-phone test. Design: [HLD](docs/hld.md) · modules: [LLD](docs/lld/README.md) · decisions: [ADRs](docs/decisions/README.md) · new here: [START-HERE](docs/START-HERE.md).

## Quick start
Needs [uv](https://docs.astral.sh/uv/) (it installs Python 3.12). Full guide incl. Windows: [SG-001](docs/guides/SG-001-setup-and-run.md).

```bash
uv sync --extra research
```
```bash
uv run har-download --archive path/to/Student_Release_v2-....zip
```
```bash
uv run poe holdout
```
```bash
uv run poe infer
```
```bash
uv run poe score
```

### Run inference exactly as the brief specifies
```bash
pip install -r requirements.txt
```
```bash
python infer.py /path/to/data
```
Reads `1.csv … N.csv` in numeric order, loads `models/model.pkl` automatically, and writes `results.txt` (one label 0–5 per line) and `time.txt` (seconds per sample, 3 decimals) to the **current working directory**. Options: `--model PATH`, `--out-dir DIR`, `-q`.

**Timing rule:** files are read first (disk I/O is untimed, per the brief). Any one-off step before the loop (for R7 only a warm-up prediction, a few ms) is timed and divided equally over all lines. Each line = that record's preprocessing + prediction time + its share of the one-off step ([ADR-004](docs/decisions/ADR-004-unlabeled-test-time-adaptation.md)).

### Docker
```bash
docker build -t robust-har .
```
```bash
docker run --rm -v /path/to/data:/data:ro -v "$PWD/out":/out robust-har
```
`results.txt` and `time.txt` appear in `./out/`. The image needs no network at run time.

## Dependencies
Runtime (`requirements.txt`, pinned): numpy, pandas, scipy, scikit-learn, joblib, lightgbm. Research extras (`uv sync --extra research`): matplotlib, py7zr. Model-comparison extra (`--extra assessment`): torch, only to re-run EXP-011's MLP candidates. Bonus app: `--extra app` (gradio).

## Reproduce everything
```bash
uv run poe train
```
```bash
uv run poe experiments
```
Rewrites `docs/reports/results/*.json`, `docs/reports/figures/*` and `docs/reports/generated/*.tex`. The report pulls every number from there ([SG-003](docs/guides/SG-003-reproduce-experiments.md)).

**Notebook walkthrough:** [`notebooks/robust_har_pipeline.ipynb`](notebooks/robust_har_pipeline.ipynb) runs the whole pipeline end to end (data → shift → offset correction → lean preprocessor → LightGBM + SVM → validation → leave-one-device-out → model comparison → `infer.py` contract), about 3-4 minutes. Needs `pip install matplotlib jupyter` on top of `requirements.txt`.

## Development
`uv run poe check` runs lint, strict types and tests, like CI. See [SG-002](docs/guides/SG-002-developer-workflow.md) and [CLAUDE.md](CLAUDE.md).

## Repository layout
```
infer.py               submission entry point
models/model.pkl       trained pipeline (loaded automatically)
src/robust_har/        data · preprocessing · features · models · evaluation · inference · experiments
notebooks/             end-to-end pipeline notebook (deliverable) + detailed team walkthrough
tests/                 pytest suite (synthetic data; dataset tests skip without data/)
app/                   Gradio app for the Hugging Face Space (bonus)
tools/                 submission zip, Space builder, design PDF builder, doc link checker
docs/                  START-HERE, hld.md, lld/, source-of-truth/, decisions, experiments, tasks, sessions, guides, archive
docs/reports/          LaTeX report (figures + numbers generated); results/ = experiment JSON; design/ = HLD + LLD PDF
Dockerfile             inference image
```

## Small test folders
R7 uses no statistics of the test folder, so a folder of one file is classified exactly like a folder of thousands. (R1-R6 adapted per discovered device and needed a fallback model for small groups, [ADR-013](docs/decisions/ADR-013-small-test-set-fallback.md).)

## Data
**Data usage statement:** only the TA re-release (`Student_Release_v2`, 2026-11-28: `Device_A` + `Device_B`) is used. 20 % of each device (stratified by class) is held out for tuning and reporting; leave-one-device-out (A ↔ B) is the unseen-device estimate; the shipped model is trained on both devices ([ADR-015](docs/decisions/ADR-015-dataset-v2-and-validation.md)). The first release (and its labelled `eval_data`) is not used.

The dataset is **not** in the repository. Download the TA's `Student_Release_v2` zip and run `uv run har-download --archive <zip>`; it extracts to `data/Student_Release_v2/`. `uv run poe holdout` writes the validation split as a brief-format folder (`data/holdout/data/1.csv…N.csv` + `ground_truth.txt`) for `poe infer` / `poe score`. The shipped model has seen those rows, so that score checks the contract and timing, not accuracy.
