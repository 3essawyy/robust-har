# Robust Human Activity Recognition under device shift

Course project for **Pattern Recognition and Neural Networks** (Cairo University, Computer Engineering). **Team 4**: Yousef Mohamed Elessawy Elnaqieb, Ahmed Sameh Salah Moselhi, Mohamed Ashraf Mohamed Karamallah.

Classifies smartphone inertial telemetry (561 features per record) into six activities — 0 Walking, 1 Upstairs, 2 Downstairs, 3 Sitting, 4 Standing, 5 Laying — on phones **not seen during training**.

| | Validation (first release's `eval_data`, 3090 files, 2 devices; **to be re-measured on dataset v2**, T-022) |
|---|---|
| Accuracy | **97.3 %** (macro-F1 97.4 %) |
| Time charged per sample (`time.txt`) | 0.49 ms mean (p95 0.62 ms), incl. amortized adaptation |
| Conventional pipeline (global scaler, all features, RBF SVM) | 24.7 % (despite 99.1 % in-domain CV) |

Live demo (bonus): TODO(team) — see [SG-004](docs/SystemGuides/SG-004-hf-space.md).

## How it works (one paragraph)
The training phone (Device_B) and the test phones differ by per-feature calibration offsets and gains. We standardize **each device with its own statistics**, which cancels any per-feature affine distortion. At test time we don't know which file came from which phone, so `infer.py` first **discovers the devices** without labels: it clusters the test set on activity-independent "probe" features (those with the lowest training ANOVA F-score). A train-only ANOVA filter drops ~246 noise-dominated features, and an RBF SVM classifies. The SVM decision is re-implemented in numpy for sub-millisecond per-sample latency. Details: [HLD](docs/architecture/HLD.md) · decisions: [ADRs](docs/decisions/README.md).

## Quick start
Needs [uv](https://docs.astral.sh/uv/) (it installs Python 3.12). Full guide incl. Windows: [SG-001](docs/SystemGuides/SG-001-setup-and-run.md).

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

**Timing rule:** files are read first (disk I/O is untimed, per the brief). The one-off unlabeled adaptation (device clustering + statistics) is timed and its cost is divided equally over all lines. Each line = that sample's preprocessing + prediction time + its share of the adaptation ([ADR-004](docs/decisions/ADR-004-unlabeled-test-time-adaptation.md)).

### Docker
```bash
docker build -t robust-har .
```
```bash
docker run --rm -v /path/to/data:/data:ro -v "$PWD/out":/out robust-har
```
`results.txt` and `time.txt` appear in `./out/`. The image needs no network at run time.

## Dependencies
Runtime (`requirements.txt`, pinned): numpy, pandas, scipy, scikit-learn, joblib. Research extras (`uv sync --extra research`): lightgbm, matplotlib, py7zr. Bonus app: `--extra app` (gradio).

## Reproduce everything
```bash
uv run poe train
```
```bash
uv run poe experiments
```
Rewrites `docs/reports/results/*.json`, `docs/reports/figures/*` and `docs/reports/generated/*.tex`. The report pulls every number from there ([SG-003](docs/SystemGuides/SG-003-reproduce-experiments.md)).

**Notebook walkthrough:** [`notebooks/robust_har_pipeline.ipynb`](notebooks/robust_har_pipeline.ipynb) runs the whole pipeline end to end (data → shift → offset correction → selection → SVM → validation → leave-one-device-out → `infer.py` contract), about 1 minute. Needs `pip install matplotlib jupyter` on top of `requirements.txt`.

## Development
`uv run poe check` runs lint, strict types and tests, like CI. See [SG-002](docs/SystemGuides/SG-002-developer-workflow.md) and [CLAUDE.md](CLAUDE.md).

## Repository layout
```
infer.py               submission entry point
models/model.pkl       trained pipeline (loaded automatically)
src/robust_har/        data · preprocessing · features · models · evaluation · inference · experiments
notebooks/             end-to-end pipeline notebook (deliverable) + detailed team walkthrough
tests/                 pytest suite (synthetic data; dataset tests skip without data/)
app/                   Gradio app for the Hugging Face Space (bonus)
tools/                 submission zip + Space builder
docs/                  requirements, design, decisions, tasks, guides, session logs
docs/reports/          LaTeX report (figures + numbers generated); results/ = experiment JSON
Dockerfile             inference image
```

## Small test folders
`infer.py` adapts per device when the folder is large enough. Groups under 12 records fall back to the training statistics and a logistic-regression fallback model (≈ 88 % per file; [ADR-013](docs/decisions/ADR-013-small-test-set-fallback.md)). The full validation score is unaffected.

## Data
**Data usage statement:** only the TA re-release (`Student_Release_v2`, 2026-11-28: `Device_A` + `Device_B`) is used. 20 % of each device (stratified by class) is held out for tuning and reporting; leave-one-device-out (A ↔ B) is the unseen-device estimate; the shipped model is trained on both devices ([ADR-015](docs/decisions/ADR-015-dataset-v2-and-validation.md)). The first release (and its labelled `eval_data`) is not used.

The dataset is **not** in the repository. Download the TA's `Student_Release_v2` zip and run `uv run har-download --archive <zip>`; it extracts to `data/Student_Release_v2/`. `uv run poe holdout` writes the validation split as a brief-format folder (`data/holdout/data/1.csv…N.csv` + `ground_truth.txt`) for `poe infer` / `poe score`. The shipped model has seen those rows, so that score checks the contract and timing, not accuracy.
