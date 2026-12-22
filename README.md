# Robust HAR: activity recognition that survives a change of phone

[![CI](https://github.com/3essawyy/robust-har/actions/workflows/ci.yml/badge.svg)](https://github.com/3essawyy/robust-har/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Classifies smartphone inertial data into six activities (walking, upstairs, downstairs, sitting, standing, laying) on **phones never seen during training**.

**[Live demo](https://robust-har-production.up.railway.app)** (sleeps when idle: open it, wait about a minute, reload) · **[Report](docs/Report.pdf)** · **[Design](docs/Design.pdf)** · **[Notebook](notebooks/robust_har_pipeline.ipynb)**

## The problem
The data comes from two "phones": records of the public UCI HAR dataset with a device-specific perturbation applied by the course staff, most importantly a calibration offset on a block of the 561 features. A conventional pipeline (one global scaler and an RBF SVM) trained on one device scores only **18-20 %** on the other. This model reaches about **98 %**.

| Metric | Result |
|---|---|
| Train on one phone, test on the other | **98.53 % / 98.39 %** |
| Held-out validation (20 % of each phone) | **99.24 %** |
| Simulated new phones (offset on a random feature block, mean) | **96.5 %** |
| Time per record | about 2 ms |

## How it works
```mermaid
flowchart TD
    A[Record: 561 features] --> B[Offset corrector]
    B --> C[Feature selection and row-centring]
    C --> D[z-score and out-of-bounds guard]
    D --> E[LightGBM, weight 0.65]
    D --> F[RBF SVM, weight 0.35]
    E --> G[Soft vote: activity label]
    F --> G
```

[Detailed diagram](docs/ws/design/diagrams/r7-pipeline.png)

Every record is classified **on its own**, so one file, one activity or a mix of phones are all handled the same way.

1. A per-sample **offset corrector** compares the record with a clean reference phone and removes a shared offset from the block that carries it.
2. A **lean preprocessor** keeps the stable features, row-centres the block where the training phones differ and drops the noise block.
3. An **out-of-bounds guard** neutralises values outside the training range.
4. A **LightGBM + RBF SVM** soft vote gives the label.

The [report](docs/Report.pdf) explains each decision and the experiments behind it.

<img src="docs/ws/report/figures/confusion.png" alt="Confusion matrix" width="560">

## Run it
```bash
pip install -r requirements.txt          # Python 3.12
python infer.py path/to/records          # folder with 1.csv ... N.csv
```
Each CSV holds one record of 561 features (header row optional). A single CSV with one record per row also works. Two files appear in the current directory:

- `results.txt`: one label per line (0 walking, 1 upstairs, 2 downstairs, 3 sitting, 4 standing, 5 laying);
- `time.txt`: seconds spent on each record.

Options: `--out-dir DIR`, `--model PATH`, `-q`.

With Docker (no network needed at run time):
```bash
docker build -t robust-har .
docker run --rm -v /path/to/records:/data:ro -v "$PWD/out":/out robust-har
```

## Reproduce and develop
Uses [uv](https://docs.astral.sh/uv/). The dataset is **not** included: it is the course's `Student_Release_v2` release (two phones), derived from the public [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

```bash
uv sync --extra research
uv run har-download --archive path/to/Student_Release_v2.zip
uv run poe train          # retrain models/model.pkl
uv run poe experiments    # regenerate the report's tables and figures
uv run poe check          # lint, types, tests (dataset tests skip without data/)
```

## Layout
```
infer.py            command-line entry point
src/robust_har/     config, data, preprocess, model, train, infer, evaluate
models/model.pkl    trained pipeline
app/                Gradio web demo
notebooks/          end-to-end pipeline and detailed walkthrough
docs/               report, design document and their sources
tests/              pytest suite
tools/              report generation and packaging
```

## Team
Course project for Pattern Recognition and Neural Networks, Computer Engineering, Cairo University (2026).

Yousef Mohamed Elessawy Elnaqieb · Ahmed Sameh Salah Moselhi · Mohamed Ashraf Mohamed Karamallah

Released under the [MIT License](LICENSE).
