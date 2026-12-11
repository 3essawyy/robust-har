# Low-level design (one file per module)

How each module is built on `main`, at release **R7**. The system view (pipeline, flows, validation, releases) is the [HLD](../hld.md). Update a module's file in the same PR as its code (Definition of Done). Template: [_TEMPLATE.md](_TEMPLATE.md). Both documents compile into one PDF: `uv run poe design` → `docs/reports/design/design.pdf`.

| Module | Responsibility | Code | Owner | Status |
|---|---|---|---|---|
| [data](data.md) | Read device folders and sample folders (numeric order), labels; split; holdout; download | `src/robust_har/data/`, `config.py` | Ahmed Moselhi | Implemented |
| [preprocessing](preprocessing.md) | Per-sample offset corrector with block fill (R3-R7); per-device standardization and device discovery (R1-R6) | `src/robust_har/preprocessing/` | Yousef Elnaqieb | Implemented |
| [features](features.md) | ANOVA / MI selection, PCA / LDA reduction (HARPipeline only) | `src/robust_har/features/` | Ahmed Moselhi | Implemented |
| [models](models.md) | R7 `LeanEnsemble`; R1-R6 `HARPipeline`; model zoo, CV, release configs, training, bundle, fast predictors | `src/robust_har/models/` | Ahmed Moselhi; Mohamed Karamallah (`lean.py`) | Implemented |
| [evaluation](evaluation.md) | Metrics, simulated shifts and fake phones, `score` CLI | `src/robust_har/evaluation/` | Mohamed Karamallah | Implemented |
| [inference](inference.md) | Folder → `results.txt` + `time.txt` (`infer.py`) | `src/robust_har/inference/`, `infer.py` | Mohamed Karamallah | Implemented |
| [experiments](experiments.md) | Every result, figure and LaTeX table of the report | `src/robust_har/experiments/` | Yousef Elnaqieb | Implemented |
| [deploy](deploy.md) | Dockerfile, HF Space, submission zip | `Dockerfile`, `app/`, `tools/` | Mohamed Karamallah | Implemented (HF deploy pending) |
| [report](report.md) | LaTeX report wired to generated numbers; this design PDF | `docs/reports/` | all three | Draft |

## Team 4
Each member owns the modules of their oral-exam phases ([REQ-G2](../source-of-truth/REQ-requirements.md)):
- **Yousef Mohamed Elessawy Elnaqieb** (1220300): preprocessing and feature engineering (offset correction, block fill, gate), plus experiments.
- **Ahmed Sameh Salah Moselhi** (4230138): problem understanding and model selection (data, features, models).
- **Mohamed Ashraf Mohamed Karamallah** (4230167): evaluation and delivery (evaluation, inference and timing, deploy), and author of the lean pipeline that became R7.
- Report, conclusion and discussion: all three. Study path: [notebooks/robust_har_walkthrough_detailed.ipynb](../../notebooks/robust_har_walkthrough_detailed.ipynb) (owner per section) and [SG-006](../guides/SG-006-oral-exam-study-guide.md).

`HAR_TEAM=4` for `poe package` → `dist/code_4.zip`.

## Dependency direction
`experiments → inference → models → {features, preprocessing, evaluation} → data`. Lower layers never import upper layers; `inference` never imports `experiments`, `evaluation`, `lightgbm` or `matplotlib` directly. Enforced by import-linter contracts in `pyproject.toml`, checked by `tests/test_architecture.py`.
