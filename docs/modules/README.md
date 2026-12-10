# Modules (low-level design)

One folder per module; `README.md` inside is its LLD (template: [_TEMPLATE.md](_TEMPLATE.md)). The LLD describes the module as built on `main`; update it in the same PR as the code (Definition of Done).

| Module | Responsibility | Code | Owner | Status | Tasks |
|---|---|---|---|---|---|
| [data](data/README.md) | Read device folders, sample folders (numeric order), labels; download dataset | `src/robust_har/data/` | Ahmed Moselhi | Implemented | T-003 |
| [preprocessing](preprocessing/README.md) | Per-device standardization, clipping, NaN handling, device discovery | `src/robust_har/preprocessing/` | Yousef Elnaqieb | Implemented | T-005 |
| [features](features/README.md) | ANOVA/MI selection, PCA/LDA reduction | `src/robust_har/features/` | Ahmed Moselhi | Implemented | T-006 |
| [models](models/README.md) | Model zoo, pipeline, CV protocols, tuning, training, bundle, fast predictor | `src/robust_har/models/` | Ahmed Moselhi | Implemented | T-007, T-009 |
| [evaluation](evaluation/README.md) | Metrics, confusion/error analysis, synthetic device shifts, `score` CLI | `src/robust_har/evaluation/` | Mohamed Karamallah | Implemented | T-008 |
| [inference](inference/README.md) | Folder → `results.txt` + `time.txt` (`infer.py`) | `src/robust_har/inference/`, `infer.py` | Mohamed Karamallah | Implemented | T-009 |
| [experiments](experiments/README.md) | E1–E6 runs → JSON, figures, LaTeX tables/macros | `src/robust_har/experiments/` | Yousef Elnaqieb | Implemented | T-004, T-007, T-008 |
| [deploy](deploy/README.md) | Dockerfile, HF Space, submission zip | `Dockerfile`, `app/`, `tools/` | Mohamed Karamallah | Implemented (HF deploy pending) | T-010, T-011, T-013 |
| [report](report/README.md) | LaTeX report wired to generated numbers | `docs/reports/` | all three | Draft | T-012, T-014 |

> **Team 4** (3 members, S007). Each member owns the modules of their oral-exam phases (REQ-G2):
> - **Yousef Mohamed Elessawy Elnaqieb** (1220300): preprocessing & feature engineering, i.e. the offset correction, block fill and gate (preprocessing), plus experiments.
> - **Ahmed Sameh Salah Moselhi** (4230138): problem understanding & model selection, i.e. data, features, models.
> - **Mohamed Ashraf Mohamed Karamallah** (4230167): evaluation & delivery, i.e. evaluation, inference (`infer.py`, timing), deploy (Docker, zip, HF Space).
> - Report, conclusion and discussion: all three. Study path: [notebooks/robust_har_walkthrough_detailed.ipynb](../../notebooks/robust_har_walkthrough_detailed.ipynb) (owner per section) and SG-006.
>
> `HAR_TEAM=4` for `poe package` → `dist/code_4.zip`.

## Dependency direction
`experiments → inference → models → {features, preprocessing, evaluation} → data`. Lower layers never import upper layers; `inference` never imports `experiments` or `evaluation`. Enforced by import-linter contracts in `pyproject.toml`, checked by `tests/test_architecture.py`.
