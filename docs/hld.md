# High-Level Design: Robust HAR

**Status:** v2.0, release **R7** (2026-12-11, S008). Replaces the v1 HLD of the first data release ([archive](archive/architecture/HLD-v1.md)). How each part works inside: [lld/](lld/README.md). Numbers are quoted from the linked experiment records; the source of every number is `docs/reports/results/*.json`.

## 1. Problem
Classify one smartphone record (561 accelerometer and gyroscope features, all in [-1, 1]) into one of six activities: Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing, Laying ([REQ-P1](source-of-truth/REQ-requirements.md)). The hidden test set comes from **phones we never see** ([REQ-P2](source-of-truth/REQ-requirements.md)), and the leaderboard ranks accuracy first, then running time ([REQ-G1](source-of-truth/REQ-requirements.md)).

What the labelled data shows ([EXP-001](experiments/EXP-001-shift-diagnosis.md), [ADR-015](decisions/ADR-015-dataset-v2-and-validation.md)):

| Fact | Consequence for the design |
|---|---|
| Two labelled devices, Device_A (3604 rows) and Device_B (3605), similar class mix | Validation can hide a whole device: leave-one-device-out (LODO) |
| Device_A carries a constant **+12.5 offset on features 15-135** | Device shift = a calibration offset on a contiguous block of features |
| Features **65-265** hold a heavy-noise block in both devices | That block carries little class signal; drop it or let selection drop it |
| Every row is a perturbed public UCI HAR row ([ADR-018](decisions/ADR-018-uci-har-provenance.md)) | The public data is not used: its missing rows are likely the hidden test pool |

## 2. Design goals
1. **Classify each record on its own.** A test folder can be one activity, tiny, or mix phones. Statistics of the folder are unsafe, so R7 uses none.
2. **Remove device offsets before classifying.** A per-sample offset corrector, then features that are insensitive to the rest.
3. **Choose models on unseen-device evidence:** LODO plus simulated phones, with an adoption rule fixed before each run ([ADR-017](decisions/ADR-017-offset-reference-and-fakephones.md)).
4. **Keep the grading contract exact:** `python infer.py <folder>` writes `results.txt` and `time.txt` ([REQ-I1..I4](source-of-truth/REQ-requirements.md)).
5. **Accuracy first, then speed:** never trade accuracy for speed without an ADR. The per-record budget is 5 ms ([ADR-014](decisions/ADR-014-per-sample-offset-correction.md)).

## 3. System context
```mermaid
flowchart LR
  DATA["data/Student_Release_v2<br/>Device_A, Device_B"] --> TRAIN["poe train<br/>models.train"]
  TRAIN --> PKL["models/model.pkl<br/>(committed)"]
  PKL --> INFER["infer.py<br/>(graders)"]
  PKL --> DOCKER["Docker image"]
  PKL --> APP["HF Space app"]
  INFER --> OUT["results.txt<br/>time.txt"]
  DATA --> EXP["poe experiments<br/>experiments.*"]
  EXP --> REP["docs/reports<br/>results, figures, tables"]
```

| Actor / artefact | Role |
|---|---|
| Team | trains, runs experiments, writes the report |
| Graders | run `infer.py` on the hidden `data/` folder; read `results.txt` and `time.txt` |
| `models/model.pkl` | the shipped R7 model, committed ([ADR-008](decisions/ADR-008-model-artifact.md)) |
| `docs/reports/` | every number of the report, generated ([ADR-012](decisions/ADR-012-report-in-latex.md)) |

## 4. The shipped pipeline (R7)
```mermaid
flowchart TB
  X["raw record<br/>561 features"] --> C["Offset corrector<br/>median residual to Device_B,<br/>block fill"]
  C --> P["Lean preprocessor<br/>keep 0-14 + 266-560<br/>row-centre 15-64<br/>drop 65-265"]
  P --> S["z-score<br/>(training stats)"]
  S --> O["OOB guard<br/>out-of-range entries -> 0"]
  O --> L["LightGBM"]
  O --> V["RBF SVM"]
  L --> W["soft vote<br/>0.65 / 0.35"]
  V --> W
  W --> Y["label 0-5"]
```

| Stage | What it does | Why | Code | Decision |
|---|---|---|---|---|
| Offset corrector | finds features whose residual to the reference device exceeds anything seen in training; if at least 5 agree, subtracts their median residual from the whole contiguous block | removes a new phone's calibration offset per record, with no folder statistics | `preprocessing/offset.py` | [ADR-014](decisions/ADR-014-per-sample-offset-correction.md), [ADR-017](decisions/ADR-017-offset-reference-and-fakephones.md), [ADR-019](decisions/ADR-019-block-fill-and-gate.md) |
| Lean preprocessor | keeps 360 features; subtracts the record's own mean on 15-64 | row-centring cancels any constant offset on that block; 65-265 is noise | `models/lean.py` | [ADR-020](decisions/ADR-020-ship-lean-corrector-r7.md) |
| z-score + OOB guard | scales with training statistics, then sets every out-of-range entry to 0 (the training mean) | a value no phone produces in training becomes "no information" instead of a wrong vote | `models/lean.py` | [ADR-020](decisions/ADR-020-ship-lean-corrector-r7.md) |
| LightGBM + RBF SVM soft vote | averages class probabilities, weights 0.65 / 0.35 | LightGBM lifts LODO; the SVM adds a smooth boundary; the MLP got weight 0 when tuned | `models/lean.py` | [EXP-011](experiments/EXP-011-lean-head-to-head-r7.md) |

The same object serves training (`fit`), experiments (`predict`) and grading (`adapt` once per folder, `predict_one` per record). R7's `adapt` computes nothing, so the timed cost per line is the record's own.

**Headline (EXP-011):** LODO 98.53 / 98.39 % (R6: 97.72 / 97.70); simulated phones, mean over all shifted cells 96.5 % (R6: 88.0); 2.3 ms per record (R6: 1.3).

## 5. Grading flow and timing
```mermaid
sequenceDiagram
  participant G as Grader
  participant I as infer.py
  participant M as model.pkl
  G->>I: python infer.py data/
  I->>I: list 1.csv..N.csv in numeric order, read all (untimed)
  I->>M: load bundle
  I->>M: adapt(X) once + warm-up (timed, shared over N lines)
  loop each record i
    I->>M: predict_one(x_i) (timed)
  end
  I->>G: results.txt (label per line), time.txt (seconds, 3 decimals)
```
Each `time.txt` line is the record's own time plus an equal share of the one-off step, so no cost is hidden ([ADR-004](decisions/ADR-004-unlabeled-test-time-adaptation.md)). An unreadable file becomes an all-NaN record, so line *i* always matches `i.csv`.

## 6. Modules and dependencies
```mermaid
flowchart TB
  E["experiments"] --> I["inference"]
  I --> M["models"]
  M --> F["features"]
  M --> P["preprocessing"]
  M --> EV["evaluation"]
  F --> D["data"]
  P --> D
  EV --> D
```
Upper layers may import lower ones, never the reverse; `inference` never imports `experiments`, `evaluation` or plotting. Both rules are import-linter contracts in `pyproject.toml`, checked by `tests/test_architecture.py`.

| Module | Responsibility | Owner | LLD |
|---|---|---|---|
| data | read device folders and sample folders in numeric order; split; holdout | Ahmed | [data](lld/data.md) |
| preprocessing | offset corrector (R3-R7); per-device standardization and device discovery (R1-R6) | Yousef | [preprocessing](lld/preprocessing.md) |
| features | ANOVA selection, reduction (R1-R6) | Ahmed | [features](lld/features.md) |
| models | R7 `LeanEnsemble`, R1-R6 `HARPipeline`, release configs, training, bundle | Ahmed, Mohamed | [models](lld/models.md) |
| evaluation | metrics, simulated phones and shifts, scorer | Mohamed | [evaluation](lld/evaluation.md) |
| inference | the `infer.py` contract and timing | Mohamed | [inference](lld/inference.md) |
| experiments | every number, table and figure of the report | Yousef | [experiments](lld/experiments.md) |
| deploy | Docker, HF Space, submission zip | Mohamed | [deploy](lld/deploy.md) |
| report | LaTeX report wired to generated numbers | all | [report](lld/report.md) |

## 7. Validation strategy
| Evidence | What it estimates | Where |
|---|---|---|
| 20 % stratified split per device | in-domain accuracy and error analysis | [ADR-015](decisions/ADR-015-dataset-v2-and-validation.md) |
| **Leave-one-device-out** (2 folds) | accuracy on a real unseen phone; the headline number | [ADR-015](decisions/ADR-015-dataset-v2-and-validation.md) |
| **Fake phones**: Device_B validation rows with one constant offset on one random contiguous block; tiny, small and big offsets; 6 folder shapes (natural, one activity, sit+stand, small folders...) | robustness to phones unlike Device_A, and to skewed folders | [ADR-017](decisions/ADR-017-offset-reference-and-fakephones.md), [EXP-009](experiments/EXP-009-v2-baseline-fakephones.md), [EXP-011](experiments/EXP-011-lean-head-to-head-r7.md) |
| Hand-made attacks (noise, gain, scattered offsets) on clean rows | known weak spots | [EXP-011](experiments/EXP-011-lean-head-to-head-r7.md) |
| `infer.py` on `data/holdout` | contract check only (the shipped model has seen these rows) | [TC-009](source-of-truth/acceptance-test-definitions.md) |

Held-out rows never fit the model that scores them; the hidden test set is never used for tuning.

## 8. Releases and fallback
| Release | Family | Front end | Classifier | LODO mean |
|---|---|---|---|---|
| R1-R2 | HARPipeline | per-device z-score + device discovery | ANOVA + RBF SVM | (dataset v1) |
| R3-R5 | HARPipeline | per-sample offset corrector + gate | ANOVA + RBF SVM | 97.68 % (R4-R5) |
| R6 | HARPipeline | corrector with block fill, gate 0.15 | ANOVA + RBF SVM | 97.71 % |
| **R7** | LeanEnsemble | corrector with block fill + lean preprocessor | LightGBM + RBF SVM | **98.46 %** |

Every release is a named config in `src/robust_har/models/final.py` and a git tag. Fallback to R6: set `SHIPPED_CONFIG = R6_CONFIG` and run `uv run poe train`, or check out tag `r6`. Full history: [releases](source-of-truth/releases.md).

## 9. Deployment artefacts
| Artefact | Built by | Contract |
|---|---|---|
| `code_4.zip` | `HAR_TEAM=4 uv run poe package` | readme, requirements, `infer.py`, `models/model.pkl`, source, Dockerfile, docs, deliverable notebook ([REQ-S2](source-of-truth/REQ-requirements.md)) |
| Docker image | `docker build -t robust-har .` | runs `infer.py` offline on a mounted folder ([ADR-009](decisions/ADR-009-docker-image.md)) |
| HF Space (bonus) | `tools/build_space.py` | upload CSVs, get predictions ([ADR-010](decisions/ADR-010-hf-space.md), pending) |

## 10. Key decisions in force
[ADR-004](decisions/ADR-004-unlabeled-test-time-adaptation.md) timing and label-free adaptation · [ADR-008](decisions/ADR-008-model-artifact.md) committed pickle · [ADR-012](decisions/ADR-012-report-in-latex.md) generated report numbers · [ADR-014](decisions/ADR-014-per-sample-offset-correction.md) per-sample correction · [ADR-015](decisions/ADR-015-dataset-v2-and-validation.md) dataset v2 and LODO · [ADR-017](decisions/ADR-017-offset-reference-and-fakephones.md) Device_B reference, fake phones · [ADR-018](decisions/ADR-018-uci-har-provenance.md) no public data · [ADR-019](decisions/ADR-019-block-fill-and-gate.md) block fill · [ADR-020](decisions/ADR-020-ship-lean-corrector-r7.md) R7. Full list with validity: [decisions](decisions/README.md).

## 11. Limitations and risks
| Risk | Status |
|---|---|
| Tiny offsets (below the OOB guard and the corrector's envelope) | R7's weak spot: 91 % on one tiny attack vs R6 97 % ([EXP-011](experiments/EXP-011-lean-head-to-head-r7.md)) |
| Hard-coded blocks (15-64, 65-265) come from looking at both devices | LODO flatters R7 slightly; fake phones with random blocks are the check |
| Sitting vs Standing | most remaining errors; a second-stage model was rejected ([EXP-010](experiments/EXP-010-levers-and-block-fill.md)) |
| R7 selection rule amended after the results were seen | disclosed as post hoc ([EXP-011](experiments/EXP-011-lean-head-to-head-r7.md) section 5) |
| Gain (scale) distortions and drifting offsets | not modelled explicitly; covered only by attacks |
