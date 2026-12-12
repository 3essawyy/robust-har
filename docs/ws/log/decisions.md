# Decisions (ADR log)

Internal log; the design and report documents state their reasoning in full and do not cite these IDs. An accepted ADR is never rewritten: to change a decision add a new one and mark the old `Superseded by ADR-NNN`. **Valid for R7?** says whether a decision still governs the shipped model: read only the Yes and Partly rows to learn the current design.

| ID | Title | Status | Valid for R7? | Date |
|---|---|---|---|---|
| [ADR-001](decisions.md#adr-001) | Team workflow and documentation structure (mirrors GATP) | Accepted | Partly: docs layout replaced by ADR-021 | 2026-11-04 |
| [ADR-002](decisions.md#adr-002) | Tech stack and tooling (Python 3.12, uv, CPU-only, scikit-learn) | Accepted | Yes (LightGBM added at runtime by ADR-020) | 2026-11-04 |
| [ADR-003](decisions.md#adr-003) | Data usage: train on Device_* only; validation labels for selection only; Device_A missing | Superseded by ADR-015 | No: superseded by ADR-015 | 2026-11-04 |
| [ADR-004](decisions.md#adr-004) | Unlabeled test-time adaptation (per-device standardization + device discovery); amortized timing | Accepted | Partly: timing rule yes; batch adaptation R1-R6 only | 2026-11-04 |
| [ADR-005](decisions.md#adr-005) | Validation protocol: in-domain CV, simulated-shift CV, validation | Superseded by ADR-015 | No: superseded by ADR-015 | 2026-11-04 |
| [ADR-006](decisions.md#adr-006) | Feature selection: train-only ANOVA F filter | Accepted | R1-R6 only (R7 uses fixed blocks) | 2026-11-04 |
| [ADR-007](decisions.md#adr-007) | Final model: RBF SVM on per-device-standardized, ANOVA-selected features | Accepted | R1-R6 only (R7 model: ADR-020) | 2026-11-04 |
| [ADR-008](decisions.md#adr-008) | Model artifact: committed pickle bundle | Accepted | Yes | 2026-11-04 |
| [ADR-009](decisions.md#adr-009) | Docker image for inference | Accepted | Yes | 2026-11-04 |
| [ADR-010](decisions.md#adr-010) | Bonus: Hugging Face Space, deployed by a team member | Accepted | Yes | 2026-11-04 |
| [ADR-011](decisions.md#adr-011) | Git flow in cloud sessions | Accepted | Yes | 2026-11-04 |
| [ADR-012](decisions.md#adr-012) | Report in LaTeX, numbers generated | Accepted | Yes | 2026-11-04 |
| [ADR-013](decisions.md#adr-013) | Small test sets: lower split/stats minimums + logistic-regression fallback | Accepted | R1-R6 only | 2026-11-05 |
| [ADR-014](decisions.md#adr-014) | Per-sample offset correction by default; batch adaptation only behind a gate | Accepted | Yes (corrector kept in R7) | 2026-11-16 |
| [ADR-015](decisions.md#adr-015) | Dataset v2 (TA re-release) only; per-device 20 % split + leave-one-device-out; ship on A+B | Accepted | Yes | 2026-11-28 |
| [ADR-016](decisions.md#adr-016) | Repository layout follows ARCHP (docs/reports, tools/) | Accepted | Partly: docs layout replaced by ADR-021 | 2026-11-28 |
| [ADR-017](decisions.md#adr-017) | Clean device (Device_B) as offset-correction reference; LODO + fake phones as selection criterion | Accepted | Yes | 2026-12-08 |
| [ADR-018](decisions.md#adr-018) | Training data verified as public UCI HAR rows; public dataset unused until the TA approves | Accepted | Yes | 2026-12-09 |
| [ADR-019](decisions.md#adr-019) | Contiguous block fill (density ≥ 0.5) and gate 0.15: R6 | Accepted | Yes (block fill kept in R7; gate R6 only) | 2026-12-10 |
| [ADR-020](decisions.md#adr-020) | Ship the lean single-sample pipeline (LightGBM + SVM) behind R6's offset corrector: R7; LightGBM becomes a runtime dependency | Proposed (PR open) | Pending: valid once PR #17 merges | 2026-12-11 |
| [ADR-021](decisions.md#adr-021) | Centralized docs: START-HERE, one HLD, LLD per module, source-of-truth, archive | Superseded by ADR-022 | No | 2026-12-11 |
| [ADR-022](decisions.md#adr-022) | Docs restructure: `docs/` = two PDFs + given source of truth + `ws/` workspace; one log file per kind; HLD/LLD as LaTeX; deliverables never cite internal IDs | Accepted (user, S009) | Yes | 2026-12-11 |

## Open decisions
| Topic | Decide when |
|---|---|
| Second-order alignment (CORAL) or pseudo-label class-balanced stats | only if a new device shows prior/covariance shift |


<a id="adr-001"></a>

## ADR-001: Team workflow and documentation structure (mirrors GATP)

- **Status:** Accepted
- **Date:** 2026-11-04
- **Session:** S001
- **Related:** REQ-G2, REQ-G4, all tasks

### Context
Four team members must each be able to defend *every* phase in the oral discussion (REQ-G2), while Claude writes most of the code. The team already uses a docs system in the GATP repository and asked for the same hierarchy here, "plus anything needed".

### Decision
- Same structure and ID conventions as GATP: `CLAUDE.md` + `docs/{architecture, modules, decisions, tasks, implementationPlans, TCs, SystemGuides, RefrenceDocs, sessions}` with a `README.md` index in each and templates.
- **Added for ML work:** `docs/experiments/` (`EXP-NNN` records: question → setup → result → decision), and `docs/reports/` (LaTeX, numbers generated from experiment outputs).
- Modules are the pipeline stages: data, preprocessing, features, models, evaluation, inference, experiments, deploy, report (9 — same count as GATP).
- Every task has an **Explain it** section (what, why, how, likely examiner questions).
- Claude plans, implements, tests and self-merges PRs (no human review). User rule (S001): **test every step on real data and let results steer the next step.**

### Alternatives considered
| Option | Why not |
|---|---|
| README only | Doesn't prepare four people for an oral exam on every phase |
| Notebook-driven project | Hard to test, review and reproduce; numbers drift from the report |

### Consequences
- Doc upkeep is part of the Definition of Done.
- Report numbers are generated (`docs/reports/generated/*.tex`), so they can't go stale silently.

---


<a id="adr-002"></a>

## ADR-002: Tech stack and tooling

- **Status:** Accepted
- **Date:** 2026-11-04
- **Session:** S001
- **Related:** REQ-S2, REQ-S4, REQ-G1, REQ-G3, T-002

### Context
The brief recommends Python (scikit-learn, XGBoost, PyTorch, NumPy, pandas). Ranking = accuracy first, then running time; the grading machine is unknown, so assume CPU-only. Deliverables need `requirements.txt` and a Dockerfile.

### Decision
| Concern | Choice |
|---|---|
| Language | Python **3.12** (`.python-version`; `requires-python >=3.12,<3.14`) |
| Env / lock | **uv** (`uv.lock`); `requirements.txt` is **exported** from the lock (`uv run poe requirements`), CI fails if stale |
| Runtime deps | numpy, pandas, scipy, scikit-learn, joblib only (what `infer.py` needs) |
| Research extras | `lightgbm`, `matplotlib`, `py7zr` (`uv sync --extra research`); Gradio under `--extra app` |
| Compute | **CPU only**; no deep-learning framework in the runtime image |
| Quality gates | ruff (lint+format), mypy `--strict`, pytest, import-linter contracts; `uv run poe check` = CI |
| Task runner | poethepoet (`uv run poe <task>`), works on Windows/macOS/Linux |
| CI | GitHub Actions: checks job + Docker build-and-run job |
| Layout | single package `src/robust_har/` with one sub-package per module; `infer.py` at repo root (brief) |

### Alternatives considered
| Option | Why not |
|---|---|
| PyTorch MLP / 1D-CNN as main model | Features are already hand-crafted aggregates; small MLP scored below the RBF SVM in E2 and costs a 700 MB+ dependency; kept as a scikit-learn MLP baseline |
| XGBoost | LightGBM covers gradient boosting; both lose to linear/kernel models under shift (E2) |
| pip + hand-written requirements.txt | Unpinned transitive deps → "works on my machine" in the Docker build |

### Consequences
- The Docker image installs exactly the pinned runtime set.
- Adding a runtime dependency = `uv add` + `uv run poe requirements` + commit both.

---


<a id="adr-003"></a>

## ADR-003: Data usage policy (training, validation, missing Device_A)

- **Status:** Superseded by [ADR-015](decisions.md#adr-015) (2026-11-28: TA re-release, old data retired)
- **Date:** 2026-11-04
- **Session:** S001
- **Related:** REQ-D1…D3, REQ-G5, T-003, T-004

### Context
Observed in the released archive (not assumed):
- `student_realease/Device_A/` is **empty**; `Device_B/train_data.csv` has 3604 labelled records.
- `eval_data/data/1.csv … 3090.csv` comes **with labels** (`eval_data/ground_truth.txt`). Its folder is named `data`, like the hidden test folder.
- Files 1–1545 look like Device_B's calibration; files 1546–3090 have a ≈ −10 offset on features 0–250 (a second device).

The brief calls for a "validation set: reserved split for local cross-validation and hyperparameter tuning". Training on the eval labels could be seen as leakage if the hidden test overlaps them.

### Decision (user, S001)
1. **Train on `Device_*` folders only.** The pipeline handles any number of device folders; empty ones are skipped with a warning.
2. **Validation labels are used for model selection and tuning only** — never fitted on. Every report table states this, and simulated-shift CV (ADR-005) is reported alongside as a selection-free estimate.
3. **Device_A missing:** proceed as single-source domain generalization; log an open item for the team to ask course staff. If Device_A data appears, re-run `poe train` + `poe experiments` (no code change; leave-one-device-out CV becomes possible).
4. **The dataset is never committed** (`data/` gitignored). `uv run poe data` downloads it from the brief's link.

### Alternatives considered
| Option | Why not |
|---|---|
| Also train on eval labels | Highest score if hidden test = eval, but an academic-integrity risk (REQ-G5) and no robustness gain for genuinely new devices |
| Strict holdout (never look at eval labels until the end) | We would tune blind to the real shift; the brief explicitly offers a validation set for tuning |
| Wait for staff about Device_A | Blocks all work; the design does not depend on the answer |

### Consequences
- Validation accuracy is mildly optimistic (selection bias) — stated in the report.
- Open item for the team: ask staff (a) whether Device_A data is coming, (b) whether the hidden test overlaps `eval_data`.

---


<a id="adr-004"></a>

## ADR-004: Unlabeled test-time adaptation (per-device standardization) and honest timing

- **Status:** Accepted (minimum sizes amended by [ADR-013](decisions.md#adr-013))
- **Date:** 2026-11-04
- **Session:** S001 (policy), S002 (method)
- **Related:** REQ-M1, REQ-M5…M7, REQ-I3, T-005, T-009, EXP-001, EXP-003

### Context
A Device_B-trained pipeline with a global scaler scores ≈ 55–65 % on validation (EXP-002) although the same models reach ≈ 96 % in-domain. Diagnosis (EXP-001): per-feature offsets (≈ ±10 on features 0–250) and gains differ between devices — an affine distortion per feature. A scaler fitted on the source device cannot undo a target device's offset. Each test file is one record, but `infer.py` receives the whole folder.

### Decision
1. **Policy (user, S001):** `infer.py` may use the **unlabeled** features of the whole test folder (transductive adaptation). No labels, no information beyond the files given.
2. **Method:** standardize each *device* with its own statistics (mean/std on the selected features), both at training (per device folder) and at test time (per *discovered* device). Clip standardized values to ±3 (outlier control; value tuned in E4, ADR-007).
3. **Device discovery:** k-means (k = 1…4) on a 2-D PCA of **probe features** — the 25 % of features with the lowest training ANOVA F-score, i.e. activity-independent — robust-z-scored with training stats. Accept a split only if silhouette ≥ 0.8 **and** every cluster ≥ max(30, 5 % of N). Otherwise one device. Tiny clusters (< 30) fall back to training reference statistics.
4. **Timing (user, S001):** the one-off adaptation (clustering + statistics + one warm-up prediction) is timed and **amortized**: each `time.txt` line = that sample's own preprocess+predict time + adaptation time / N. Disk I/O stays untimed, as the brief specifies.

### Alternatives considered
| Option | Why not |
|---|---|
| Per-sample only (pure domain generalization) | One record can't reveal its device's offset; ceiling ≈ 65 % with any model (EXP-002) |
| Cluster on all features | Splits by activity (static vs dynamic are well separated), which per-cluster standardization would erase |
| Hard-code "files 1–1545 / 1546–3090" | Overfits the validation layout; the hidden test may mix devices differently |
| CORAL / covariance alignment | More parameters, unstable with few samples per device; first-order alignment already reaches ≈ 96–97 % — future work |
| Exclude adaptation from `time.txt` | Smaller numbers, but hides compute the pipeline needs — could be seen as gaming the timer |
| Add adaptation time to line 1 only | Honest but produces one outlier line; amortization states the same total |

### Consequences
- Accuracy ≈ 97.3 % validation vs ≈ 55 % without (EXP-003, ADR-007).
- Per-device statistics are sensitive to outlier *records* (they contaminate mean/std): handled by clipping at ±3 (tuned in E4); robust median/IQR statistics are the fallback option if a device shows many outliers (EXP-005).
- Assumes similar class mixes per device; documented as a limitation.
- Behaviour with < 60 test files: one device, possibly reference stats → reduced accuracy on a shifted phone (documented in the report and the HF app).

---


<a id="adr-005"></a>

## ADR-005: Validation protocol (three estimates side by side)

- **Status:** Superseded by [ADR-015](decisions.md#adr-015) (2026-11-28: TA re-release, old data retired)
- **Date:** 2026-11-04
- **Session:** S002
- **Related:** REQ-M3, REQ-M4, REQ-D2, T-007, T-008

### Context
Only one labelled training device exists; there are no subject IDs, so subject-wise CV is impossible. In-domain CV says nothing about device shift, and the validation set is also used for selection (ADR-003).

### Decision
Every candidate is scored three ways (`robust_har.models.cv`):
1. **In-domain CV** — stratified 5-fold on Device_B (upper bound).
2. **Simulated-shift CV** — same folds; each held-out fold is turned into a synthetic new phone (`robust_har.evaluation.shift`: offsets 3σ on 50 % of features, log-gain σ = 0.2, per-record noise 0.1σ, 1 % outlier records) before prediction. No validation labels involved.
3. **Validation** — released eval_data, overall and per discovered device.

Model/hyperparameter selection rule: highest validation accuracy; ties within 0.2 pp → higher simulated-shift CV → simpler model.

### Alternatives considered
| Option | Why not |
|---|---|
| In-domain CV only | Picked the wrong preprocessing in early tests (selection hurts in-domain CV but wins under shift) |
| Validation only | Single dataset → selection bias; no robustness evidence beyond the two validation devices |
| Leave-one-device-out | Needs ≥ 2 labelled devices (Device_A empty) — enabled automatically if it arrives |

### Consequences
- Reports show all three numbers; disagreements are discussed.
- **Known blind spot (EXP-003):** simulated-shift CV rates the pipeline *without* feature selection at 98.2 % while validation gives 30.1 % — the synthetic phone (offsets, gains, noise) doesn't reproduce why the noise block fails to transfer. It is evidence about calibration robustness only; feature decisions rely on EXP-001 and validation.

---


<a id="adr-006"></a>

## ADR-006: Feature selection — train-only ANOVA F filter

- **Status:** Accepted
- **Date:** 2026-11-04
- **Session:** S002
- **Related:** REQ-M2, REQ-M6, T-006, EXP-001, EXP-003, EXP-004

### Context
EXP-001: features ≈ 40–239 have median training F-score ≈ 3–9 (others ≈ 300–1300) and kNN on those blocks is at chance **even within Device_B** (kurtosis is identical across the block — injected heavy noise). With them, kernel/distance models collapse under shift (RBF SVM 30.1 % with per-device scaling, EXP-003), while linear models survive (≈ 93 % in S001 exploration).

### Decision
- After per-device standardization and clipping, keep features with **ANOVA F > 100** computed on the training data only (315 of 561 on the released data; threshold tuned in EXP-004, plateau 25–400). Remove near-constant features.
- Threshold tuned jointly with C on validation (EXP-004); the surface is flat over 25–400, so the choice is not fragile.
- Dimensionality reduction (PCA, LDA projection) and mutual-information selection are implemented and compared (EXP-003) but not shipped.
- **Caveat found in EXP-003:** simulated-shift CV does *not* detect the noise-block failure (98.2 % without selection vs 30.1 % on validation) — the choice to select rests on validation evidence and EXP-001's train-only kNN/F diagnosis, not on the synthetic proxy.

### Alternatives considered
| Option | Why not |
|---|---|
| Keep all features | In-domain CV is higher (≈ 98 %) but transfer collapses for RBF/kNN models |
| Hard-code "drop 40–239" | Not principled; the F filter finds the same block automatically and keeps the informative ones inside it (e.g. gravity means 40–44) |
| Select by marginal shift (KS train vs test) | Tested in S002 exploration: removes informative frequency features, worse accuracy |
| Mutual information top-315 | **81.0 %** validation vs 97.3 % (EXP-003): MI also scores the noisy block well (non-linear dependence survives the noise) — 32 of its 315 picks are noise-block features that ANOVA drops |
| PCA (95 % variance) after selection | 95.6 % vs 97.3 % (EXP-003): discards low-variance discriminative directions |
| LDA projection (5-D) | 95.9 % on validation but 58.2 % under simulated shift (EXP-003) |

### Consequences
- 40 % fewer features → faster per-sample inference.
- If a new dataset has no noisy block, the filter keeps almost everything (safe default).

---


<a id="adr-007"></a>

## ADR-007: Final model — RBF SVM (C = 100, γ = scale) on ANOVA-selected (F > 100), per-device-standardized, ±3-clipped features

- **Status:** Accepted
- **Date:** 2026-11-04
- **Session:** S002
- **Related:** REQ-M3, REQ-G1, T-007, EXP-002, EXP-003, EXP-004; config in `src/robust_har/models/final.py`

### Context
- **EXP-002:** with identical preprocessing and default hyperparameters, the RBF SVM is the best family on validation (96.7 %), simulated-shift CV and in-domain CV, at ≈ 0.5 ms/sample.
- **EXP-004:** C × F-threshold grid, γ sweep, then clip × scaling sweep, with the ADR-005 rule: highest validation; ties within 0.2 pp go to the higher simulated-shift CV, then the simpler model. The final config is a fixed point (re-running the grid at clip ±3 re-selects C = 100, F > 100).

### Decision
```python
PipelineConfig(scaling="zscore", clip=3.0, adapt=True,
               selection=SelectionConfig("anova", threshold=100.0),
               model="svc_rbf", model_params={"C": 100.0, "gamma": "scale"})
```
- **Grid result:** the best validation cell is C = 30, F > 50 (97.12 %). C = 100, F > 100 (97.06 %) lies within 0.2 pp and has a higher simulated-shift CV (95.53 % vs 95.14 %), so the rule selects it.
- **γ:** the default `scale` multiplier is the peak of the sweep (×0.25…×4: 96.6, 96.8, **97.1**, 96.1, 93.5 %).
- **Clipping (amendment, same session):** E5 showed the adapted pipeline is *more* fragile than a global scaler to outlier records (they contaminate per-device mean/std: 76.6 % vs 83.8 % at 20 % outliers). A clip × scaling sweep at C = 100, F > 100 (now part of E4): z-score ±2 97.38 %, **±3 97.31 % (best sim.-shift CV 96.20 %)**, ±4/±5 97.25 %, ±8 97.06 %; robust median/IQR scaling 96.6–96.8 % at every clip. Rule → **z-score, clip ±3**. Outlier robustness at 20 % outliers: 76.6 % → 85.3 % (the global scaler still holds 95.4 % there — EXP-005 limitation).
- **Size:** 315 features; model file 2.75 MB; ≈ 0.49 ms charged per sample; **97.31 %** validation through `infer.py` (macro-F1 97.42 %).

### Alternatives considered
| Option | Why not |
|---|---|
| C = 10, F > 50, clip ±8 (pre-tuning default) | 96.7 % vs 97.3 %; same speed |
| Robust (median/IQR) scaling | more outlier-robust (91 % at 20 % outliers) but 0.5–0.8 pp lower on validation at every clip |
| C = 30, F > 50 (single best validation cell) | +0.06 pp is within noise (about 2 files); lower simulated-shift CV |
| Vote ensemble (RBF + linear SVM + LR) | 96.4 % at 3× latency (EXP-002) |
| LightGBM / MLP | 96.1 / 94.2 % at default hyperparameters; LightGBM ≈ 3× slower per sample |
| Logistic regression | 96.2 %, similar speed; kept as the documented runner-up (more interpretable) |

### Consequences
- The grid is a broad plateau (95–97 % for F ∈ [25, 400], C ≥ 3), so the choice is not fragile. The +0.6 pp over the default is ≈ 19 validation files — of the order of the selection bias; stated in the report.
- C/F were tuned at clip ±8, then clip was tuned at the chosen C/F (coordinate-wise, not a joint grid).
- Any change to `final.py` requires `poe train`, `poe experiments` and an update to this ADR.

---


<a id="adr-008"></a>

## ADR-008: Model artifact — committed pickle bundle

- **Status:** Accepted
- **Date:** 2026-11-04
- **Session:** S001
- **Related:** REQ-S3, T-009

### Decision
- `models/model.pkl` is a pickle of `{"format": 1, "pipeline": HARPipeline, "meta": {...versions, config, n_train...}}`, written by `uv run poe train`, **committed to git** while it stays small (≈ 3.4 MB; switch to a GitHub release asset above ~20 MB).
- `infer.py` loads it from a path relative to its own location, so it works from any working directory.
- The fast single-row predictor is **not** pickled (rebuilt lazily), keeping the file small.
- The Docker build loads the bundle once, failing the build on version drift.

### Alternatives considered
| Option | Why not |
|---|---|
| Git LFS | Extra setup for every member and for graders |
| Release asset only | The zip/Docker must contain the model anyway; extra download step |
| ONNX / skops | Safer than pickle, but the brief prefers .pkl and we only load our own files |

### Consequences
- Retraining changes a binary in git: always retrain via `poe train`, then `poe experiments --only final`, and commit both.
- Pickle is version-sensitive: scikit-learn is pinned in `requirements.txt` and recorded in the bundle metadata.

---


<a id="adr-009"></a>

## ADR-009: Docker image for inference

- **Status:** Accepted
- **Date:** 2026-11-04
- **Session:** S002
- **Related:** REQ-S4, T-010, TC-010

### Decision
- `python:3.12-slim`, `pip install -r requirements.txt` (pinned), copy only `infer.py`, `src/` (without experiments) and `models/model.pkl` (`.dockerignore` allow-list).
- Single-threaded BLAS (`OMP_NUM_THREADS=1` etc.): per-sample work is tiny and thread start-up only adds latency/jitter.
- Non-root user; working directory `/out` (results land there); `ENTRYPOINT python /app/infer.py`, default argument `/data`.
- The build fails if the model bundle can't be loaded.
- Usage: `docker run --rm -v <data>:/data:ro -v "$PWD/out":/out robust-har`. Verified with `--network none`.

### Alternatives considered
| Option | Why not |
|---|---|
| Install via uv inside the image | One more tool in the image; pip + exported pins is what staff expect |
| Full repo in the image | Larger, includes research deps |
| Multi-stage/distroless | Marginal gain for ~650 MB image; harder to debug for staff |

---


<a id="adr-010"></a>

## ADR-010: Bonus — Hugging Face Space (Gradio), deployed by a team member

- **Status:** Accepted
- **Date:** 2026-11-04
- **Session:** S001
- **Related:** REQ-S5, T-011, SG-004

### Decision
- `app/app.py`: Gradio UI — upload CSVs, get predictions with the same pipeline (batch adaptation when ≥ 60 files).
- `tools/build_space.py` assembles `dist/hf_space/` (app, `robust_har` package, model, pinned requirements, Space README front-matter).
- Claude cannot hold Hugging Face credentials, so a team member creates the Space and pushes the folder (SG-004); the link then goes into README and report.

### Consequences
- No HF token ever enters the repo.

### Amendment (2026-12-12)
- Hosted on **Railway** instead: Hugging Face now requires a paid plan to create a Gradio Space. REQ-S5 only recommends HF.
- Claude deployed at the user's request, reading a Railway token from a local environment variable; no token is in the repo.
- The bundle builder is `tools/tasks.py space` (not `build_space.py`); it now also copies `app/Dockerfile.railway`.
- Gradio 6.33.0: 5.x requires `pandas<3`, which conflicts with the pins.
- The shipped model classifies each record on its own; the "batch adaptation" note above applies to R1-R6 only.
- Single-file uploads use training reference statistics (no adaptation) — stated in the UI.

---


<a id="adr-011"></a>

## ADR-011: Git flow in cloud sessions

- **Status:** Accepted
- **Date:** 2026-11-04
- **Session:** S001
- **Related:** CLAUDE.md

### Context
Cloud sessions must push to a designated `claude/*` branch. The repository started empty (no `main`).

### Decision
- Bootstrap `main` with an initial commit, then deliver work as PRs from the designated branch, squash-merged by Claude; after each merge the branch is reset onto the new `main`.
- A PR may close several tasks of one milestone; the squash title lists them (`T-003..T-008: …`).
- Local (non-cloud) work keeps GATP's `<type>/T-NNN-slug` branches.
- Tag `submission` on `main` when the zip is handed in.

---


<a id="adr-012"></a>

## ADR-012: Report written in LaTeX in the repo, numbers generated

- **Status:** Accepted
- **Date:** 2026-11-04
- **Session:** S001
- **Related:** REQ-S1, T-012

### Decision
- `docs/reports/main.tex` + `docs/reports/sections/*.tex` + `docs/reports/refs.bib`, IEEE-conference-style placeholder layout until the team supplies the course Overleaf template (then only the preamble changes).
- All results enter via `docs/reports/generated/macros.tex` and generated tables/figures from `uv run poe experiments` — no hand-typed numbers.
- Team-specific parts (names, team number, workload table) are marked `TODO(team)`.
- Build: Overleaf (upload the `docs/reports/` folder) or `latexmk -pdf main.tex` locally.

---


<a id="adr-013"></a>

## ADR-013: Small test sets — lower split/statistics minimums (5 / 12) + logistic-regression fallback

- **Status:** Accepted
- **Date:** 2026-11-05
- **Session:** S003
- **Related:** REQ-I1, REQ-G1, T-015, EXP-007; amends ADR-004 (minimum sizes)

### Context
Adaptation (ADR-004) needs a batch. Under the S002 settings:
- a device split needed ≥ 30 records per cluster;
- a device's own statistics needed ≥ 30 records;
- smaller groups fell back to the **training** statistics with the main RBF SVM, which scores only **75.9 %** per file on the validation devices.

Measured on random validation subsets (EXP-007):
- **mixed-device folders of 30–60 files:** 81–83 %, because they could not be split and one set of statistics was computed over two phones;
- **folders under 30 files:** 69–77 %.

The hidden-test size is unknown (staff question).

### Decision
1. Clusters may be as small as **5 records** (`ClusterConfig.min_size = 5`). The **5 % of N** rule still applies, so large sets behave exactly as before.
2. A discovered device uses its own statistics from **12 records** (`min_stats_size = 12`). Sweep 10/12/15/20 (S003): 12 lifts mixed 10-file folders from 78.0 to 87.0 % for −2.2 pp on single-device 10-file folders; other sizes within noise.
3. Records whose device falls back to training statistics are classified by a **fallback model**: logistic regression trained on training-reference-standardized features (`fallback_model = "logreg"`). Per file, with training statistics, it scores **87.7 %** vs 75.9 % for the SVM (EXP-002's "global scaler" column).
4. The fallback has an exact numpy fast path (`FastLinear`).

### Alternatives considered
| Option | Why not |
|---|---|
| Keep S002 settings | 69–83 % for N < 100 |
| Fallback only (min sizes 30) | fixes N < 30 (85–92 %) but not mixed sets of 30–60 (81–83 %) |
| Fallback + min 10/10 or 15/15 | worse at N = 10–20 for mixed sets (EXP-007 exploration) |
| Fallback + min 5/10 | mixed 10-file folders 78.0 % (one set of stats over two phones) |
| Fallback + min 5/15 or 5/20 | no better than 5/12 at N = 10; 5/20 loses 3.7 pp at mixed N = 30 |
| MLP or kNN as fallback | 86.7 / 85.4 % per file, below LR's 87.7 %, and slower |
| Per-sample offset correction (no batch) | future work (T-017 / S002 R3); needs its own experiment |

### Consequences
- Full validation is unchanged: **97.31 %** (asserted in EXP-007 for every variant).
- **Remaining weak cells:** single-device folders of 10–11 files use the fallback (≈ 86 %) instead of their own statistics; 12–20-file mixed folders are about 87–88 % (EXP-007).
- The model bundle now contains two classifiers (2.76 MB).

---


<a id="adr-014"></a>

## ADR-014: Per-sample offset correction is the default route; batch adaptation only behind a gate

- **Status:** Accepted (decided by Claude under the S004 mandate "take the lead and document every cut"; for the team to review)
- **Date:** 2026-11-16
- **Session:** S004
- **Related:** REQ-P2, REQ-M5, REQ-M7, REQ-G1, EXP-008; amends ADR-004, ADR-007, ADR-013

### Context
EXP-008 measured two things:
- The device effect in the released data is one constant offset (+10) on features 0-100, present or absent. Nothing else differs between devices.
- The S003 model (cluster devices, z-score each with its own statistics) collapses to 12-65 % when a device's activity mix is skewed, and loses 10-40 pp on minority devices, tiny folders and outlier-contaminated devices.

### Decision
1. **Per-sample offset correction first** (`robust_har.preprocessing.offset.OffsetCorrector`). A record's features that lie far outside the training envelope and agree on one residual value are shifted back by that value. No batch, no clustering, no fixed offset value or block.
2. **Default route:** corrected record -> training (reference) statistics -> clip +/-3 -> ANOVA filter -> RBF SVM fitted on that standardization (`fallback_model="svc_rbf"`).
3. **Gate to the old route:** device clustering still runs on the corrected batch. A discovered device with at least 12 records is z-scored with its own statistics (ADR-004) only if more than 10 % of its selected-feature medians lie outside the training class envelope, i.e. it still looks shifted. A skewed activity mix does not trigger the gate, because its medians sit at one class's median.
4. The S003 model stays reproducible: tag `v1-webchat-baseline`, branch `baseline/v1-webchat`, `V1_CONFIG` in `src/robust_har/experiments/stress.py`.

### Cuts (what we accept losing, and why)
| Cut | Cost (EXP-008) | Why accepted |
|---|---|---|
| Drift over the file order | -3 to -5 pp vs v1; both models are poor (80-92 %) | File order is shuffled in the released data; no drift is present; neither model solves it |
| Mild generic affine device (2 sd offsets, gain 0.2) | 93.9 vs 97.2 % | Not in the released data; the gate catches strong shifts (97.5 %) and v1 remains available |
| 4 devices with 2 generic ones | 88.8 vs 94.5 % | Clustering merges devices; same reasoning |
| Other block offsets (+5, +25) | -0.4 to -1.0 pp | Residual estimation noise; candidate for tuning (T-022) |
| Speed | 0.50 -> 0.63 ms per sample | Far below the 5 ms budget agreed in S004; accuracy and robustness dominate |
| Generic shift **and** skewed mix on the same device | unhandled by both models | Needs pseudo-label alignment; only if staff confirm such devices |

### Alternatives considered
| Option | Why not |
|---|---|
| Keep v1 | Best only if every hidden device has a balanced activity mix, at least 100 files and few outliers; catastrophic otherwise |
| Hard-code "subtract 10 from features 0-100 when feature 0 > 5" | Same score on the released data, but breaks on any other offset or block and is hard to defend in the oral |
| Pseudo-label class-conditional alignment (handles generic shift and skew together) | More moving parts; no evidence the hidden data needs it; revisit after staff answers |

### Consequences
- Validation 97.31 -> 97.38 % (2 more correct); the gain is robustness, not validation accuracy.
- `models/model.pkl` grows to 5.5 MB (two SVMs).
- Report sections on adaptation, the ablation tables and the small-folder experiment describe v1 and must be rewritten for v2 before submission (T-025).
- Hyperparameters need re-tuning under leave-one-device-out (T-022).

---


<a id="adr-015"></a>

## ADR-015: Dataset v2 (TA re-release) and the validation protocol that replaces eval_data

- **Status:** Accepted (user, S005 grill-me)
- **Date:** 2026-11-28
- **Session:** [S005](../sessions/2026-11-28-S005-dataset-v2-and-task-format.md)
- **Related:** REQ-D1, REQ-D2, REQ-G5, T-027, T-022; supersedes [ADR-003](decisions.md#adr-003) and [ADR-005](decisions.md#adr-005)

### Context
TA post, 2026-11-28 (paraphrased): the first upload lacked one device's file; use **only** the dataset in the new link and ignore the previous link completely. The new data is the **train set only**; split it into train and validation if needed. The test-set format is the one in the project document (brief §9, unchanged).

Measured on the new release (S005; class-conditional means, so the class mix does not confound the comparison):
- `Student_Release_v2/Device_A/train_data.csv` 3604 rows, `Device_B/train_data.csv` 3605 rows; 561 features + `target`; no missing values.
- New Device_B is **not** the old Device_B (no shared rows), and neither device shares rows with the old `eval_data`.
- Device shift is still a constant offset on one contiguous block of features, but the block moves per device: new B ≈ clean, new A = **+12.5 on features 15-135**, old B was +10 on 0-100 (within-block spread 0.05).
- The S004 model (trained on old Device_B) scores 72.9 % on new Device_A and 96.3 % on new Device_B: relative to old B's calibration, new A's shift is three blocks (-10 / +2.5 / +12.5), which the single-offset correction (ADR-014) cannot undo.

### Decision
1. **Only `Student_Release_v2` is used.** The first release (including its labelled `eval_data`) is dropped from code, tests, tasks and docs, and deleted from disk.
2. **Validation split:** 20 % of each device, stratified by class, fixed seed (`robust_har.data.split`, `VAL_FRACTION`, `SEED`). Used for model selection and tuning; held-out rows never fit the model that scores them.
3. **Headline unseen-device estimate:** leave-one-device-out (fit A → score B, fit B → score A). First measurement with the S004 config: 97.67 % / 97.70 %. `tests/test_dataset.py` guards it with a floor of 96.5 % (measured minus 1 pp; raise it as the model improves, never lower it to pass).
4. **Shipped model:** trained on all rows of A + B. Its score on the brief-format holdout folder (`poe holdout`) is a contract and timing check only (it has seen those rows).
5. Whether to align the two training devices to one reference before fitting (vs pooling raw rows) is decided in T-022 on LODO and a random-block stress test.

### Alternatives considered
| Option | Why not |
|---|---|
| Keep the old `eval_data` as an extra sanity device | The TA said to ignore the previous link completely; mixing releases would need explaining in the report |
| Stratified split only (no LODO) | Validation shares devices with training, so it does not measure the shift the hidden test will have |
| Hold one device out permanently | Wastes half the labels for the shipped model |

### Consequences
- Every number in `docs/reports/results/`, `docs/reports/generated/` and EXP-001..008 is from the first release until T-022 re-runs them.
- `poe infer` / `poe score` now run on `data/holdout/data`; TC-009/TC-010 updated.
- Staff questions Q1, A3 (Device_A) are answered; Q2, A1 (eval_data) are obsolete; A2 is partly answered (same kind of shift, different block). T-023 is obsolete.

---


<a id="adr-016"></a>

## ADR-016: Repository layout follows ARCHP

- **Status:** Accepted (user, S005: "don't deviate from the ARCHP directory structure, maybe small differences if you need to")
- **Date:** 2026-11-28
- **Session:** [S005](../sessions/2026-11-28-S005-dataset-v2-and-task-format.md)
- **Related:** T-028, T-026, ADR-001, ADR-012

### Context
Three different things were called "experiments" (`src/robust_har/experiments/` code, `experiments/results/` JSON, `docs/experiments/` records), generated output was split between `experiments/results/` and `report/`, and helper scripts sat in `scripts/` while ARCHP (the sister project with the same docs system) uses `tools/` and keeps reports in `docs/reports/`.

### Decision
| Before | After | ARCHP equivalent |
|---|---|---|
| `report/` (LaTeX, `figures/`, `generated/`) | `docs/reports/` | `docs/reports/` |
| `experiments/results/*.json` | `docs/reports/results/` | `docs/reports/quartus/` (tool outputs next to the report) |
| `scripts/` | `tools/` | `tools/` |
| `docs/*` folder names | unchanged (incl. `RefrenceDocs`) | identical |

Deliberate differences from ARCHP: `docs/experiments/` (EXP records, ML-specific), `app/` (HF Space bonus), and `infer.py`, `Dockerfile`, `requirements.txt`, `models/` at the root (the brief §5 expects them there).

### Alternatives considered
| Option | Why not |
|---|---|
| Regroup `docs/` into reference/design/work/evidence | Breaks the ARCHP mirroring the user asked for |
| Fix the `RefrenceDocs` typo | ARCHP has the same name; rename both repos together or neither |

### Consequences
- `robust_har.config.REPORTS_DIR` is the one root for every generated file; `poe experiments` writes only under `docs/reports/`.
- The submission zip includes the report and results through `docs/`.

---


<a id="adr-017"></a>

## ADR-017: Clean device as the offset-correction reference; LODO + fake phones as the selection criterion

- **Status:** Accepted (user, S006 grill-me)
- **Date:** 2026-12-08
- **Session:** [S006](../sessions/2026-12-08-S006-v2-baseline-fakephones.md)
- **Related:** T-022, [EXP-009](experiments.md#exp-009), [ADR-014](decisions.md#adr-014), [ADR-015](decisions.md#adr-015) §5 (resolves the pool-vs-align question)

### Context
- The per-sample offset corrector (ADR-014) measures each record's residual against a **reference device**. The code took `np.unique(devices)[0]`, the first name in alphabetical order. On dataset v2 that is **Device_A**, which itself carries +12.5 on features 15-135.
  - Seen from A, a clean record already has a −12.5 residual on 15-135.
  - A new device with a second shifted block therefore shows **two residual levels**. The agreement check (MAD) rejects that, and the offset is left in.
- ADR-015 left open whether to pool raw A+B or to align both devices to one reference.
- Leave-one-device-out (LODO) has only two folds, both at 97.7 %. Differences below about 0.5 pp (≈ 18 of 3605 rows) cannot be told apart from noise.
  - Both folds train on a single device, so LODO cannot see the reference choice at all.
- The old stress suite only shifts fixed blocks (0-100, 240-339).

### Decision
1. **`PipelineConfig.offset_reference`** names the calibration device. The shipped config uses `"Device_B"` (the clean device). If the named device is absent from a fit (e.g. a LODO fold without it), the first device is used.
2. **Gate stays at 0.1.** C = 100, F ≥ 100 and clip ±3 are unchanged: the sweep found no better trade-off (EXP-009).
3. **Selection criterion = LODO + fake phones** (`uv run poe fakephones`). A fake phone is the clean device's validation rows with one constant offset on one random contiguous block.
   - It is scored in six folder shapes: natural mix, static only, Sit+Stand only, walking only, 30 rows, and mixed with the other device.
   - Results are reported for three groups: **control** (no shift), **big** (\|offset\| ≥ 5, like the real devices: the headline) and **small** (\|offset\| < 5, a stress column).
4. **Raw pooling without correction is rejected.**

### Alternatives considered
| Option | Why not |
|---|---|
| Keep reference = first device (A) | Worse than B on every folder shape (EXP-009): static-only 71.2 vs 91.4 %, Sit+Stand-only 61.9 vs 89.3 % |
| Pool raw A+B, per-device z-scoring only | 97.4 % on a natural mix, but 31 % walking-only and 50 % Sit+Stand-only: the class-mix trap from EXP-008, again on v2 |
| Correction + always the device's own statistics (no gate) | Same skew failure (walking-only 31.8 %) |
| Tune on LODO only | Two folds, both at the ceiling; would fit noise |
| Gate 0.02-0.05 / ≥ 0.2 | Lower hurts walking-only folders (65.7-74.9 % vs 84.6 %); higher lets small offsets through (worst phone 0-28 %) |

### Consequences
- The shipped model's predictions change; LODO is unchanged (97.67 / 97.70 %) by construction.
- Known weak spots, all enhancement levers:
  - small offsets (natural mix 88.9 %, worst 74.9 %);
  - walking-only folders with a big offset (84.7 %, worst 33.6 %);
  - Sit↔Stand (the control's Sit+Stand-only folder is 93.1 %).
- The fake phones only test one-block offsets. A device with gains or drift is outside them (EXP-003's warning about simulated shifts still applies).

---


<a id="adr-018"></a>

## ADR-018: Our training data is public UCI HAR; the public dataset stays unused until the TA approves

- **Status:** Accepted (user, S007)
- **Date:** 2026-12-09
- **Session:** S007
- **Related:** [ADR-015](decisions.md#adr-015), [EXP-008](experiments.md#exp-008) §1 (row-count inference), [staff questions](../../source-of-truth/staff-questions.md) A9, A10, REQ-G5

### Context
- EXP-008 *inferred* from row counts that the course data comes from the public UCI HAR dataset (10,299 rows). The user wanted that verified, and suggested using the public data as an extra, real test set.
- The check was run outside the repo on the public `X_train.txt` / `X_test.txt` (features only). **No label or subject file was opened, and no model was scored on the public data.**

### Findings
| Check | Result |
|---|---|
| Our Device_A rows with a public twin | 3604 / 3604 |
| Our Device_B rows with a public twin | 3605 / 3605 |
| Twin distance (features 300-560) | ~5×10⁻⁶ (rounding), vs ~1.56 between two *different* public rows |
| Public rows **not** in our data | **3090**, the same count as the retired first-release `eval_data` |
| Perturbation vs the public originals | Device_A: every row, features 15-265, differences −21.5…+32.8 (median 10.8). Device_B: 3102 / 3605 rows, features 65-265, median −0.5 (range ±21) |

- Every training row is a public row with a TA-applied perturbation. The only thing the public dataset adds is 3090 labelled rows. The TA withdrew exactly that block from the student release, so it is very likely the hidden test pool, or its unperturbed source. That is likely, not proven.
- Device_B is **not** clean. ADR-017's "clean reference" is relative: B is much closer to the originals than A, which is why it still wins as the reference.

### Decision
1. The public dataset is **not used** for training, tuning, model selection or scoring. The downloaded copy is kept unused, outside the repo, until the TA answers A10 (user's choice).
2. Selection stays **LODO + fake phones** (ADR-017).
3. If the TA allows the public data, it may be added as an evaluation stage with its own ADR. Otherwise the copy is deleted.

### Why
- Scoring or selecting on rows that are probably the hidden test set is tuning on the test set. That breaks this repo's rules and the brief's FAQ 4 ("a held-out test set that you have not seen during training… unbiased comparison"). The brief's §6.4 penalty covers "cheating or plagiarism".
- The public data also cannot act as an independent real-device check, because our two devices are already its rows.

### Consequences
- Oral-exam point: we verified where our data comes from instead of assuming it.
- The shift we model (block offset) is an approximation of what the TA applied. EXP-009's fake phones remain a stress test, not ground truth.

---


<a id="adr-019"></a>

## ADR-019: Contiguous block fill (density ≥ 0.5) and gate 0.15 (R6)

- **Status:** Accepted (S007, adoption rule agreed with the user beforehand)
- **Date:** 2026-12-10
- **Session:** S007
- **Related:** [EXP-010](experiments.md#exp-010), [ADR-014](decisions.md#adr-014), [ADR-017](decisions.md#adr-017), [ADR-018](decisions.md#adr-018), T-030, T-031

### Context
R5's weak spots were small offsets and walking-only folders with a big offset (EXP-009). EXP-010 found two causes. (a) Features with a wide natural spread inside a shifted block never leave the envelope, so they keep the offset; this matters most for small offsets. (b) On one-activity folders the leftover shift pushes the gate score just past 0.1, and per-device statistics then wreck the folder.

### Decision
1. `OffsetConfig(fill_block=True, fill_min_density=0.5)`: once a shared offset is found, correct every feature from the first to the last carrier, if the carriers already cover at least half of that span.
2. Gate 0.1 → **0.15**. This fixes (b): big-offset walking 84.7 → 92.0 % on its own. Alone, it makes small-offset walking folders slightly worse (83.9 %), and the fill removes that side effect (91.0 %). Neither change is shipped without the other.
3. Shipped as **R6** (`FINAL_CONFIG = FILL_G15_CONFIG`). R5 stays available as `R5_CONFIG` and as tag `r5`.

### Alternatives rejected (EXP-010)
Sit/Stand second stage (LODO −0.3 to −1.1 pp), class-conditional second correction (smaller gain, double the work), block-offset augmentation (LODO −1.2 / −27 pp), fill without the density guard (−7 to −15 pp on generic/drift devices).

### Consequences
- Small offsets, natural mix 88.9 → 92.3 %; big offsets, walking-only 84.7 → 92.2 %; LODO 97.68 → 97.71 %; worst stress cell −0.4 pp; speed unchanged.
- A device that shifts a block and also scattered features gets the block filled only if the block dominates its carriers.

---


<a id="adr-020"></a>

## ADR-020: Ship the lean single-sample pipeline behind R6's offset corrector (R7)

- **Status:** Proposed (PR open; becomes Accepted when merged)
- **Date:** 2026-12-11
- **Session:** S008
- **Related:** T-032, EXP-011, ADR-014, ADR-017, ADR-019; modules models, inference, deploy

### Context
A team member's from-scratch pipeline (`feat/lean-pipeline`, `feat/oob-adaptive`) reported LODO 98.52 % against R6's 97.71 %. EXP-011 reproduced it from source (98.49 %, 98.52 % with nested weights) and scored it, R6 and hybrids on one harness. With R6's per-sample offset corrector in front, the lean pipeline beats R6 on LODO (+0.75 pp) and on all 24 fake-phone cells (mean 88.0 → 96.5 %). It loses one tiny-offset attack cell by 6.1 pp. The adoption rule locked before the run forbade any cell more than 2 pp worse; the team amended that criterion after seeing the results (recorded as post hoc in EXP-011 §5).

### Decision
Ship **R7** = `R7_CONFIG` in `src/robust_har/models/final.py`:
1. R6's per-sample offset corrector (block fill, reference Device_B);
2. the lean preprocessor (keep 0-14 and 266-560, row-centre 15-64, drop 65-265; z-score with training statistics; zero every out-of-bounds entry);
3. soft vote of LightGBM (0.65) and RBF SVM (0.35). No MLP, so no PyTorch to train.

The model is single-sample: `adapt()` does nothing, so folder shape and size no longer matter.

`SHIPPED_CONFIG` selects the shipped release (R7). `FINAL_CONFIG` keeps meaning the final HARPipeline config (R6) for the HARPipeline-family experiments. `build()` makes either family.

### Alternatives considered
| Option | Why not |
|---|---|
| Keep R6 (the locked rule) | Loses every fake-phone cell by 1.6-29 pp and LODO by 0.75 pp |
| His 3-model ensemble without the corrector | Big offsets 93.1 vs 98.2; the corrector adds +3 pp to the fake-phones mean |
| His 3-model / OOB-adaptive + corrector | Tie with R7 (within 0.5 pp) but needs PyTorch to train; OOB-adaptive trades the combined attack (82 %) for the noise attack |
| R6 front end + his members | LODO 98.17; collapses on big attacks R6's front end cannot remove |

### Consequences
- **LightGBM becomes a runtime dependency** (`pyproject.toml` dependencies, `requirements.txt`). The import contract still forbids `robust_har.inference` from importing it directly; it is loaded when the bundle is unpickled. PyTorch sits in its own `assessment` extra (EXP-011 reproduction only; not installed by CI, where Linux would pull the CUDA wheels).
- **Docker:** LightGBM needs `libgomp.so.1`. The image links scikit-learn's bundled copy into `/usr/lib` instead of `apt-get` (the build machine's network refused the Debian mirror; it also keeps one OpenMP runtime). The build's load check fails loudly if it is missing.
- Per record 2.3 ms (R6 1.3 ms); Docker mean 2.4 ms, well within the 5 ms budget.
- `SVC(probability=True)` is deprecated in scikit-learn 1.9 (removal in 1.11). It is pinned by `requirements.txt`; replace it with `CalibratedClassifierCV` before upgrading.
- Report text, module docs and both notebooks still describe R6 (T-025 plus a notebook follow-up).
- **Fallback:** `SHIPPED_CONFIG = R6_CONFIG` + `uv run poe train`, or tag `r6`.

---


<a id="adr-021"></a>

## ADR-021: Centralized docs (START-HERE, one HLD, LLD per module, source-of-truth, archive)

- **Status:** Accepted (user, S008)
- **Date:** 2026-12-11
- **Session:** S008
- **Related:** [ADR-001](decisions.md#adr-001), [ADR-016](decisions.md#adr-016), T-025, T-033

### Context
`docs/` had grown to 117 Markdown files in 12 folders. Status, design and history were mixed: 24 closed tasks and 7 implementation plans sat beside the current design, the design was split between `architecture/` (a v1 HLD describing the retired first dataset) and `modules/`, and the requirements, acceptance tests and releases lived in three different places. Teammates reported "drowning" in the docs.

### Decision
Layout inspired by the team's GP-1 repository (Conc-ML-App), with the user's choices in S008:
1. `docs/START-HERE.md`: the five things to read, in order, and a "do not read" list.
2. `docs/hld.md`: **one** high-level design, written fresh for R7 (replaces `architecture/`).
3. `docs/lld/<module>.md`: one low-level design file per module (replaces `modules/<module>/README.md`).
4. `docs/source-of-truth/`: brief, `REQ-*`, acceptance tests (was `TCs/`), staff answers, literature, releases.
5. `docs/guides/` (was `SystemGuides/`); `decisions/`, `experiments/`, `sessions/`, `reports/` unchanged; the decisions index gains a **Valid for R7?** column.
6. `docs/archive/`: closed tasks, implementation plans, the v1 HLD and its diagrams. Nothing is deleted (all moves are `git mv`); Done tasks move to `archive/tasks-closed/`.
7. Plans go into a **Plan** section of the task file instead of a separate `PLAN-NNN` file.
8. HLD + LLD compile into one LaTeX/PDF document (`uv run poe design` → `docs/reports/design/`); the Markdown is the only source.
9. `tools/check_doc_links.py` (run by `tests/test_docs.py`) fails on any broken relative link outside `archive/`.

### Alternatives rejected
- Also archiving the experiment records: fewer visible files, but the evidence behind every number would sit one level deeper.
- Deleting closed tasks and plans: smallest tree, but breaks the trail from sessions and ADRs.

### Consequences
- The visible design surface is 1 HLD + 9 LLD files; status stays in `tasks/README.md`.
- `CLAUDE.md` (session protocol, Definition of Done) and the docstrings that pointed at `docs/modules/` were updated in the same change.

---

<a id="adr-022"></a>

## ADR-022: Docs restructure (supersedes ADR-021)

- **Status:** Accepted (user, S009)
- **Date:** 2026-12-11

### Context
ADR-021 centralised the docs but left about 118 md files and eleven top-level entries (decisions, experiments, tasks, guides, archive beside the design). Too many files lost focus. The design was Markdown compiled by pandoc, with Mermaid diagrams; the user wanted LaTeX design documents and better diagrams. Source of truth had drifted to mean our own records, but it should mean what we were given.

### Decision
1. `docs/` holds `Report.pdf`, `Design.pdf`, `source-of-truth/` (given material only) and `ws/`.
2. `ws/` holds `sessions/`, `log/` (one file per kind: decisions, experiments, tasks, guides, releases, acceptance, literature), `design/` (LaTeX HLD + LLD, draw.io diagrams) and `report/` (LaTeX report and generated outputs).
3. HLD and LLD are LaTeX chapters built into one PDF; the LLD has one chapter per module with a code map (symbol, file, test).
4. Internal logs may cite IDs; design and report never do and never link into the logs. A test enforces it.
5. `docs/archive/` is removed; history lives in git. Closed tasks keep their table row.

### Alternatives considered
| Option | Why not |
|---|---|
| Keep decisions/experiments/tasks/guides as folders under ws | still about 100 md files; does not fix focus |
| One WORKLOG.md | too long, hard to query by kind |
| Report folder outside ws | the user wanted only important assets at the docs root |

### Consequences
Code paths moved: `REPORTS_DIR` is `docs/ws/report`. `poe design` builds `docs/Design.pdf`, `poe report` builds `docs/Report.pdf`.

