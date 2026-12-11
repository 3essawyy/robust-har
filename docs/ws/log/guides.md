# Guides (how-to)

How to set up, run, reproduce and submit Robust HAR. Each guide records when and where it was last verified.

| ID | Guide | Status |
|---|---|---|
| [SG-001](guides.md#sg-001) | Setup, data download, train, infer, score, Docker | Written, verified 2026-11-04 (Linux) |
| [SG-002](guides.md#sg-002) | Developer workflow: checks, tests, adding deps, module boundaries, CI | Written |
| [SG-003](guides.md#sg-003) | Reproduce every report number + retrain the shipped model | Written |
| [SG-004](guides.md#sg-004) | Deploy the Hugging Face Space (bonus) | Written, deploy pending |
| [SG-005](guides.md#sg-005) | Submission checklist | Written |
| [SG-006](guides.md#sg-006) | Oral discussion study guide: reading list, five core questions, phase deep-dives, traps | Written |


<a id="sg-001"></a>

## SG-001: Setup and run

- **Audience:** developer | examiner
- **Last verified:** 2026-11-04 on Linux (4 vCPU) — uv 0.11, Python 3.12.13, Docker 29.9

### Prerequisites
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (installs Python 3.12 itself). Windows: PowerShell `irm https://astral.sh/uv/install.ps1 | iex`.
- Optional: Docker.

### Steps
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

#### Without uv (what graders do with the zip)
```bash
pip install -r requirements.txt
python infer.py /path/to/data
```

#### Docker
```bash
docker build -t robust-har .
docker run --rm -v /path/to/data:/data:ro -v "$PWD/out":/out robust-har
```
Outputs land in `./out/`.

### Verify it worked
`uv run poe score` prints `"accuracy": 1.0` on the holdout (expected: the shipped model has seen those rows; it checks the contract and timing) and per-sample time ≈ 1 ms. The honest accuracy estimate is leave-one-device-out (`pytest -m dataset`, EXP records).

### Troubleshooting
| Symptom | Cause | Fix |
|---|---|---|
| `training root not found` | dataset missing | step 2 |
| `model bundle not found` | `models/model.pkl` missing | `uv run poe train` |
| `non-numeric sample file names` | a file like `a.csv` in the data folder | remove it (we refuse to guess the order) |
| `py7zr missing` | research extra not installed | `uv sync --extra research` |
| Docker build can't reach PyPI behind a corporate/TLS proxy | container doesn't trust the proxy CA | build with `--network host` and proxy build args; add the CA in a local copy of the build context (don't commit it) |
| `Cannot connect to the Docker daemon` | daemon not running | start Docker Desktop / `sudo systemctl start docker` |

---


<a id="sg-002"></a>

## SG-002: Developer workflow

- **Audience:** developer
- **Last verified:** 2026-11-04 on Linux

Process rules are in [CLAUDE.md](../../../CLAUDE.md); tooling rationale in [ADR-002](decisions.md#adr-002).

### Repository layout
```
infer.py                 submission entry point (brief §9)
pyproject.toml, uv.lock  project, tools, poe tasks; requirements.txt is exported from uv.lock
src/robust_har/                 one package, one sub-package per module
  data/ preprocessing/ features/ models/ evaluation/ inference/ experiments/
  config.py              constants + default paths
tests/                   pytest (synthetic data; dataset tests skip without data/)
models/model.pkl         shipped model (committed)
app/                     Gradio app (HF Space)
tools/                   package_submission.py, build_space.py
docs/                    all documentation
docs/reports/            LaTeX report; figures/, generated/ and results/ (JSON) are written by experiments
```

### Everyday commands
| Goal | Command |
|---|---|
| Everything CI runs | `uv run poe check` |
| Auto-fix lint + format | `uv run poe fmt` |
| One test | `uv run pytest tests/test_inference.py -k order` |
| Dataset-backed tests | `uv run pytest -m dataset` |
| Module boundaries only | `uv run lint-imports` |
| Add a runtime dependency | `uv add <pkg>` then `uv run poe requirements`; commit `pyproject.toml`, `uv.lock`, `requirements.txt` |
| Add a research-only dependency | `uv add --optional research <pkg>` |

### The feedback loop (user rule)
After any change to preprocessing/features/models: `uv run poe check`, then `uv run poe train && uv run poe holdout && uv run poe infer && uv run poe score` and compare with `docs/reports/results/final.json`. A drop is a finding — record it in the task log, don't paper over it.

### Module boundaries
`experiments → inference → models → {features, preprocessing, evaluation} → data`; inference must not import experiments/evaluation/matplotlib/lightgbm. A broken contract fails `tests/test_architecture.py`. Fix the design (or write an ADR), don't add ignores.

### CI
`.github/workflows/ci.yml`: **checks** (uv sync --locked, requirements freshness, ruff, mypy, pytest) and **docker** (build, generate 150 synthetic samples, run the container, validate both files).

---


<a id="sg-003"></a>

## SG-003: Reproduce every report number and retrain

- **Audience:** developer | examiner
- **Last verified:** 2026-11-04 on Linux (4 vCPU): full suite ≈ 30–40 min

### Steps
1. Data + deps: [SG-001](guides.md#sg-001) steps 1–2.
2. Retrain the shipped model (config in `src/robust_har/models/final.py`):
   ```bash
   uv run poe train
   ```
3. Run all experiments (E1–E6):
   ```bash
   uv run poe experiments
   ```
   Subsets: `uv run har-experiments --only eda final`; smoke run: `--quick`.
4. Rebuild the report (`docs/reports/`, see [report module](../design)).

### Verify it worked
`git diff docs/reports/results` shows only timing fields changing (accuracies are deterministic: fixed seeds, deterministic solvers).

### Troubleshooting
| Symptom | Cause | Fix |
|---|---|---|
| compare stage very slow | tree models' per-row predict | expected (minutes); use `--quick` |
| numbers differ slightly | different BLAS/CPU | timings only; accuracies should match |

---


<a id="sg-004"></a>

## SG-004: Deploy the Hugging Face Space (bonus)

- **Audience:** team member with a Hugging Face account
- **Last verified:** 2026-11-04 — Space folder assembled; public deploy not yet done

### Steps
1. Build the folder:
   ```bash
   uv run python tools/build_space.py
   ```
2. On huggingface.co: **New Space** → SDK **Gradio** → name e.g. `robust-har` → public.
3. Push the folder (needs a write token — keep it out of the repo):
   ```bash
   cd dist/hf_space && git init && git remote add origin https://huggingface.co/spaces/<user>/robust-har && git add . && git commit -m "Deploy" && git push -u origin main --force
   ```
   (or upload the files through the web UI).
4. Wait for the build; upload ≥ 60 CSVs from `data/holdout/data` (`uv run poe holdout`) to test.
5. Put the link in `README.md` ("Live demo") and `docs/reports/main.tex` (`\HFLink`).

### Troubleshooting
| Symptom | Cause | Fix |
|---|---|---|
| Build fails on numpy/sklearn versions | Space Python differs | keep the pins; set `python_version: "3.12"` in README front-matter |
| Model load error | pickle/sklearn mismatch | same scikit-learn version as `requirements.txt` |

---


<a id="sg-005"></a>

## SG-005: Submission checklist

- **Audience:** team
- **Last verified:** not yet run

0. [ ] **Keep the GitHub repo private until grading ends.** The brief penalizes *all involved teams* in a plagiarism case, so a copied public repo hurts us too.
0. [ ] Staff questions sent and answers recorded ([staff-questions.md](../../source-of-truth/staff-questions.md)).
1. [ ] Team number + member names in `docs/modules/README.md`, `docs/reports/main.tex`, `docs/reports/sections/workload.tex`, `README.md`.
2. [ ] `uv run poe check` green; CI green on `main`.
3. [ ] `uv run poe train && uv run poe experiments` (if anything changed); commit results.
4. [ ] Report: in the course Overleaf template; citations verified (T-014); the data-usage statement is visible in the abstract/setup; PDF exported. If the template has a page limit, cut in this order: robustness figure → clip table → small-N figure → class-balance table (the ablation and confusion matrix carry the argument).
4b. [ ] Timing check on the slowest team machine (T-019).
5. [ ] HF Space link in README + report (bonus, optional).
6. [ ] `HAR_TEAM=<n> uv run poe package` → `dist/code_<n>.zip`; run TC-013 on the unzipped copy.
7. [ ] Upload zip + PDF to the course Drive before the deadline.
8. [ ] `git tag submission && git push origin submission`.
9. [ ] Every member works through [SG-006](guides.md#sg-006) (T-020).

---


<a id="sg-006"></a>

## SG-006: Oral discussion study guide

- **Audience:** every team member
- **Last verified:** 2026-11-05 (S003) against `main`

The discussion grades **every member on every phase** (REQ-G2): problem & design, preprocessing & features, model selection & training, evaluation & analysis, conclusion.

### Reading list (in order, ≈ 2 h)
1. HLD: the pipeline and "why this shape" in four lines.
2. [EXP-001](experiments.md#exp-001): how we found the shift.
3. ADR-003 (data policy), ADR-004 (adaptation + timing), ADR-006 (features), ADR-007 (final model), ADR-013 (small test sets).
4. EXP-002…007: one table + interpretation each.
5. Every task's **Explain it** section ([tasks/](tasks.md)).
6. The report (`docs/reports/main.pdf`).

### The five core questions (everyone, no notes)
| # | Question | Short answer (expand from the linked doc) |
|---|---|---|
| 1 | Why is per-device standardization *exact* for calibration offsets and gains? | `(a·x + b − (a·μ + b)) / (a·σ) = (x − μ)/σ`: the device's own mean/std absorb `a` and `b`. A scaler fitted on another phone can't ([report §II-B](../report/sections/system.tex)). |
| 2 | How do you know which file came from which phone, without labels? Why not cluster on all features? | k-means on *probe* features, i.e. the lowest training ANOVA F, which are activity-independent; accepted only if silhouette ≥ 0.8 and clusters are large enough. Clustering on all features would find *activities* (static vs dynamic) and erase them (ADR-004). |
| 3 | Why drop ~246 features, and why not mutual information? | Features ~40–239 are noise-dominated: kNN is at chance on them even within Device_B. Kept, they dominate RBF distances after z-scoring (30.1 % vs 97.3 %). MI keeps 32 of them (81.0 %) because it detects non-linear dependence that doesn't transfer (EXP-003). |
| 4 | Where is the timer, and why is adaptation spread over every line? | Around `pipeline.predict_one` in `src/robust_har/inference/predictor.py::run`, after the CSV is in memory. The one-off device discovery + statistics is real compute, so it is divided by N and added to every line (ADR-004). File I/O is untimed, per the brief. |
| 5 | What would you do with Device_A data / what are the limitations? | `poe data → poe train → poe experiments`, plus leave-one-device-out CV. Limitations: first-order (affine) correction only; class-mix (prior) shift; outlier-heavy devices (EXP-005); ≈ 10-file mixed folders (EXP-007); validation used for selection. |

### Phase deep-dives (owner + backup)
| Phase | Must explain | Docs | Code to walk through |
|---|---|---|---|
| Problem & design | requirements, data facts, pipeline, timing contract | REQ, HLD, ADR-003/004, T-003, T-009 | `infer.py`, `inference/predictor.py`, `data/io.py::list_sample_files` |
| Preprocessing & features | affine proof, device discovery, clipping, ANOVA vs MI/PCA | ADR-004/006, EXP-001/003, T-005/T-006 | `preprocessing/domain.py`, `preprocessing/clustering.py`, `features/selection.py` |
| Model selection & training | 12 families, 3 protocols, tuning rule, fast SVM, fallback | ADR-005/007/013, EXP-002/004/007, T-007/T-015 | `models/pipeline.py`, `models/cv.py`, `models/fast.py`, `models/final.py` |
| Evaluation & analysis | ablation, robustness, Sit/Stand errors, sim-shift blind spot, selection bias | EXP-003/005/006, T-008 | `evaluation/metrics.py`, `evaluation/shift.py`, `experiments/*` |

### Traps examiners like
- *"You used the validation labels: isn't that cheating?"* → Selection/tuning only, never training (ADR-003); stated in the report; simulated-shift CV reported alongside; we estimate ≈ 0.5 pp optimism.
- *"Is using test-set statistics allowed?"* → No labels are used; it is unsupervised test-time adaptation (cf. AdaBN), and its cost is in `time.txt`.
- *"Your in-domain CV is lower than a plain SVM's (96 vs 99 %): why accept that?"* → The plain SVM scores 24.7 % on new phones. We optimize transfer.
- *"Why are many time.txt lines 0.000?"* → Sub-0.5 ms compute rounded to 3 decimals as the brief requires; the unrounded total is in the logs/report.
- *"Why not deep learning?"* → Features are already hand-crafted aggregates; the MLP scored 94.2 % (below the SVM) and would add a large dependency; deep models pay off on raw signals.
