# ruff: noqa: E501
"""Generate the two project notebooks (S007).

    uv run --with nbformat python notebooks/_build_notebooks.py
    uv run --with nbconvert --with ipykernel jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

* ``robust_har_walkthrough_detailed.ipynb``: the team's study notebook (every stage, the why, examiner questions).
* ``robust_har_pipeline.ipynb``: the deliverable shipped in ``code_<team>.zip`` (same pipeline, concise).

Both import ``robust_har``; no pipeline logic is copied into the notebooks.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent


def md(s: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(s.strip())


def code(s: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(s.strip())


SETUP = code(
    """
import sys, time, warnings
from pathlib import Path

ROOT = Path.cwd().resolve()
while not (ROOT / "pyproject.toml").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))  # works without `pip install -e .`
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from robust_har.config import CLASS_NAMES, TRAIN_DIR, MODEL_PATH
from robust_har.data import load_training, split_training
from robust_har.evaluation.metrics import evaluate
from robust_har.models.final import FINAL_CONFIG, RELEASES, R5_CONFIG
from robust_har.models.pipeline import HARPipeline

try:
    import matplotlib.pyplot as plt
except ImportError:  # plots are optional
    plt = None
pd.set_option("display.precision", 3)
print("repo:", ROOT)
print("data:", TRAIN_DIR, "exists:", TRAIN_DIR.exists())
"""
)

LOAD = code(
    """
full = load_training(TRAIN_DIR)
train, val = split_training(full)  # stratified 80/20 per device (ADR-015)
print("all rows:", full.X.shape, "devices:", full.device_names)
print("train:", train.X.shape, " validation:", val.X.shape)
counts = pd.crosstab(pd.Series(full.devices, name="device"), pd.Series([CLASS_NAMES[c] for c in full.y], name="class"))
counts
"""
)

SHIFT = code(
    """
# Device shift, class by class (so the class mix cannot fake a shift):
# median of Device_A minus median of Device_B per feature, averaged over the 6 classes.
A, B = full.devices == "Device_A", full.devices == "Device_B"
diff = np.mean([np.median(full.X[A & (full.y == c)], 0) - np.median(full.X[B & (full.y == c)], 0)
                for c in range(6)], axis=0)
big = np.flatnonzero(np.abs(diff) > 1.0)
print(f"features with |A - B| > 1: {big.size}, from {big.min()} to {big.max()}; median gap {np.median(diff[big]):.2f}")
if plt:
    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.plot(diff, lw=0.8); ax.set_xlabel("feature index"); ax.set_ylabel("median A - B")
    ax.set_title("Device_A vs Device_B: a block of features is shifted"); plt.show()
"""
)

NAIVE = code(
    """
# What a classic model does on an unseen phone: train on one device, test on the other,
# with ONE global scaler and no correction (adapt=False, no offset correction).
import dataclasses
naive = dataclasses.replace(R5_CONFIG, adapt=False, offset_correction=False, fallback_model=None, gate=None)

def cross_device(cfg, train_dev, test_dev):
    tr, te = full.devices == train_dev, full.devices == test_dev
    p = HARPipeline(cfg).fit(full.X[tr], full.y[tr], full.devices[tr])
    return (p.predict(full.X[te]) == full.y[te]).mean()

for name, cfg in [("naive (global scaler)", naive), ("shipped (FINAL_CONFIG)", FINAL_CONFIG)]:
    print(f"{name:24s} train A -> test B: {100*cross_device(cfg, 'Device_A', 'Device_B'):5.1f} %   "
          f"train B -> test A: {100*cross_device(cfg, 'Device_B', 'Device_A'):5.1f} %")
"""
)

OFFSET = code(
    """
# Per-sample offset correction (ADR-014) + contiguous block fill (ADR-019).
# A fake phone: +3.6 on features 8-65 (a small offset), applied to every Device_B validation record.
from robust_har.preprocessing import OffsetConfig, OffsetCorrector
ref = full.X[B]                                  # reference device = Device_B (ADR-017)
Xb = val.X[val.devices == "Device_B"]
Xs = Xb.copy(); Xs[:, 8:66] += 3.6
for name, cfg in [("R5 corrector", OffsetConfig()), ("R6 corrector (fill)", OffsetConfig(fill_block=True))]:
    c = OffsetCorrector(cfg).fit(ref)
    still = (np.abs(c.transform(Xs) - Xb)[:, 8:66] > 0.5).sum(1)
    print(f"{name:20s} block features still shifted per record: mean {still.mean():4.1f} of 58, worst record {still.max()}")
"""
)

SELECT = code(
    """
pipe = HARPipeline(FINAL_CONFIG).fit(train.X, train.y, train.devices)
sup = pipe.support
print(f"ANOVA F >= {FINAL_CONFIG.selection.threshold:g}: {sup.size} of 561 features kept")
print("model:", FINAL_CONFIG.model, dict(FINAL_CONFIG.model_params), "| gate:", FINAL_CONFIG.gate)
"""
)

VALIDATE = code(
    """
t = time.perf_counter()
pred = pipe.predict(val.X)
ev = evaluate(val.y, pred)
print(f"validation accuracy {100*ev.accuracy:.2f} %, macro-F1 {100*ev.macro_f1:.2f} %  ({time.perf_counter()-t:.2f} s for {ev.n} rows)")
print("top confusions:", ev.top_confusions[:3])
pd.DataFrame(ev.confusion, index=CLASS_NAMES, columns=CLASS_NAMES)
"""
)

LODO = code(
    """
# Leave-one-device-out = the honest unseen-phone estimate (ADR-015): fit on one device, score the other.
from robust_har.experiments.common import load_data
from robust_har.experiments.stress import lodo
data = load_data()
rows = {name: lodo(data, cfg) for name, cfg in [("R5", RELEASES["R5"]), ("R6 (shipped)", FINAL_CONFIG)]}
pd.DataFrame(rows).T.mul(100).round(2)
"""
)

INFER = code(
    """
# The grading contract (brief section 9): a folder of 1.csv..N.csv -> results.txt + time.txt.
import tempfile
from robust_har.config import HOLDOUT_DATA, HOLDOUT_LABELS
from robust_har.data import load_ground_truth
from robust_har.inference.predictor import infer_folder

if not HOLDOUT_DATA.exists():
    from robust_har.data import write_holdout
    write_holdout(val)
out = Path(tempfile.mkdtemp())
run = infer_folder(HOLDOUT_DATA, MODEL_PATH, out)
print("files:", len(run.files), "| discovered devices:", run.n_devices, f"| one-off adaptation {run.adapt_seconds:.3f} s (spread over every line)")
print("results.txt head:", (out / "results.txt").read_text().split()[:10])
print("time.txt head:   ", (out / "time.txt").read_text().split()[:5])
acc = (np.array(run.predictions) == load_ground_truth(HOLDOUT_LABELS)).mean()
print(f"holdout accuracy {100*acc:.2f} % (contract check only: the shipped model has seen these rows)")
"""
)

# ----------------------------------------------------------------------------- detailed
DETAILED = [
    md(
        """
# Robust HAR — detailed walkthrough (team study notebook)

**Team 4** · Cairo University, Pattern Recognition and Neural Networks · shipped model **R6**

This notebook runs the whole pipeline end to end and explains each decision: what it does, why, the evidence, and the questions an examiner is likely to ask. Every number is computed live from `robust_har` (nothing is copied from the report). Full run: about 3-5 minutes.

| # | Section | Owner (oral phases) |
|---|---|---|
| 1 | Problem and data (incl. provenance) | Ahmed (data, features, models) |
| 2 | Device shift diagnosis | Yousef (preprocessing, experiments) |
| 3 | Why a classic model fails | Yousef |
| 4 | Offset correction + block fill | Yousef |
| 5 | Feature selection and classifier | Ahmed |
| 6 | Validation and error analysis | Mohamed (evaluation, inference, deploy) |
| 7 | Leave-one-device-out | Mohamed |
| 8 | Fake phones and the levers we tried | Yousef |
| 9 | Inference contract and timing | Mohamed |
| 10 | Versioning and fallbacks | all |
"""
    ),
    md(
        "## 0. Setup\nRun from anywhere inside the repo. Needs the dataset in `data/Student_Release_v2/` (`uv run poe data`)."
    ),
    SETUP,
    md(
        """
## 1. Problem and data
- **Task:** classify one record (561 features from a phone's accelerometer and gyroscope) into 6 activities.
- **Twist:** the hidden test comes from phones we never see. Each phone has its own calibration error, so the same activity produces different numbers.
- **Grading:** 70 % leaderboard (accuracy first, then running time), 30 % report + oral discussion.
- **Data (ADR-015):** two labelled devices, Device_A (3604 rows) and Device_B (3605 rows). We hold out 20 % per device, stratified by class.
- **Provenance (ADR-018):** every row is a row of the public UCI HAR dataset with a TA-applied perturbation. We verified it (features only) and do **not** use the public data, because the rows we lack are very likely the hidden test pool.
"""
    ),
    LOAD,
    md(
        """
**Read it:** both devices have a similar class mix (Laying is the largest class, Walking Downstairs the smallest). A similar mix matters later: per-device statistics assume it.

**Examiner:** *Why split per device and stratify?* So both devices and all six classes appear in validation in the same proportions as in training; otherwise the validation score depends on the luck of the split.
"""
    ),
    md(
        "## 2. Device shift diagnosis\nCompare the two devices **class by class** (median of each feature for the same activity). If the devices were identical, the curve would be flat at 0."
    ),
    SHIFT,
    md(
        """
**Read it:** one contiguous block of features is shifted by a near-constant amount. That is a **calibration offset**, one of the brief's §2.1 challenges. A classifier trained on one device sees the other device's records in the wrong place.

**Examiner:** *Why class-conditional medians?* A device that recorded more walking would also have different means. Comparing the same class removes that effect, so what is left is the device.
"""
    ),
    md(
        "## 3. Why a classic model fails\nTrain on one device, test on the other: a global scaler (no device handling) vs the shipped pipeline."
    ),
    NAIVE,
    md(
        """
**Read it:** without device handling, the shifted block drags records across class boundaries. The shipped pipeline removes the offset first, so the classifier sees both devices on the same scale.

**Examiner:** *Isn't per-device z-scoring enough?* It cancels any affine distortion `a·x + b` exactly, but only if the test folder has a normal class mix. A folder with only walking would be "standardized" into nonsense. That is why R3+ correct **per sample** and use per-device statistics only when a device still looks shifted (the gate).
"""
    ),
    md(
        """
## 4. Offset correction + contiguous block fill
For one record `x`:
1. residual `r = x - median(reference device)`;
2. **flag** features whose residual is larger than anything seen in training (`|r| > 1.5 × 99.9th percentile`);
3. if ≥ 5 features are flagged and **agree** (small MAD), the median residual is the device offset → subtract it.
4. **R6 block fill:** also correct the features *between* the first and last flagged one, if the flagged ones cover at least half of that span. Features with a wide natural spread hide the offset but still belong to the block.
"""
    ),
    OFFSET,
    md(
        """
**Read it:** R5 finds the offset but leaves several block features shifted in every record, because they have a wide natural spread. R6 fills the block. This mostly helps **small** offsets (EXP-010: natural mix 88.9 → 92.3 %). The big-offset walking-only gain (84.7 → 92.2 %) comes mainly from the gate 0.15 (section 5); the fill removes that gate's side effect on small offsets.

**Examiner:** *What if a phone shifts scattered features, not a block?* Then the flagged features cover far less than half of their span (measured density ≤ 0.07 vs ≥ 0.75 for blocks, EXP-010) and the fill is skipped. Without that guard, a generic device lost 7 pp in our stress test.

**Examiner:** *Why Device_B as the reference?* Device_A carries a larger shift; from A's point of view, a clean record already looks shifted, and a new phone shows two offset levels (ADR-017).
"""
    ),
    md(
        "## 5. Feature selection and classifier\nANOVA F-score keeps the features whose class means differ strongly relative to their spread; an RBF SVM (C = 100) classifies."
    ),
    SELECT,
    md(
        """
**Examiner:** *Why ANOVA and not PCA?* PCA keeps directions of large variance, and the device offset *is* large variance. ANOVA keeps what separates the classes (EXP-002/004: F ≥ 100 was the best trade-off).

**Examiner:** *Why an RBF SVM?* Best accuracy in the model comparison, a smooth boundary that tolerates small residual shifts, and fast enough per sample (about 1 ms).

**The gate (0.15):** after correction, a discovered device keeps the *training* statistics unless more than 15 % of its feature medians lie outside the training class envelope. One-activity folders stay inside the envelope, so they are never re-standardized.
"""
    ),
    md(
        "## 6. Validation and error analysis\nThe model above was trained on the 80 % split only, so the 20 % validation rows are unseen."
    ),
    VALIDATE,
    md(
        """
**Read it:** almost every error is **Sitting ↔ Standing**: two static postures whose sensor signatures differ only through the phone's tilt. This is the feature-set ceiling (93 % even with no shift at all on Sit+Stand-only folders).

**Examiner:** *Did you try to fix Sit/Stand?* Yes: a second-stage binary SVM (T-018). It helped in-domain but lost 0.3-1.1 pp on leave-one-device-out, so it was rejected (EXP-010).
"""
    ),
    md(
        "## 7. Leave-one-device-out (LODO)\nThe validation split mixes both devices, so the model has seen each device during training. LODO hides a whole device: the closest we get to a new phone with real data."
    ),
    LODO,
    md(
        """
**Read it:** about 97.7 % on a device the model never saw, for both R5 and R6. LODO has only two folds, so differences under ~0.5 pp are noise; that is why we also use fake phones.

**Examiner:** *Why not k-fold CV?* Random folds put rows of the same device in train and test, which hides the device problem and overestimates accuracy on new phones.
"""
    ),
    md(
        """
## 8. Fake phones and the levers we tried
A fake phone = Device_B's validation rows with one constant offset on one random contiguous block (30 phones, 6 folder shapes). Full results are in `docs/reports/results/fakephones.json` (`uv run poe fakephones`, about 4 minutes). Below: a quick live comparison on the hardest shape, walking-only folders with a big offset.
"""
    ),
    code(
        """
from robust_har.evaluation.shift import apply_block, random_block_phones
Xb, yb = val.X[val.devices == "Device_B"], val.y[val.devices == "Device_B"]
walk = yb == 0
phones = [p for p in random_block_phones(30, 561) if abs(p.offset) >= 5]
models = {name: HARPipeline(cfg).fit(train.X, train.y, train.devices) for name, cfg in [("R5", RELEASES["R5"]), ("R6", FINAL_CONFIG)]}
scores = {name: [(m.predict(apply_block(Xb, ph)[walk]) == 0).mean() for ph in phones] for name, m in models.items()}
pd.DataFrame({k: [100*np.mean(v), 100*np.min(v)] for k, v in scores.items()}, index=["mean %", "worst phone %"]).round(1)
"""
    ),
    md(
        """
**Levers tried (EXP-010), adoption rule fixed before running:** LODO may not drop by more than 0.1 pp, at least +1 pp on some fake-phone cell, no cell worse by more than 1 pp.

| Lever | Result |
|---|---|
| Sit/Stand second stage | ❌ LODO −0.3 to −1.1 pp |
| Class-conditional second correction | ❌ smaller gain than fill, double the work |
| Training-time block augmentation | ❌ LODO −1.2 / −27 pp |
| **Block fill + gate 0.15** | ✅ shipped as R6: small offsets 88.9 → 92.3 %, walking-only 84.7 → 92.2 %, LODO 97.71 % |

**Examiner:** *Aren't you over-fitting your own fake phones?* Every candidate was also judged on LODO (real devices), the fill has a physical reason (contiguous blocks, wide features), and its threshold was set halfway between two measured groups, not tuned.
"""
    ),
    md(
        "## 9. Inference contract and timing\nExactly what the graders run: `python infer.py <folder>` reads `1.csv … N.csv` in numeric order and writes `results.txt` and `time.txt`."
    ),
    INFER,
    md(
        """
**Read it:** each line of `time.txt` is the per-sample time (timer starts after the CSV is loaded, as the brief requires) **plus** an equal share of the one-off adaptation step. The adaptation cost is never hidden (ADR-004).

**Examiner:** *Why do many lines show 0.001?* One record takes about 1 ms on a laptop; the brief rounds to three decimals.
"""
    ),
    md(
        """
## 10. Versioning and fallbacks
Every release is a named config (`RELEASES` in `src/robust_har/models/final.py`) and a git tag. To fall back from R6 to R5: set `FINAL_CONFIG = R5_CONFIG`, run `uv run poe train`, or check out tag `r5`. History: `docs/releases.md`.
"""
    ),
    code(
        """
pd.DataFrame({name: {"gate": cfg.gate, "block fill": cfg.offset.fill_block, "offset reference": cfg.offset_reference,
                     "shipped": cfg == FINAL_CONFIG} for name, cfg in RELEASES.items()}).T
"""
    ),
]

# ----------------------------------------------------------------------------- deliverable
DELIVERABLE = [
    md(
        """
# Robust Human Activity Recognition — end-to-end pipeline

**Team 4** · Pattern Recognition and Neural Networks, Cairo University · shipped model: **R6**

Classifies smartphone inertial records (561 features) into six activities on **unseen phones**. Steps: load the two labelled devices → diagnose the device shift → per-sample offset correction with contiguous block fill → ANOVA feature selection → RBF SVM → validation, leave-one-device-out and the `infer.py` contract.

**Run:** `pip install -r requirements.txt matplotlib jupyter`, put the dataset in `data/Student_Release_v2/`, open this notebook from the repo. Full run: about 2 minutes. Details: `readme.md`, `docs/`, report.
"""
    ),
    SETUP,
    md("## 1. Data\nTwo labelled devices; 20 % of each held out, stratified by class."),
    LOAD,
    md(
        "## 2. The device shift\nSame activity, two phones: a contiguous block of features is offset by a near-constant amount (a calibration offset)."
    ),
    SHIFT,
    md("## 3. Why device handling is needed\nTrain on one phone, test on the other."),
    NAIVE,
    md(
        """
## 4. Per-sample offset correction (with block fill)
Each record's residual to the reference device is checked; if many features share one offset, it is subtracted from the whole contiguous block. No batch is needed, so skewed or tiny test folders are safe.
"""
    ),
    OFFSET,
    md(
        "## 5. Feature selection and classifier\nANOVA F ≥ 100, RBF SVM (C = 100, γ = scale). A gate (0.15) re-standardizes a discovered device only if it still looks shifted after correction."
    ),
    SELECT,
    md("## 6. Validation (unseen rows)"),
    VALIDATE,
    md(
        "Most remaining errors are Sitting ↔ Standing, two static postures that differ only by the phone's tilt."
    ),
    md(
        "## 7. Leave-one-device-out (unseen phone)\nFit on one device, score the other: the estimate of accuracy on a new phone."
    ),
    LODO,
    md(
        "## 8. Inference contract (brief §9)\n`python infer.py <data_dir>` → `results.txt` (one label per line) and `time.txt` (per-sample seconds, 3 decimals, one-off adaptation cost included)."
    ),
    INFER,
    md(
        """
## Summary
| Metric | Value |
|---|---|
| Leave-one-device-out | ≈ 97.7 % on each unseen device |
| Fake phones (EXP-010), small offsets / walking-only big offsets | 92.3 % / 92.2 % |
| Speed | ≈ 1 ms per sample |

Design decisions and experiments: `docs/decisions/` (ADRs) and `docs/experiments/` (EXP-001…010).
"""
    ),
]


def write(cells: list[nbf.NotebookNode], name: str) -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    nbf.write(nb, HERE / name)
    print("wrote", HERE / name)


if __name__ == "__main__":
    write(DETAILED, "robust_har_walkthrough_detailed.ipynb")
    write(DELIVERABLE, "robust_har_pipeline.ipynb")
