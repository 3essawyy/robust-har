# ruff: noqa: E501
"""Generate the two project notebooks (S007; R7 update S008, T-033).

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
from robust_har.models import lean
from robust_har.models.final import R5_CONFIG, R6_CONFIG, R7_CONFIG, RELEASES, SHIPPED_CONFIG, build
from robust_har.models.pipeline import HARPipeline

try:
    import matplotlib.pyplot as plt
except ImportError:  # plots are optional
    plt = None
pd.set_option("display.precision", 3)
print("repo:", ROOT)
print("data:", TRAIN_DIR, "exists:", TRAIN_DIR.exists())
print("shipped:", "R7" if SHIPPED_CONFIG == R7_CONFIG else SHIPPED_CONFIG)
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
# with ONE global scaler and no correction (adapt=False, no offset correction), vs R6 and R7.
import dataclasses
naive = dataclasses.replace(R5_CONFIG, adapt=False, offset_correction=False, fallback_model=None, gate=None)

def cross_device(cfg, train_dev, test_dev):
    tr, te = full.devices == train_dev, full.devices == test_dev
    p = build(cfg).fit(full.X[tr], full.y[tr], full.devices[tr])
    return (p.predict(full.X[te]) == full.y[te]).mean()

for name, cfg in [("naive (global scaler)", naive), ("R6", R6_CONFIG), ("R7 (shipped)", R7_CONFIG)]:
    print(f"{name:22s} train A -> test B: {100*cross_device(cfg, 'Device_A', 'Device_B'):5.1f} %   "
          f"train B -> test A: {100*cross_device(cfg, 'Device_B', 'Device_A'):5.1f} %")
"""
)

OFFSET = code(
    """
# Per-sample offset correction (ADR-014) + contiguous block fill (ADR-019): R6's front end, kept in R7.
# A fake phone: +3.6 on features 8-65 (a small offset), applied to every Device_B validation record.
from robust_har.preprocessing import OffsetConfig, OffsetCorrector
ref = full.X[B]                                  # reference device = Device_B (ADR-017)
Xb = val.X[val.devices == "Device_B"]
Xs = Xb.copy(); Xs[:, 8:66] += 3.6
for name, cfg in [("R5 corrector", OffsetConfig()), ("R6/R7 corrector (fill)", OffsetConfig(fill_block=True))]:
    c = OffsetCorrector(cfg).fit(ref)
    still = (np.abs(c.transform(Xs) - Xb)[:, 8:66] > 0.5).sum(1)
    print(f"{name:24s} block features still shifted per record: mean {still.mean():4.1f} of 58, worst record {still.max()}")
"""
)

LEAN_PRE = code(
    """
# The lean preprocessor (Mohamed's pipeline, ADR-020): keep 0-14 + 266-560, row-centre 15-64, drop 65-265,
# z-score with training statistics, then zero every out-of-bounds (OOB) entry. Raw features live in [-1, 1].
pre = lean.LeanPreprocessor().fit(train.X)
print("features kept:", pre.transform(Xb[:1]).shape[1], "of 561")

# 1) Row-centring cancels Device_A's constant +12.5 on 15-64 without any reference device.
blk = lean.BLOCK_50_IDX
raw_gap = np.median(full.X[A][:, blk]) - np.median(full.X[B][:, blk])
cen = lambda X: X[:, blk] - X[:, blk].mean(1, keepdims=True)
print(f"block 15-64, median A - B: raw {raw_gap:+.2f}  ->  row-centred {np.median(cen(full.X[A])) - np.median(cen(full.X[B])):+.2f}")

# 2) The OOB guard: a big offset pushes entries out of [-1, 1]; they are set to 0 (= the training mean).
big_shift = Xb.copy(); big_shift[:, 300:400] += 5.0
tiny_shift = Xb.copy(); tiny_shift[:, 300:400] += 0.3
for name, X_ in [("clean", Xb), ("+5 on 300-399", big_shift), ("+0.3 on 300-399", tiny_shift)]:
    _, oob = pre.transform_with_mask(X_)
    print(f"{name:16s} OOB entries per record: {oob.sum(1).mean():5.1f}")
"""
)

R7_FIT = code(
    """
# R7 = R6 corrector -> lean preprocessor -> soft vote of LightGBM (0.65) and RBF SVM (0.35)
pipe = build(R7_CONFIG).fit(train.X, train.y, train.devices)
print("config:", R7_CONFIG.describe())
print("members:", {n: type(m).__name__ for n, m in pipe.members_.items()})
print("needs PyTorch to train:", R7_CONFIG.needs_torch)
"""
)

SELECT_R6 = code(
    """
# R6's classifier stage (background: still the reference HARPipeline)
pipe6 = HARPipeline(R6_CONFIG).fit(train.X, train.y, train.devices)
print(f"ANOVA F >= {R6_CONFIG.selection.threshold:g}: {pipe6.support.size} of 561 features kept")
print("model:", R6_CONFIG.model, dict(R6_CONFIG.model_params), "| gate:", R6_CONFIG.gate)
"""
)

VALIDATE = code(
    """
t = time.perf_counter()
pred = pipe.predict(val.X)
ev = evaluate(val.y, pred)
print(f"R7 validation accuracy {100*ev.accuracy:.2f} %, macro-F1 {100*ev.macro_f1:.2f} %  ({time.perf_counter()-t:.2f} s for {ev.n} rows)")
print("top confusions:", ev.top_confusions[:3])
pd.DataFrame(ev.confusion, index=CLASS_NAMES, columns=CLASS_NAMES)
"""
)

LODO = code(
    """
# Leave-one-device-out = the honest unseen-phone estimate (ADR-015): fit on one device, score the other.
from robust_har.experiments.assessment import lodo_models
from robust_har.experiments.common import load_data
data = load_data()
rows = {name: lodo_models(data, lambda c=cfg: build(c))[0]
        for name, cfg in [("R5", R5_CONFIG), ("R6", R6_CONFIG), ("R7 (shipped)", R7_CONFIG)]}
pd.DataFrame(rows).T.mul(100).round(2)
"""
)

EXP011 = code(
    """
# EXP-011 head-to-head (stored results: `uv run har-experiments --only assessment`, about 55 min)
from robust_har.experiments.common import load_json
res = load_json("assessment")["candidates"]
def phones_mean(c):
    s = c["fakephones"]["summary"]
    return np.mean([v["mean"] for st, shp in s.items() if st != "control" for v in shp.values()])
table = pd.DataFrame({n: {"LODO %": 100*c["lodo"]["mean"],
                          "tiny %": 100*c["fakephones"]["summary"]["tiny"]["natural"]["mean"],
                          "small %": 100*c["fakephones"]["summary"]["small"]["natural"]["mean"],
                          "big %": 100*c["fakephones"]["summary"]["big"]["natural"]["mean"],
                          "phones mean %": 100*phones_mean(c),
                          "ms / record": c["latency_ms"]} for n, c in res.items()}).T
table.round(2).sort_values("phones mean %", ascending=False)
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

**Team 4** · Cairo University, Pattern Recognition and Neural Networks · shipped model **R7**

This notebook runs the whole pipeline end to end and explains each decision: what it does, why, the evidence, and the questions an examiner is likely to ask. Every number is computed live from `robust_har` (nothing is copied from the report), except the stored EXP-011 table in section 9. Full run: about 5-8 minutes.

**R7 in one line:** R6's per-sample offset corrector → Mohamed's lean single-sample preprocessor (blocks, row-centring, out-of-bounds guard) → LightGBM + RBF SVM soft vote. R1-R6 (the HARPipeline) are kept as background: R7 reuses R6's corrector, and R6 is the fallback.

| # | Section | Owner (oral phases) |
|---|---|---|
| 1 | Problem and data (incl. provenance) | Ahmed (data, features, models) |
| 2 | Device shift diagnosis | Yousef (preprocessing, experiments) |
| 3 | Why a classic model fails | Yousef |
| 4 | Offset correction + block fill (R6 front end, kept in R7) | Yousef |
| 5 | The lean preprocessor: blocks, row-centring, OOB guard | Mohamed (author of the lean pipeline) |
| 6 | The R7 classifier: LightGBM + SVM (and R6's, for contrast) | Mohamed + Ahmed |
| 7 | Validation and error analysis | Mohamed (evaluation, inference, deploy) |
| 8 | Leave-one-device-out | Mohamed |
| 9 | EXP-011: how R7 was chosen (and the levers before it) | Yousef |
| 10 | Inference contract and timing | Mohamed |
| 11 | Versioning and fallbacks | all |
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
**Read it:** both devices have a similar class mix (Laying is the largest class, Walking Downstairs the smallest).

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
        "## 3. Why a classic model fails\nTrain on one device, test on the other: a global scaler (no device handling) vs R6 and the shipped R7."
    ),
    NAIVE,
    md(
        """
**Read it:** without device handling, the shifted block drags records across class boundaries. R6 and R7 remove the offset first, so the classifier sees both devices on the same scale.

**Examiner:** *Isn't per-device z-scoring enough?* It cancels any affine distortion `a·x + b` exactly, but only if the test folder has a normal class mix. A folder with only walking would be "standardized" into nonsense. That is why R3-R6 correct **per sample**, and why R7 uses no folder statistics at all.
"""
    ),
    md(
        """
## 4. Offset correction + contiguous block fill (R6's front end, kept in R7)
For one record `x`:
1. residual `r = x - median(reference device)`;
2. **flag** features whose residual is larger than anything seen in training (`|r| > 1.5 × 99.9th percentile`);
3. if ≥ 5 features are flagged and **agree** (small MAD), the median residual is the device offset → subtract it.
4. **Block fill:** also correct the features *between* the first and last flagged one, if the flagged ones cover at least half of that span.
"""
    ),
    OFFSET,
    md(
        """
**Read it:** without the fill, several block features stay shifted in every record, because they have a wide natural spread. The fill corrects the whole block. In R7 this corrector runs first; EXP-011 measured that it adds about +3 pp to the fake-phones mean of the lean pipeline (big offsets 93.1 → 98.2 %).

**Examiner:** *What if a phone shifts scattered features, not a block?* Then the flagged features cover far less than half of their span (density ≤ 0.07 vs ≥ 0.75 for blocks, EXP-010) and the fill is skipped.

**Examiner:** *Why Device_B as the reference?* Device_A carries a larger shift; from A's point of view, a clean record already looks shifted, and a new phone shows two offset levels (ADR-017).
"""
    ),
    md(
        """
## 5. The lean preprocessor (R7): blocks, row-centring, OOB guard
Mohamed rebuilt the pipeline from scratch around one idea: **classify each record on its own**. Three steps after the corrector:
1. **Blocks:** keep features 0-14 and 266-560, row-centre 15-64, drop 65-265 (the heavy-noise block, EXP-001).
2. **Row-centring 15-64:** subtract the record's own block mean. A constant offset on that block disappears, with no reference needed.
3. **OOB guard:** after z-scoring, every entry that was outside about [-1.05, 1.05] in raw space is set to 0 (the training mean). A wild value becomes "no information".
"""
    ),
    LEAN_PRE,
    md(
        """
**Read it:** row-centring removes Device_A's +12.5 on 15-64. A big offset (+5) trips the guard on about 100 entries per record, which are then ignored. A tiny offset (+0.3) does **not** trip it; that regime is handled by the corrector, or not at all. It is R7's known weak spot (EXP-011: tiny −0.5 on 450-549, 91 % vs R6 97 %).

**Examiner:** *Isn't hard-coding 15-64 and 65-265 over-fitting?* Partly: the indices come from looking at both devices, so leave-one-device-out flatters R7 a little. That is why R7 was chosen on fake phones with random blocks, and why R6's corrector stays in front for shifts elsewhere.

**Examiner:** *Why set OOB values to 0?* After z-scoring, 0 is the training mean, the least informative value. Trees and the SVM then rely on the remaining features.
"""
    ),
    md(
        "## 6. The R7 classifier: LightGBM + RBF SVM\nSoft vote: average the two models' class probabilities with weights 0.65 / 0.35."
    ),
    R7_FIT,
    md(
        """
**Why these two:** LightGBM is what lifts LODO (alone 98.42 % on the lean features); the SVM adds a smooth boundary. Mohamed's original ensemble also had a residual MLP, but weights tuned inside the training device gave it **0** in both folds (EXP-011), so R7 drops it, and with it PyTorch.

**For contrast, R6's classifier stage** (ANOVA F ≥ 100 + RBF SVM, a gate that re-standardizes a folder only if it still looks shifted):
"""
    ),
    SELECT_R6,
    md(
        """
**Examiner:** *Why ANOVA in R6 and not PCA?* PCA keeps directions of large variance, and the device offset *is* large variance. ANOVA keeps what separates the classes (EXP-002/004).

**Examiner:** *Why does R7 not need the gate?* It has no folder statistics to protect: each record is classified alone, so a one-activity folder is scored exactly like a mixed one.
"""
    ),
    md(
        "## 7. Validation and error analysis\nThe model above was trained on the 80 % split only, so the 20 % validation rows are unseen."
    ),
    VALIDATE,
    md(
        """
**Read it:** the few remaining errors are mostly **Sitting ↔ Standing**: two static postures whose sensor signatures differ only through the phone's tilt.

**Examiner:** *Did you try to fix Sit/Stand?* Yes: a second-stage binary SVM (T-018). It lost 0.3-1.1 pp on leave-one-device-out, so it was rejected (EXP-010).
"""
    ),
    md(
        "## 8. Leave-one-device-out (LODO)\nThe validation split mixes both devices, so the model has seen each device during training. LODO hides a whole device: the closest we get to a new phone with real data."
    ),
    LODO,
    md(
        """
**Read it:** R7 is about 0.75 pp above R5/R6 on both unseen devices. LODO has only two folds, so differences under ~0.5 pp are noise; that is why we also use fake phones.

**Examiner:** *Why not k-fold CV?* Random folds put rows of the same device in train and test, which hides the device problem and overestimates accuracy on new phones.
"""
    ),
    md(
        """
## 9. EXP-011: how R7 was chosen
One harness for every candidate: LODO, **fake phones** (Device_B validation rows with one constant offset on one random contiguous block; 30 phones per stratum, 6 folder shapes) including a new *tiny* stratum (|offset| 0.05-1, below the OOB guard), hand-made attacks, and latency.
"""
    ),
    EXP011,
    md(
        """
**Read it:** every lean variant beats R6 on LODO; behind R6's corrector the lean pipeline also wins **all 24 fake-phone cells**. R7 (LGB+SVM + corrector) has the best fake-phones mean.

**Honesty notes (EXP-011 §5):**
- The rule fixed before the run said "no cell more than 2 pp worse than R6". R7 loses one tiny-offset attack by 6.1 pp, so it failed that rule. The team amended it **after** seeing the results; this is recorded as post hoc.
- A second round with a rule fixed in advance picked R7 among the three tied leaders (fewer dependencies wins).
- R7's weights come from both LODO folds, so its 98.46 % is slightly optimistic.

**Before R7 (EXP-010):** Sit/Stand second stage ❌, class-conditional correction ❌, block augmentation ❌, block fill + gate 0.15 ✅ (R6).

**Examiner:** *Aren't you over-fitting your own fake phones?* The phones use random blocks and magnitudes and only the training split; every candidate was also judged on LODO with real devices.
"""
    ),
    md(
        "## 10. Inference contract and timing\nExactly what the graders run: `python infer.py <folder>` reads `1.csv … N.csv` in numeric order and writes `results.txt` and `time.txt`."
    ),
    INFER,
    md(
        """
**Read it:** each line of `time.txt` is the per-sample time (timer starts after the CSV is loaded, as the brief requires). R7 has no one-off adaptation step (it reports 1 "device" and ~0 s), so every line is the record's own cost, about 2 ms.

**Examiner:** *R7 is slower than R6 (2.3 vs 1.3 ms). Does that matter?* Accuracy ranks first; both are far under the 5 ms budget we set ourselves.
"""
    ),
    md(
        """
## 11. Versioning and fallbacks
Every release is a named config in `src/robust_har/models/final.py` and a git tag. `SHIPPED_CONFIG` is what `poe train` builds (R7). To fall back to R6: set `SHIPPED_CONFIG = R6_CONFIG`, run `uv run poe train`, or check out tag `r6`. History: the releases file in the docs.
"""
    ),
    code(
        """
pd.DataFrame({
    "R5": {"family": "HARPipeline", "front end": "corrector", "classifier": "ANOVA + RBF SVM", "shipped": SHIPPED_CONFIG == R5_CONFIG},
    "R6": {"family": "HARPipeline", "front end": "corrector + block fill, gate 0.15", "classifier": "ANOVA + RBF SVM", "shipped": SHIPPED_CONFIG == R6_CONFIG},
    "R7": {"family": "LeanEnsemble", "front end": "corrector + lean preprocessor", "classifier": "LightGBM 0.65 + RBF SVM 0.35", "shipped": SHIPPED_CONFIG == R7_CONFIG},
}).T
"""
    ),
]

# ----------------------------------------------------------------------------- deliverable
DELIVERABLE = [
    md(
        """
# Robust Human Activity Recognition — end-to-end pipeline

**Team 4** · Pattern Recognition and Neural Networks, Cairo University · shipped model: **R7**

Classifies smartphone inertial records (561 features) into six activities on **unseen phones**, one record at a time. Steps: load the two labelled devices → diagnose the device shift → per-sample offset correction with contiguous block fill → lean preprocessor (feature blocks, row-centring, out-of-bounds guard) → LightGBM + RBF SVM soft vote → validation, leave-one-device-out, the model comparison and the `infer.py` contract.

**Run:** `pip install -r requirements.txt matplotlib jupyter`, put the dataset in `data/Student_Release_v2/`, open this notebook from the repo. Full run: about 3-4 minutes. Details: `readme.md`, `docs/`, report.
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
        """
## 5. Lean preprocessor
Keep features 0-14 and 266-560, row-centre 15-64 (cancels a constant offset on that block), drop the noise block 65-265, z-score with training statistics, and set every out-of-bounds entry to 0.
"""
    ),
    LEAN_PRE,
    md("## 6. Classifier\nSoft vote of LightGBM (0.65) and an RBF SVM (0.35, C = 100, γ = 0.001)."),
    R7_FIT,
    md("## 7. Validation (unseen rows)"),
    VALIDATE,
    md(
        "## 8. Leave-one-device-out (unseen phone)\nFit on one device, score the other: the estimate of accuracy on a new phone."
    ),
    LODO,
    md(
        "## 9. Model comparison (EXP-011)\nLODO plus simulated phones (one constant offset on a random feature block; tiny, small and big offsets)."
    ),
    EXP011,
    md(
        "## 10. Inference contract (brief §9)\n`python infer.py <data_dir>` → `results.txt` (one label per line) and `time.txt` (per-sample seconds, 3 decimals)."
    ),
    INFER,
    md(
        """
## Summary
| Metric | R6 | R7 (shipped) |
|---|---|---|
| Leave-one-device-out | 97.7 % | **98.5 %** |
| Simulated phones, mean over all shifted cells (EXP-011) | 88.0 % | **96.5 %** |
| Speed | ≈ 1.3 ms / record | ≈ 2.3 ms / record |

Design decisions and experiments: `docs/decisions/` (ADR-020 for R7) and `docs/experiments/` (EXP-011).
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
