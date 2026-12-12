"""Accuracy of the model, measured only on rows the scored model never saw.

* **validation**: fit on the 80 % training split of both devices, score the 20 % held out
  (stratified per device and class);
* **leave-one-device-out (LODO)**: fit on every row of one device, score every row of the other;
  the estimate of accuracy on a new phone.

``python -m robust_har.evaluate score results.txt ground_truth.txt [time.txt]`` scores a run.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from robust_har.config import CLASS_NAMES, N_CLASSES
from robust_har.data import TrainingSet, load_ground_truth
from robust_har.model import LeanEnsemble

IntArray = npt.NDArray[np.int64]


# ----------------------------------------------------------------------------------- metrics
@dataclass(frozen=True)
class ClassReport:
    label: int
    name: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True)
class Evaluation:
    accuracy: float
    macro_f1: float
    n: int
    confusion: list[list[int]]
    """Rows = true class, columns = predicted class."""
    per_class: list[ClassReport]
    top_confusions: list[tuple[str, str, int]]


def evaluate(y_true: IntArray, y_pred: IntArray, top: int = 5) -> Evaluation:
    """Accuracy, macro-F1, confusion matrix and per-class precision / recall / F1."""
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    labels = np.arange(N_CLASSES)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    per_class = [
        ClassReport(int(i), CLASS_NAMES[i], float(p[i]), float(r[i]), float(f[i]), int(s[i]))
        for i in labels
    ]
    off = [
        (CLASS_NAMES[i], CLASS_NAMES[j], int(cm[i, j]))
        for i in labels
        for j in labels
        if i != j and cm[i, j] > 0
    ]
    off.sort(key=lambda t: -t[2])
    return Evaluation(
        accuracy=float((y_true == y_pred).mean()) if y_true.size else 0.0,
        macro_f1=float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        n=int(y_true.size),
        confusion=cm.astype(int).tolist(),
        per_class=per_class,
        top_confusions=off[:top],
    )


# ------------------------------------------------------------------------------- experiments
def validation(train: TrainingSet, val: TrainingSet) -> tuple[Evaluation, dict[str, float]]:
    """Fit on the training split only, score the held-out split (overall and per device)."""
    pred = LeanEnsemble().fit(train.X, train.y, train.devices).predict(val.X)
    per_device = {
        str(d): float((pred[val.devices == d] == val.y[val.devices == d]).mean())
        for d in dict.fromkeys(val.devices.tolist())
    }
    return evaluate(val.y, pred), per_device


def lodo(full: TrainingSet) -> dict[str, float]:
    """Leave-one-device-out: fit on every row of the other device(s), score the held-out one."""
    res: dict[str, float] = {}
    for held in full.device_names:
        tr, te = full.devices != held, full.devices == held
        model = LeanEnsemble().fit(full.X[tr], full.y[tr], full.devices[tr])
        res[f"held_out_{held}"] = float((model.predict(full.X[te]) == full.y[te]).mean())
    res["mean"] = float(np.mean(list(res.values())))
    return res


def score(argv: list[str]) -> int:
    """Score a ``results.txt`` (and optionally ``time.txt``) against a ground-truth file."""
    parser = argparse.ArgumentParser(prog="python -m robust_har.evaluate score")
    parser.add_argument("results", type=Path)
    parser.add_argument("ground_truth", type=Path)
    parser.add_argument("time", type=Path, nargs="?")
    args = parser.parse_args(argv)
    pred, true = load_ground_truth(args.results), load_ground_truth(args.ground_truth)
    if pred.shape != true.shape:
        print(f"ERROR: {pred.size} predictions vs {true.size} labels")
        return 1
    ev = evaluate(true, pred)
    out: dict[str, object] = {
        "n": ev.n,
        "accuracy": round(ev.accuracy, 4),
        "macro_f1": round(ev.macro_f1, 4),
        "top_confusions": ev.top_confusions,
    }
    if args.time is not None:
        t = np.array([float(v) for v in args.time.read_text().split()])
        out |= {
            "time_total_s": round(float(t.sum()), 3),
            "time_mean_ms": round(float(t.mean()) * 1000, 3),
            "time_max_ms": round(float(t.max()) * 1000, 3),
        }
    print(json.dumps(out, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    """``… score results.txt ground_truth.txt [time.txt]``."""
    import sys

    argv = sys.argv[1:] if argv is None else argv
    return score(argv[1:] if argv[:1] == ["score"] else argv)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
