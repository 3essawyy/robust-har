"""E6 — a training-split model on held-out validation through the real inference path.

Uses :func:`robust_har.inference.predictor.run`, i.e. the exact code ``infer.py`` executes (cluster,
adapt, per-sample timed loop), so the reported accuracy and timings are the ones a grader
would see on similar data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from robust_har.config import CLASS_NAMES, MODEL_PATH, N_CLASSES
from robust_har.evaluation.metrics import evaluate
from robust_har.experiments.common import (
    SEQUENTIAL,
    SERIES,
    Data,
    figure,
    latex_macros,
    latex_table,
    pct,
    save_figure,
    save_json,
)
from robust_har.inference.predictor import run as infer_run
from robust_har.models.final import SHIPPED_CONFIG, build


def _n_support_vectors(pipeline: Any) -> str:
    """Support vectors of the (main) SVM, if the shipped model has one."""
    svm: Any = getattr(pipeline, "model", None)
    if svm is None:  # R7: the SVM is a member of the lean ensemble
        svm = getattr(pipeline, "members_", {}).get("svm")
    return str(int(svm.support_vectors_.shape[0])) if hasattr(svm, "support_vectors_") else "--"


def run(data: Data, quick: bool = False) -> dict[str, Any]:
    # The deployed bundle includes these validation rows. Fit a separate evaluation model.
    train_rows = {row.tobytes() for row in data.train.X}
    if any(row.tobytes() in train_rows for row in data.X_val):
        raise ValueError("training and validation contain identical feature rows")
    pipeline = build(SHIPPED_CONFIG).fit(data.train.X, data.train.y, data.train.devices)
    meta = {
        "config": pipeline.config.describe(),
        "n_train": pipeline.n_train_,
        "evaluation_protocol": "device-class-stratified held-out split",
        "deployed_bundle_used": False,
    }
    files = [Path(f"{i + 1}.csv") for i in range(data.X_val.shape[0])]
    res = infer_run(pipeline, data.X_val, files)
    pred = np.array(res.predictions, dtype=np.int64)
    ev = evaluate(data.y_val, pred)
    # per real device (validation rows of Device_A, then Device_B); R1-R6 used the discovered
    # clusters, which equal the devices on this data (EXP-008), and R7 discovers none (ADR-020)
    per_device = [
        evaluate(data.y_val[data.val_devices == d], pred[data.val_devices == d]).accuracy
        for d in dict.fromkeys(data.val_devices)
    ]
    secs = np.array(res.seconds)
    rounded = np.round(secs, 3)
    out = {
        "model_meta": meta,
        "accuracy": ev.accuracy,
        "macro_f1": ev.macro_f1,
        "per_device_accuracy": per_device,
        "per_class": [vars(c) for c in ev.per_class],
        "confusion": ev.confusion,
        "top_confusions": ev.top_confusions,
        "adapt_seconds": res.adapt_seconds,
        "time_mean_ms": float(secs.mean() * 1000),
        "time_p95_ms": float(np.percentile(secs, 95) * 1000),
        "time_max_ms": float(secs.max() * 1000),
        "time_total_s": float(secs.sum()),
        "time_rounded_total_s": float(rounded.sum()),
        "n_devices": res.n_devices,
    }
    save_json("final", out)
    print(
        f"  final: acc {ev.accuracy:.4f} macroF1 {ev.macro_f1:.4f} per-device {per_device} "
        f"mean {out['time_mean_ms']:.3f} ms"
    )

    cm = np.array(ev.confusion)
    fig, ax = figure(4.4, 3.6)
    norm = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(norm, cmap=SEQUENTIAL, vmin=0, vmax=1)
    ax.grid(False)
    short = ["Walk", "Up", "Down", "Sit", "Stand", "Lay"]
    ax.set_xticks(range(N_CLASSES), short)
    ax.set_yticks(range(N_CLASSES), short)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            if cm[i, j]:
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black",
                )
    ax.set_title(f"Confusion matrix, validation (acc. {pct(ev.accuracy)}%)")
    save_figure(fig, "confusion")

    fig, ax = figure(4.4, 2.4)
    ax.hist(secs * 1000, bins=50, color=SERIES[0])
    ax.set_xlabel("charged time per sample (ms, incl. amortized adaptation)")
    ax.set_ylabel("samples")
    ax.set_title("Per-sample inference time")
    save_figure(fig, "timing")

    latex_table(
        "per_class",
        ["Activity", "Precision", "Recall", "F1", "Support"],
        [
            [
                f"{c.label} {c.name}",
                pct(c.precision),
                pct(c.recall),
                pct(c.f1),
                str(c.support),
            ]
            for c in ev.per_class
        ],
        "Release configuration fitted on the training split, scored on held-out rows (\\%).",
        "tab:per_class",
    )
    latex_macros(
        {
            "FinalAcc": pct(ev.accuracy),
            "FinalMacroF": pct(ev.macro_f1),
            "FinalDevZero": pct(per_device[0]),
            "FinalDevOne": pct(per_device[1] if len(per_device) > 1 else per_device[0]),
            "FinalMeanMs": f"{out['time_mean_ms']:.2f}",
            "FinalPNinetyFiveMs": f"{out['time_p95_ms']:.2f}",
            "FinalAdaptS": f"{res.adapt_seconds:.2f}",
            "FinalTotalS": f"{out['time_total_s']:.2f}",
            "SitStand": str(int(cm[3, 4] + cm[4, 3])),
            "NSelected": str(int(pipeline.support.size)),
            "ModelMB": f"{MODEL_PATH.stat().st_size / 1e6:.1f}",
            "NSV": _n_support_vectors(pipeline),
        }
    )
    names = dict(enumerate(CLASS_NAMES))
    out["class_names"] = names
    return out
