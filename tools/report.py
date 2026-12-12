#!/usr/bin/env python
"""The report's numbers, tables and figures (``uv run poe experiments``). Not shipped.

Timing uses the shipped model (``models/model.pkl``, trained on all rows); every accuracy comes
from ``robust_har.evaluate``. Comparisons with earlier candidates are read from the saved
``results/assessment.json``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from robust_har.config import CLASS_NAMES, MODEL_PATH, N_CLASSES, REPO_ROOT, TRAIN_DIR
from robust_har.data import TrainingSet, load_training, split_training
from robust_har.evaluate import Evaluation, lodo, validation
from robust_har.infer import run as infer_run
from robust_har.model import load

FloatArray = npt.NDArray[np.float64]

REPORTS_DIR = REPO_ROOT / "docs" / "ws" / "report"
RESULTS_DIR = REPORTS_DIR / "results"
FIGURES_DIR = REPORTS_DIR / "figures"
GENERATED_TEX_DIR = REPORTS_DIR / "generated"


def timing(X: FloatArray, model_path: Path = MODEL_PATH) -> dict[str, Any]:
    """Per-record time of the shipped model through the real ``infer.py`` loop (no labels)."""
    model, _ = load(model_path)
    res = infer_run(model, X, [Path(f"{i + 1}.csv") for i in range(X.shape[0])])
    secs = np.array(res.seconds)
    svm = model.members_.get("svm")
    return {
        "seconds": secs,
        "warmup_s": res.warmup_seconds,
        "mean_ms": float(secs.mean() * 1000),
        "p95_ms": float(np.percentile(secs, 95) * 1000),
        "max_ms": float(secs.max() * 1000),
        "total_s": float(secs.sum()),
        "n_features": int(model.support.size),
        "n_support_vectors": int(svm.n_support_.sum()) if svm is not None else 0,
        "model_mb": model_path.stat().st_size / 1e6,
    }


def device_shift(full: TrainingSet) -> FloatArray:
    """Per-feature median difference between the first two devices, averaged over classes
    (comparing the same activity, so the class mix cannot fake a shift)."""
    a, b = full.devices == full.device_names[0], full.devices == full.device_names[1]
    diff = np.mean(
        [
            np.median(full.X[a & (full.y == c)], 0) - np.median(full.X[b & (full.y == c)], 0)
            for c in range(N_CLASSES)
        ],
        axis=0,
    )
    return np.asarray(diff, dtype=np.float64)


def naive_cross_device(full: TrainingSet) -> dict[str, float]:
    """A conventional pipeline (one global scaler + RBF SVM on all 561 features, no device
    handling) trained on one device and scored on the other: what the device shift costs."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    res: dict[str, float] = {}
    for held in full.device_names:
        tr, te = full.devices != held, full.devices == held
        model = make_pipeline(StandardScaler(), SVC()).fit(full.X[tr], full.y[tr])
        res[f"held_out_{held}"] = float((model.predict(full.X[te]) == full.y[te]).mean())
    return res


ATTACKS = {
    "AtkTiny": "tiny: -0.5 on 450-549",
    "AtkNoise": "lean: noise 3.0 on 15-64",
    "AtkCombo": "lean: +12.5 on 300-379 + noise 2.5 on 450-529",
    "AtkBigOffset": "lean: -8 on 400-520",
}
"""Hand-made attacks on clean Device_B validation rows quoted in the report (macro prefix)."""
ATTACK_MODELS = {
    "Shipped": "lean-lgbsvm+corr",
    "Adaptive": "adaptive-svm",
    "Block": "lean-oob-block+corr",
}


def shift_macros(full: TrainingSet) -> dict[str, str]:
    """Where the device shift sits: features with a class-wise median gap above 1."""
    if len(full.device_names) < 2:
        return {}
    diff = device_shift(full)
    big = np.flatnonzero(np.abs(diff) > 1.0)
    return {
        "ShiftN": str(big.size),
        "ShiftFrom": str(int(big.min())),
        "ShiftTo": str(int(big.max())),
        "ShiftGap": f"{float(np.median(diff[big])):.1f}",
    }


def saved_macros(rows: list[dict[str, Any]]) -> dict[str, str]:
    """Report macros from the saved comparison (``assessment*.json``); {} if absent."""
    out: dict[str, str] = {}
    by_key = {r["key"]: r for r in rows}
    for name, key in [
        ("Shipped", "lean-lgbsvm+corr"),
        ("Adaptive", "adaptive-svm"),
        ("Block", "lean-oob-block+corr"),
        ("Mlp", "lean-static3+corr"),
    ]:
        if key in by_key:
            r = by_key[key]
            out |= {
                f"Phones{name}": pct(r["phones"]),
                f"LodoCmp{name}": pct(r["lodo"], 2),
                f"Ms{name}": f"{r['ms']:.1f}",
            }
    path = RESULTS_DIR / "assessment_attacks_clean_b.json"
    if path.exists():
        atk = json.loads(path.read_text())
        for prefix, attack in ATTACKS.items():
            for name, key in ATTACK_MODELS.items():
                if attack in atk.get(key, {}):
                    out[f"{prefix}{name}"] = pct(atk[key][attack])
    return out


COMPARED = {
    "adaptive-svm": "Adaptive SVM (first model)",
    "svm-corrected": "SVM + offset correction",
    "lean-static3+corr": "Lean, + small MLP",
    "lean-oob-code+corr": "Lean, OOB-adaptive weights",
    "lean-oob-block+corr": "Lean, OOB-adaptive (block trigger)",
    "lean-lgbsvm+corr": "Lean, LightGBM + SVM (shipped)",
}
"""Saved candidates shown in the report (key in ``assessment.json`` -> label)."""


def comparison(path: Path = RESULTS_DIR / "assessment.json") -> list[dict[str, Any]]:
    """Rows of the saved model comparison (LODO, simulated phones, latency); [] if absent."""
    if not path.exists():
        return []
    cands = json.loads(path.read_text())["candidates"]
    rows = []
    for key, label in COMPARED.items():
        c = cands.get(key)
        if c is None:
            continue
        s = c["fakephones"]["summary"]
        cells = [v["mean"] for st, shapes in s.items() if st != "control" for v in shapes.values()]
        rows.append(
            {
                "key": key,
                "label": label,
                "lodo": c["lodo"]["mean"],
                **{st: s[st]["natural"]["mean"] for st in ("tiny", "small", "big")},
                "phones": float(np.mean(cells)),
                "ms": c["latency_ms"],
            }
        )
    return rows


# ----------------------------------------------------------------------------- report output
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
TEXT, TEXT_SECONDARY, GRID = "#0b0b0b", "#52514e", "#e4e3df"
HEADER = "% GENERATED by `uv run poe experiments` — do not edit by hand."


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}"


def _jsonable(o: Any) -> Any:
    if isinstance(o, np.generic | np.ndarray):
        return o.tolist()
    if isinstance(o, Path | tuple):
        return str(o) if isinstance(o, Path) else list(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def save_json(name: str, payload: dict[str, Any]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=_jsonable) + "\n")
    return path


def figure(width: float = 6.0, height: float = 3.2) -> tuple[Any, Any]:
    """A matplotlib figure with the report's recessive axes style."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlesize": 10,
            "axes.titlecolor": TEXT,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "savefig.bbox": "tight",
            "savefig.dpi": 200,
        }
    )
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_axisbelow(True)
    return fig, ax


def save_figure(fig: Any, name: str) -> None:
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.pdf")
    fig.savefig(FIGURES_DIR / f"{name}.png")
    plt.close(fig)


def latex_table(
    name: str, header: list[str], rows: list[list[str]], caption: str, wide: bool = False
) -> Path:
    """A booktabs table in ``generated/<name>.tex`` (label ``tab:<name>``); ``wide`` spans both
    columns."""
    env = "table*" if wide else "table"
    GENERATED_TEX_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        HEADER,
        f"\\begin{{{env}}}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{{caption}}}",
        f"\\label{{tab:{name}}}",
        f"\\begin{{tabular}}{{l{'r' * (len(header) - 1)}}}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
        *[" & ".join(r) + " \\\\" for r in rows],
        "\\bottomrule",
        "\\end{tabular}",
        f"\\end{{{env}}}",
    ]
    path = GENERATED_TEX_DIR / f"{name}.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def latex_macros(values: dict[str, str]) -> Path:
    """Write ``generated/macros.tex`` (one ``\\newcommand`` per value; replaces the file)."""
    GENERATED_TEX_DIR.mkdir(parents=True, exist_ok=True)
    path = GENERATED_TEX_DIR / "macros.tex"
    body = "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(values.items()))
    path.write_text(f"{HEADER}\n{body}\n", encoding="utf-8")
    return path


def write_figures(full: TrainingSet, ev: Evaluation, secs: FloatArray) -> None:
    devs = full.device_names
    # class balance per device
    fig, ax = figure(6.2, 2.4)
    xs = np.arange(N_CLASSES)
    w = 0.8 / len(devs)
    for k, d in enumerate(devs):
        share = (
            np.bincount(full.y[full.devices == d], minlength=N_CLASSES) / (full.devices == d).sum()
        )
        ax.bar(xs + (k - (len(devs) - 1) / 2) * w, share, w * 0.95, color=SERIES[k], label=d)
    ax.set_xticks(xs, [n.replace("Walking ", "Walk. ") for n in CLASS_NAMES])
    ax.set_ylabel("share of records")
    ax.set_title("Class balance per device")
    ax.legend()
    save_figure(fig, "class_balance")

    # device shift: class-wise median difference per feature
    if len(devs) >= 2:
        diff = device_shift(full)
        fig, ax = figure(6.2, 2.4)
        ax.plot(diff, lw=0.8, color=SERIES[0])
        ax.set_xlabel("feature index")
        ax.set_ylabel(f"median {devs[0][-1]} − {devs[1][-1]}")
        ax.set_title("Device shift: one block of features is offset (same activity)")
        save_figure(fig, "shift")

    # held-out confusion matrix
    cm = np.array(ev.confusion)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = figure(4.4, 3.6)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    short = ["Walk", "Up", "Down", "Sit", "Stand", "Lay"]
    ax.set_xticks(range(N_CLASSES), short)
    ax.set_yticks(range(N_CLASSES), short)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            if cm[i, j]:
                color = "white" if norm[i, j] > 0.5 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8, color=color)
    ax.set_title(f"Held-out validation (acc. {pct(ev.accuracy, 2)}%)")
    save_figure(fig, "confusion")

    # timing
    fig, ax = figure(4.4, 2.4)
    ax.hist(secs * 1000, bins=50, color=SERIES[0])
    ax.set_xlabel("charged time per record (ms, incl. amortized warm-up)")
    ax.set_ylabel("records")
    ax.set_title("Per-record inference time (shipped model)")
    save_figure(fig, "timing")


def write_tables(
    full: TrainingSet,
    val: TrainingSet,
    ev: Evaluation,
    lodo_res: dict[str, float],
    rows: list[dict[str, Any]],
) -> None:
    devs = full.device_names
    counts = [np.bincount(full.y[full.devices == d], minlength=N_CLASSES) for d in devs]
    vcounts = np.bincount(val.y, minlength=N_CLASSES)
    table = [
        [f"{i} {name}", *(str(c[i]) for c in counts), str(vcounts[i])]
        for i, name in enumerate(CLASS_NAMES)
    ]
    table.append(["Total", *(str(c.sum()) for c in counts), str(vcounts.sum())])
    latex_table(
        "dataset",
        ["Activity", *(d.replace("_", "\\_") for d in devs), "Validation"],
        table,
        "Records per class and device. Validation holds out 20\\,\\% of each device, "
        "stratified by class.",
    )
    latex_table(
        "per_class",
        ["Activity", "Precision", "Recall", "F1", "Support"],
        [
            [f"{c.label} {c.name}", pct(c.precision), pct(c.recall), pct(c.f1), str(c.support)]
            for c in ev.per_class
        ],
        "Held-out validation (\\%): the model is fitted on the other 80\\,\\% of both devices "
        "and never sees these rows.",
    )
    latex_table(
        "lodo",
        ["Held-out device", "Trained on", "Accuracy (\\%)"],
        [
            [
                d.replace("_", "\\_"),
                ", ".join(o for o in devs if o != d).replace("_", "\\_"),
                pct(lodo_res[f"held_out_{d}"], 2),
            ]
            for d in devs
        ]
        + [["Mean", "", pct(lodo_res["mean"], 2)]],
        "Leave-one-device-out: fit on every record of one phone, score every record of the "
        "other (an unseen phone).",
    )
    if rows:
        latex_table(
            "comparison",
            ["Model", "LODO", "Tiny", "Small", "Big", "Phones mean", "ms"],
            [
                [
                    r["label"],
                    pct(r["lodo"], 2),
                    pct(r["tiny"]),
                    pct(r["small"]),
                    pct(r["big"]),
                    pct(r["phones"], 2),
                    f"{r['ms']:.2f}",
                ]
                for r in rows
            ],
            "Candidates compared before shipping (\\%): LODO and simulated phones (one constant "
            "offset on a random feature block; tiny, small and big offsets).",
            wide=True,
        )


def report(train_dir: Path = TRAIN_DIR, figures: bool = True) -> dict[str, Any]:
    """Run every evaluation and write results, tables, macros and figures."""
    full = load_training(train_dir)
    train, val = split_training(full)
    ev, per_device = validation(train, val)
    print(f"  validation (held out): {pct(ev.accuracy, 2)} %, top {ev.top_confusions[:2]}")
    lodo_res = lodo(full)
    print(f"  LODO: { ({k: round(100 * v, 2) for k, v in lodo_res.items()}) }")
    t = timing(val.X)
    print(f"  timing (shipped model): mean {t['mean_ms']:.2f} ms, p95 {t['p95_ms']:.2f} ms")
    naive = naive_cross_device(full)
    print(f"  naive cross-device: { ({k: round(100 * v, 1) for k, v in naive.items()}) }")
    rows = comparison()
    cm = np.array(ev.confusion)
    out = {
        "validation": {**asdict(ev), "per_device_accuracy": per_device},
        "lodo": lodo_res,
        "naive_cross_device": naive,
        "timing": {k: v for k, v in t.items() if k != "seconds"},
        "comparison": rows,
        "class_names": list(CLASS_NAMES),
    }
    save_json("final", out)
    write_tables(full, val, ev, lodo_res, rows)
    dev_acc = list(per_device.values())
    latex_macros(
        {
            "FinalAcc": pct(ev.accuracy, 2),
            "FinalMacroF": pct(ev.macro_f1, 2),
            "FinalDevZero": pct(dev_acc[0], 2),
            "FinalDevOne": pct(dev_acc[-1], 2),
            "SitStand": str(int(cm[3, 4] + cm[4, 3])),
            "ValErrors": str(int(cm.sum() - np.trace(cm))),
            "LodoA": pct(lodo_res.get("held_out_Device_A", float("nan")), 2),
            "LodoB": pct(lodo_res.get("held_out_Device_B", float("nan")), 2),
            "LodoMean": pct(lodo_res["mean"], 2),
            "FinalMeanMs": f"{t['mean_ms']:.2f}",
            "FinalPNinetyFiveMs": f"{t['p95_ms']:.2f}",
            "FinalAdaptS": f"{t['warmup_s']:.2f}",
            "FinalTotalS": f"{t['total_s']:.2f}",
            "NSelected": str(t["n_features"]),
            "NSV": str(t["n_support_vectors"]),
            "ModelMB": f"{t['model_mb']:.1f}",
            "NTrain": str(train.X.shape[0]),
            "NVal": str(val.X.shape[0]),
            "NDeviceA": str(int((full.devices == "Device_A").sum())),
            "NDeviceB": str(int((full.devices == "Device_B").sum())),
            "NaiveA": pct(naive.get("held_out_Device_A", float("nan"))),
            "NaiveB": pct(naive.get("held_out_Device_B", float("nan"))),
            **shift_macros(full),
            **saved_macros(rows),
        }
    )
    if figures:
        write_figures(full, ev, t["seconds"])
    return out


def main(argv: list[str] | None = None) -> int:
    """Write the report's results, tables, macros and figures (``poe experiments``)."""
    parser = argparse.ArgumentParser(description="Write the report's results, tables, figures.")
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--no-figures", action="store_true", help="skip matplotlib figures")
    args = parser.parse_args(argv)
    report(args.train_dir, figures=not args.no_figures)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
