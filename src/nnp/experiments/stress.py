"""E8 — audit: leave-one-device-out + stress scenarios for the hidden test (EXP-008, ADR-014).

We do not have the hidden test folder, so each scenario rebuilds the labelled validation set
into a folder the hidden test *could* look like, and scores two pipelines trained on
Device_B only:

* ``v1``: the S003 model (batch adaptation: device clustering + per-device z-scoring);
* ``v2``: the shipped model (per-sample offset correction, reference statistics, gate).

Leave-one-device-out treats Device_B and the two validation devices as three labelled
devices; each is predicted by a model that never saw it. It is the honest estimate of
accuracy on an unseen device, and it measures what training on more devices buys.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from nnp.evaluation.shift import ShiftSpec, apply_shift
from nnp.experiments.common import Data, save_json
from nnp.features import SelectionConfig
from nnp.models.final import FINAL_CONFIG
from nnp.models.pipeline import HARPipeline, PipelineConfig
from nnp.preprocessing import ClusterConfig

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
HALF = 1545  # validation files 1-1545 / 1546-3090 are the two devices (EXP-001)

V1_CONFIG = PipelineConfig(
    scaling="zscore",
    clip=3.0,
    adapt=True,
    selection=SelectionConfig(method="anova", threshold=100.0),
    model="svc_rbf",
    model_params={"C": 100.0, "gamma": "scale"},
    cluster=ClusterConfig(min_size=5),
    min_stats_size=12,
    fallback_model="logreg",
)
"""The model shipped at S003 (tag ``v1-webchat-baseline``), kept for comparison."""

Scenario = tuple[str, FloatArray, IntArray, slice | None]


def _acc(p: IntArray, y: IntArray) -> float:
    return float((p == y).mean())


def scenarios(Xv: FloatArray, yv: IntArray) -> list[Scenario]:
    """(name, X, y, slice of the rows that are scored or None for all)."""
    X1, y1, X2, y2 = Xv[:HALF], yv[:HALF], Xv[HALF:], yv[HALF:]
    rng = np.random.default_rng(0)
    out: list[Scenario] = [("validation as released", Xv, yv, None)]
    perm = rng.permutation(len(yv))
    out.append(("shuffled file order", Xv[perm], yv[perm], None))

    # 1. skewed activity mix on one device
    for name, classes in (
        ("only walking classes", (0, 1, 2)),
        ("only static classes", (3, 4, 5)),
        ("only Sitting+Standing", (3, 4)),
        ("only Walking", (0,)),
        ("only Laying", (5,)),
        ("no Laying", (0, 1, 2, 3, 4)),
    ):
        mk = np.isin(y2, classes)
        out.append((f"skew: device 2 alone, {name}", X2[mk], y2[mk], None))
    static, dynamic = np.flatnonzero(y2 >= 3), np.flatnonzero(y2 < 3)
    for frac in (0.8, 0.9):
        n_dyn = int(len(static) * (1 - frac) / frac)
        keep = np.concatenate([static, rng.choice(dynamic, n_dyn, replace=False)])
        out.append((f"skew: device 2 alone, {int(100 * frac)}% static", X2[keep], y2[keep], None))

    # 2. number and balance of devices
    for n_small in (20, 50, 100):
        idx = rng.choice(HALF, n_small, replace=False)
        out.append(
            (
                f"uneven: device 1 + {n_small} files of device 2 (scored: the {n_small})",
                np.vstack([X1, X2[idx]]),
                np.concatenate([y1, y2[idx]]),
                slice(HALF, None),
            )
        )
    for off in (5.0, -10.0, 25.0):
        Xo = X2.copy()
        Xo[:, :101] += off
        out.append((f"same generator, block offset {off:+.0f} on features 0-100", Xo, y2, None))
    Xo = X2.copy()
    Xo[:, 240:340] += 10.0
    out.append(("block offset +10 on other features (240-339)", Xo, y2, None))
    g3 = apply_shift(X1, ShiftSpec(offset=5.0, gain_sigma=0.3), np.random.default_rng(1))
    g4 = apply_shift(X2, ShiftSpec(offset=2.0, gain_sigma=0.2), np.random.default_rng(2))
    g5 = apply_shift(X1, ShiftSpec(offset=0.5, gain_sigma=0.1), np.random.default_rng(3))
    out.append(("generic affine device alone (5 sd offsets, gain 0.3)", g3, y1, None))
    out.append(("generic affine device alone (2 sd offsets, gain 0.2)", g4, y2, None))
    out.append(("subtle affine device alone (0.5 sd offsets, gain 0.1)", g5, y1, None))
    out.append(("3 devices: validation + generic", np.vstack([Xv, g3]), np.r_[yv, y1], None))
    out.append(
        ("4 devices: validation + 2 generic", np.vstack([Xv, g3, g4]), np.r_[yv, y1, y2], None)
    )

    # 3. drift and noise growing over the file order (brief 2.1), device 2
    sd = X2.std(axis=0)
    direction = np.random.default_rng(4).normal(size=X2.shape[1])
    ramp = np.linspace(0.0, 1.0, len(X2))[:, None]
    for mag in (0.5, 1.0, 2.0):
        drifted = X2 + ramp * mag * sd * direction
        out.append((f"drift: linear, end offset {mag} sd", drifted, y2, None))
    step = (np.arange(len(X2)) > len(X2) // 2)[:, None]
    out.append(("drift: step change of 1 sd half-way", X2 + step * sd * direction, y2, None))
    noise = np.random.default_rng(5).normal(size=X2.shape)
    out.append(("noise ramp to 0.5 sd", X2 + noise * ramp * 0.5 * sd, y2, None))

    # 4. outlier records (spikes on 2 % of the features of a fraction of the records)
    for fr in (0.05, 0.2):
        spec = ShiftSpec(offset=0.0, gain_sigma=0.0, outlier_fraction=fr)
        Xo = np.vstack([apply_shift(h, spec, np.random.default_rng(6)) for h in (X1, X2)])
        out.append((f"outliers: {int(100 * fr)}% of records", Xo, yv, None))
    return out


def small_folders(
    predict: Callable[[FloatArray], IntArray], Xv: FloatArray, yv: IntArray, draws: int
) -> dict[str, float]:
    res: dict[str, float] = {}
    for n in (1, 5, 10, 30, 60):
        accs = []
        for r in range(draws):
            idx = np.sort(np.random.default_rng(100 + r).choice(len(yv), n, replace=False))
            accs.append(_acc(predict(Xv[idx]), yv[idx]))
        res[str(n)] = float(np.mean(accs))
    return res


def lodo(data: Data, cfg: PipelineConfig) -> dict[str, float]:
    tr = data.train
    doms = {
        "Device_B": (tr.X, tr.y),
        "val_1": (data.X_val[:HALF], data.y_val[:HALF]),
        "val_2": (data.X_val[HALF:], data.y_val[HALF:]),
    }
    res: dict[str, float] = {}
    for held, (Xh, yh) in doms.items():
        rest = [(k, v) for k, v in doms.items() if k != held]
        X = np.vstack([v[0] for _, v in rest])
        y = np.concatenate([v[1] for _, v in rest])
        dev = np.concatenate([np.full(len(v[1]), k) for k, v in rest])
        res[f"held_out_{held}"] = _acc(HARPipeline(cfg).fit(X, y, dev).predict(Xh), yh)
    b = HARPipeline(cfg).fit(tr.X, tr.y, tr.devices)
    res["train_B_only_val_1"] = _acc(b.predict(doms["val_1"][0]), doms["val_1"][1])
    res["train_B_only_val_2"] = _acc(b.predict(doms["val_2"][0]), doms["val_2"][1])
    return res


def run(data: Data, quick: bool = False) -> dict[str, Any]:
    tr = data.train
    Xv, yv = data.X_val, data.y_val
    configs = {"v1": V1_CONFIG, "v2": FINAL_CONFIG}
    models = {k: HARPipeline(c).fit(tr.X, tr.y, tr.devices) for k, c in configs.items()}
    out: dict[str, Any] = {"scenarios": [], "small_folders": {}, "lodo": {}}
    print(f"  {'scenario':62s} {'n':>5s}   v1     v2")
    for name, X, y, part in scenarios(Xv, yv):
        row: dict[str, Any] = {"scenario": name, "n": len(y) if part is None else len(y[part])}
        for k, m in models.items():
            p = m.predict(X)
            row[k] = _acc(p, y) if part is None else _acc(p[part], y[part])
        out["scenarios"].append(row)
        print(f"  {name:62s} {row['n']:5d}  {100 * row['v1']:5.1f}  {100 * row['v2']:5.1f}")
    for k, m in models.items():
        out["small_folders"][k] = small_folders(m.predict, Xv, yv, 10 if quick else 60)
        print(f"  small mixed folders {k}: {out['small_folders'][k]}")
    for k, c in configs.items():
        out["lodo"][k] = lodo(data, c)
        print(f"  leave-one-device-out {k}: {out['lodo'][k]}")
    out["configs"] = {k: dataclasses.replace(c).describe() for k, c in configs.items()}
    save_json("stress", out)
    return out
