"""Head-to-head of the adaptive SVM and the lean single-sample pipeline, plus hybrids.

Every candidate is anything with ``fit(X, y, devices)`` and ``predict(X)``. All of them go
through one harness:

* **LODO**: fit on one device, score the other;
* **fake phones** (the fake-phones harness, Device_B validation rows, six folder shapes), with a new
  ``tiny`` stratum, ``|offset|`` 0.05-1.0. The raw features live in [-1, 1], so the harness's
  "small" offsets (1-5) already trip the lean pipeline's ±1.05 out-of-bounds guard; ``tiny``
  is the regime where that guard never fires;
* **attacks** on the LODO held-out device by the LODO model: the lean pipeline's six
  original stress attacks plus tiny offsets and offsets on blocks that neither
  pipeline hard-codes;
* **latency**: one test folder, adaptation amortized, per record (as ``time.txt`` counts it).

``nested`` tunes the ensemble weights without touching the scored device: inside each LODO fold
the training device is split 70/30, the member probabilities on the 30 % pick the weights
(grid step 0.1), and the refit on the whole training device scores the held device.

Run: ``uv run har-experiments --only assessment`` (``--quick`` = 10 + 10 phones).
Writes ``assessment.json`` to ``config.RESULTS_DIR``; it never touches the other result files.
"""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import time
from collections.abc import Callable
from typing import Any, Protocol

import numpy as np
from sklearn.model_selection import train_test_split

from robust_har.evaluation.shift import BlockPhone, apply_block, random_block_phones
from robust_har.experiments.common import Data, FloatArray, IntArray, load_json, save_json
from robust_har.experiments.fakephones import BASE_DEVICE, shapes
from robust_har.models import lean
from robust_har.models.final import ADAPTIVE_SVM_CONFIG, SVM_CORRECTED_CONFIG
from robust_har.models.pipeline import HARPipeline, PipelineConfig


class Model(Protocol):
    def fit(self, X: FloatArray, y: IntArray, devices: Any = ...) -> Any: ...
    def predict(self, X: FloatArray) -> IntArray: ...


Factory = Callable[[], Model]


def _svm_with(model: str, params: dict[str, Any]) -> PipelineConfig:
    return dataclasses.replace(
        ADAPTIVE_SVM_CONFIG,
        model=model,
        model_params=params,
        fallback_model=model,
        fallback_params=params,
    )


def _pipe(cfg: PipelineConfig) -> Factory:
    return lambda: HARPipeline(cfg)


CANDIDATES: dict[str, Factory] = {
    "adaptive-svm": _pipe(ADAPTIVE_SVM_CONFIG),
    "svm-corrected": _pipe(SVM_CORRECTED_CONFIG),
    "lean-svm": lambda: lean.LeanEnsemble({"svm": 1.0}),
    "lean-static3": lambda: lean.LeanEnsemble(lean.STATIC_3),
    "lean-lgb-mlp55": lambda: lean.LeanEnsemble(lean.LGB_MLP_55),
    "lean-oob-code": lambda: lean.LeanEnsemble(lean.STATIC_3, oob_weights=lean.OOB_CODE),
    "lean-oob-json": lambda: lean.LeanEnsemble(lean.STATIC_3, oob_weights=lean.OOB_JSON),
    "lean-static3+corr": lambda: lean.LeanEnsemble(lean.STATIC_3, offset_correction=True),
    "adaptive-svm+soft3": _pipe(_svm_with("soft_vote", {"weights": lean.STATIC_3})),
    # second round (after the selection-rule amendment): no MLP (nested tuning gave it weight
    # 0 in both folds; the mean of the two folds' weights), and the OOB switch + corrector
    "lean-lgbsvm+corr": lambda: lean.LeanEnsemble(lean.LGB_SVM, offset_correction=True),
    "lean-oob-code+corr": lambda: lean.LeanEnsemble(
        lean.STATIC_3, oob_weights=lean.OOB_CODE, offset_correction=True
    ),
    # third round: the OOB switch fires only when the whole block 15-64 is masked
    "lean-oob-block": lambda: lean.LeanEnsemble(
        lean.STATIC_3, oob_weights=lean.OOB_CODE, trigger="block"
    ),
    "lean-oob-block+corr": lambda: lean.LeanEnsemble(
        lean.STATIC_3, oob_weights=lean.OOB_CODE, offset_correction=True, trigger="block"
    ),
}

TINY = 1.0
BIG = 5.0
CLEAN_ATTACKS = "assessment_attacks_clean_b"
"""Results file of :func:`attacks_clean` (one entry per candidate, merged across runs)."""


def stratum(ph: BlockPhone) -> str:
    a = abs(ph.offset)
    if a == 0.0:
        return "control"
    return "tiny" if a < TINY else ("small" if a < BIG else "big")


def phones(quick: bool, n_features: int) -> list[BlockPhone]:
    n = 10 if quick else 30
    return [
        BlockPhone(0, 0, 0.0),
        *random_block_phones(n, n_features),  # harness phones, |offset| 1-15
        *random_block_phones(n, n_features, seed=321, magnitude=(0.05, TINY)),
    ]


def attacks(seed: int = 42) -> dict[str, Callable[[FloatArray], FloatArray]]:
    """The lean pipeline's six original stress attacks + ours."""

    def add(lo: int, hi: int, v: float) -> Callable[[FloatArray], FloatArray]:
        def f(X: FloatArray) -> FloatArray:
            out = X.copy()
            out[:, lo:hi] += v
            return out

        return f

    def scale(lo: int, hi: int, g: float) -> Callable[[FloatArray], FloatArray]:
        def f(X: FloatArray) -> FloatArray:
            out = X.copy()
            out[:, lo:hi] *= g
            return out

        return f

    def noise(X: FloatArray) -> FloatArray:
        out = X.copy()
        out[:, 15:65] += np.random.default_rng(seed + 1).normal(0.0, 3.0, size=(len(out), 50))
        return out

    def combo(X: FloatArray) -> FloatArray:
        out = X.copy()
        out[:, 300:380] += 12.5
        out[:, 450:530] += np.random.default_rng(seed + 2).normal(0.0, 2.5, size=(len(out), 80))
        return out

    def two_blocks(X: FloatArray) -> FloatArray:
        return add(266, 366, 0.7)(add(0, 15, 0.7)(X))

    return {
        # lean branch, src/evaluate.py make_stress_attacks
        "lean: +12.5 on 300-399": add(300, 400, 12.5),
        "lean: -8 on 400-520": add(400, 521, -8.0),
        "lean: noise 3.0 on 15-64": noise,
        "lean: +12.5 on 300-379 + noise 2.5 on 450-529": combo,
        "lean: x1.5 on 300-399": scale(300, 400, 1.5),
        "lean: x0.7 on 300-399": scale(300, 400, 0.7),
        # ours: below the lean OOB guard, and blocks neither pipeline hard-codes
        "tiny: +0.3 on 300-399": add(300, 400, 0.3),
        "tiny: -0.5 on 450-549": add(450, 550, -0.5),
        "tiny: +0.7 on 0-14 + 266-365": two_blocks,
        "big: +10 on 266-365": add(266, 366, 10.0),
        "big: -6 on 0-100": add(0, 101, -6.0),
    }


def _acc(p: IntArray, y: IntArray) -> float:
    return float((p == y).mean())


def lodo_models(
    data: Data, make: Factory
) -> tuple[dict[str, float], list[tuple[Model, FloatArray, IntArray]]]:
    full = data.full
    res: dict[str, float] = {}
    folds = []
    for held in full.device_names:
        tr, te = full.devices != held, full.devices == held
        m = make()
        m.fit(full.X[tr], full.y[tr], full.devices[tr])
        res[f"held_out_{held}"] = _acc(m.predict(full.X[te]), full.y[te])
        folds.append((m, full.X[te], full.y[te]))
    res["mean"] = float(np.mean(list(res.values())))
    return res, folds


def score_attacks(folds: list[tuple[Model, FloatArray, IntArray]]) -> dict[str, float]:
    return {
        name: float(np.mean([_acc(m.predict(atk(X)), y) for m, X, y in folds]))
        for name, atk in attacks().items()
    }


def attacks_clean(data: Data, make: Factory) -> dict[str, float]:
    """The attacks on clean ``BASE_DEVICE`` validation rows, scored by a model fitted on the
    training split (the fake-phones setup). Unlike the LODO-fold attacks, the scored rows carry
    no device offset of their own, so an attack adds one shift, not two."""
    clean = data.val_devices == BASE_DEVICE
    X, y = data.X_val[clean], data.y_val[clean]
    m = make()
    m.fit(data.train.X, data.train.y, data.train.devices)
    out = {name: _acc(m.predict(atk(X)), y) for name, atk in attacks().items()}
    out["(no attack)"] = _acc(m.predict(X), y)
    return out


def score_phones(data: Data, make: Factory, quick: bool) -> dict[str, Any]:
    clean = data.val_devices == BASE_DEVICE
    X, y = data.X_val[clean], data.y_val[clean]
    folder_shapes = shapes(data.X_val[~clean], data.y_val[~clean], len(y))
    m = make()
    m.fit(data.train.X, data.train.y, data.train.devices)
    rows = []
    for ph in phones(quick, X.shape[1]):
        Xp = apply_block(X, ph)
        row: dict[str, Any] = {"start": ph.start, "width": ph.width, "offset": ph.offset}
        row["stratum"] = stratum(ph)
        for name, mk in folder_shapes.items():
            Xf, yf, part = mk(Xp, y)
            row[name] = _acc(m.predict(Xf)[part], yf[part])
        rows.append(row)
    summary: dict[str, Any] = {}
    for s in ("control", "tiny", "small", "big"):
        sel = [r for r in rows if r["stratum"] == s]
        summary[s] = {
            k: {
                "mean": float(np.mean([r[k] for r in sel])),
                "min": float(np.min([r[k] for r in sel])),
            }
            for k in folder_shapes
        }
    return {"summary": summary, "phones": rows}


def latency_ms(data: Data, make: Factory, n: int = 400) -> float:
    """Per-record ms for one test folder of ``n`` records, adaptation amortized."""
    m = make()
    m.fit(data.train.X, data.train.y, data.train.devices)
    X = data.X_val[:n]
    t = time.perf_counter()
    if isinstance(m, HARPipeline):
        ad = m.adapt(X)
        for x in X:
            m.predict_one(x, ad)
    else:
        for x in X:
            m.predict(x[None, :])
    return 1000.0 * (time.perf_counter() - t) / len(X)


# ---------------------------------------------------------------------------- nested weights
def _grid(names: list[str], step: float = 0.1) -> list[dict[str, float]]:
    k = round(1 / step)
    out = []
    for c in itertools.product(range(k + 1), repeat=len(names)):
        if sum(c) == k:
            out.append({n: v * step for n, v in zip(names, c, strict=True)})
    return out


def nested(data: Data, offset_correction: bool = False) -> dict[str, Any]:
    """LODO with the ensemble weights tuned inside the training device only."""
    full = data.full
    res: dict[str, Any] = {}
    accs = []
    for held in full.device_names:
        tr, te = full.devices != held, full.devices == held
        Xt, yt, dt = full.X[tr], full.y[tr], full.devices[tr]
        Xi, Xv, yi, yv, di, _ = train_test_split(
            Xt, yt, dt, test_size=0.3, stratify=yt, random_state=0
        )
        probe = lean.LeanEnsemble(
            {"lgb": 1.0, "mlp": 1.0, "svm": 1.0}, offset_correction=offset_correction
        ).fit(Xi, yi, di)
        probs, _ = probe.member_proba(Xv)
        names = list(probs)
        best = max(
            _grid(names),
            key=lambda w: (
                _acc(probe.classes_[np.argmax(sum(probs[n] * w[n] for n in names), 1)], yv),
                w.get("lgb", 0.0),
            ),
        )
        m = lean.LeanEnsemble(
            {n: v for n, v in best.items() if v > 0}, offset_correction=offset_correction
        ).fit(Xt, yt, dt)
        acc = _acc(m.predict(full.X[te]), full.y[te])
        res[f"held_out_{held}"] = {"acc": acc, "weights": best}
        accs.append(acc)
    res["mean"] = float(np.mean(accs))
    return res


def seeds(data: Data, n: int = 3) -> dict[str, Any]:
    """LODO of lean-static3 over MLP seeds (one seed can swing ~18 rows per fold)."""
    runs: dict[str, dict[str, float]] = {}
    for s in range(n):

        def make(s: int = s) -> Model:
            return lean.LeanEnsemble(lean.STATIC_3, mlp_seed=42 + s)

        runs[str(42 + s)], _ = lodo_models(data, make)
    spread = float(np.ptp([v["mean"] for v in runs.values()]))
    return {"runs": runs, "spread": spread}


def run(data: Data, quick: bool = False, only: list[str] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"candidates": {}, "tiny_threshold": TINY, "big_threshold": BIG}
    if only:  # add to the last full run instead of replacing it
        with contextlib.suppress(FileNotFoundError):
            out = load_json("assessment")
    for name, make in CANDIDATES.items():
        if only and name not in only:
            continue
        t = time.perf_counter()
        lo, folds = lodo_models(data, make)
        res: dict[str, Any] = {
            "lodo": lo,
            "attacks": score_attacks(folds),
            "fakephones": score_phones(data, make, quick),
            "latency_ms": latency_ms(data, make),
        }
        out["candidates"][name] = res
        clean_attacks: dict[str, Any] = {}
        with contextlib.suppress(FileNotFoundError):
            clean_attacks = load_json(CLEAN_ATTACKS)
        clean_attacks[name] = attacks_clean(data, make)
        save_json(CLEAN_ATTACKS, clean_attacks)
        s = res["fakephones"]["summary"]
        print(
            f"  {name:18s} LODO {100 * lo['mean']:.2f} | phones natural "
            + " ".join(f"{k} {100 * s[k]['natural']['mean']:.1f}" for k in s)
            + f" | attacks {100 * np.mean(list(res['attacks'].values())):.1f}"
            + f" | {res['latency_ms']:.2f} ms ({time.perf_counter() - t:.0f}s)",
            flush=True,
        )
        save_json("assessment", out)
    if not only:
        out["nested"] = {"lean": nested(data), "lean+corr": nested(data, offset_correction=True)}
        print(f"  nested: {out['nested']}", flush=True)
        out["seeds"] = seeds(data)
        print(f"  seeds: {out['seeds']}", flush=True)
    save_json("assessment", out)
    return out
