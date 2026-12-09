"""E9 — fake phones: the selection harness for dataset v2 (EXP-009, ADR-017).

Leave-one-device-out has only two folds (A -> B, B -> A), so it cannot separate settings that
differ by less than about half a point. This stage adds **fake phones**: the clean device's
validation rows with one constant offset on one random contiguous feature block, which is how
both real devices differ from clean data (EXP-008). Every phone is scored in several **folder
shapes**, because anything that computes statistics over the test folder breaks on a skewed
activity mix (EXP-008, v1 model).

Rows of the table:

* ``control``: the clean rows unshifted (the ceiling for that folder shape);
* ``big``: ``|offset| >= 5`` (the real devices had +10 and +12.5: the headline);
* ``small``: ``|offset| < 5`` (a stress column: mild calibration errors).

Each cell is ``mean / worst phone``. To try an enhancement, add a config to ``CANDIDATES`` and run
``uv run poe fakephones`` (``--quick`` for 10 phones; LODO still runs in full). Seeds are fixed,
so runs are comparable.

Caveat: every candidate is scored on the same validation rows, phones and 30-row subset. Picking
the best of many candidates on them over-fits them, so treat gaps under ~1 pp as ties and confirm
a winner on LODO. The phones are always built from ``BASE_DEVICE``, independent of the
candidate's ``offset_reference`` (EXP-009 §1b repeats the reference test on Device_A rows).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from robust_har.evaluation.shift import BlockPhone, apply_block, random_block_phones
from robust_har.experiments.common import Data, FloatArray, IntArray, save_json
from robust_har.experiments.stress import lodo
from robust_har.models.final import FINAL_CONFIG, RELEASES
from robust_har.models.pipeline import HARPipeline, PipelineConfig

CANDIDATES: dict[str, PipelineConfig] = {
    "baseline": FINAL_CONFIG,
    # every named release config (R5, fill, ...) is scored next to the shipped one
    **{name: cfg for name, cfg in RELEASES.items() if cfg != FINAL_CONFIG},
    # add an enhancement here, e.g.  "C=30": dataclasses.replace(FINAL_CONFIG, model_params=...)
}

BASE_DEVICE = "Device_B"
"""The clean device whose validation rows the fake phones are built from (EXP-008/009)."""

BIG = 5.0
"""``|offset|`` at or above this counts as a big (TA-like) shift."""

Shape = Callable[[FloatArray, IntArray], tuple[FloatArray, IntArray, slice]]


def shapes(X_other: FloatArray, y_other: IntArray, n_rows: int) -> dict[str, Shape]:
    """Folder shapes: ``(X, y) -> (folder X, folder y, slice of the scored rows)``."""
    small = np.random.default_rng(7).choice(n_rows, min(30, n_rows), replace=False)
    every = slice(None)

    def only(keep: Callable[[IntArray], Any]) -> Shape:
        return lambda X, y: (X[keep(y)], y[keep(y)], every)

    return {
        "natural": lambda X, y: (X, y, every),
        "static": only(lambda y: y >= 3),
        "sit+stand": only(lambda y: (y == 3) | (y == 4)),
        "walking": only(lambda y: y == 0),
        "small30": lambda X, y: (X[small], y[small], every),
        # two phones in one folder (fake + the other real device), scored on the fake phone
        "mixed": lambda X, y: (
            np.vstack([X, X_other]),
            np.concatenate([y, y_other]),
            slice(0, len(y)),
        ),
    }


def stratum(phone: BlockPhone) -> str:
    if phone.offset == 0.0:
        return "control"
    return "big" if abs(phone.offset) >= BIG else "small"


def score(
    pipe: HARPipeline,
    phones: list[BlockPhone],
    X: FloatArray,
    y: IntArray,
    folder_shapes: dict[str, Shape],
) -> list[dict[str, Any]]:
    rows = []
    for ph in phones:
        Xp = apply_block(X, ph)
        row: dict[str, Any] = {
            "start": ph.start,
            "width": ph.width,
            "offset": ph.offset,
            "stratum": stratum(ph),
        }
        for name, make in folder_shapes.items():
            Xf, yf, part = make(Xp, y)
            row[name] = float((pipe.predict(Xf)[part] == yf[part]).mean())
        rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]], shape_names: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for s in ("control", "big", "small"):
        sel = [r for r in rows if r["stratum"] == s]
        if sel:
            out[s] = {"n": len(sel)} | {
                k: {
                    "mean": float(np.mean([r[k] for r in sel])),
                    "min": float(np.min([r[k] for r in sel])),
                }
                for k in shape_names
            }
    return out


def run(data: Data, quick: bool = False) -> dict[str, Any]:
    clean = data.val_devices == BASE_DEVICE
    if not clean.any():
        raise ValueError(f"base device {BASE_DEVICE!r} not in {sorted(set(data.val_devices))}")
    X, y = data.X_val[clean], data.y_val[clean]
    folder_shapes = shapes(data.X_val[~clean], data.y_val[~clean], len(y))
    names = list(folder_shapes)
    phones = [BlockPhone(0, 0, 0.0), *random_block_phones(10 if quick else 30, X.shape[1])]
    out: dict[str, Any] = {"base_device": BASE_DEVICE, "big_threshold": BIG, "candidates": {}}
    for cname, cfg in CANDIDATES.items():
        pipe = HARPipeline(cfg).fit(data.train.X, data.train.y, data.train.devices)
        rows = score(pipe, phones, X, y, folder_shapes)
        summary = summarize(rows, names)
        lo = lodo(data, cfg)
        res: dict[str, Any] = {
            "lodo": lo,
            "summary": summary,
            "phones": rows,
            "config": cfg.describe(),
        }
        out["candidates"][cname] = res
        print(f"  {cname}: LODO " + " / ".join(f"{k} {100 * v:.2f}" for k, v in lo.items()))
        print(f"    {'':8s} " + " ".join(f"{n:>12s}" for n in names))
        for s, cells in summary.items():
            print(
                f"    {s:8s} "
                + " ".join(
                    f"{100 * cells[n]['mean']:5.1f}/{100 * cells[n]['min']:5.1f}" for n in names
                )
            )
    save_json("fakephones", out)
    return out
