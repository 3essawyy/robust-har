"""Lever prototypes (S007). Scores pipeline variants on LODO + the EXP-009 fake phones.

Usage: uv run python -I docs/experiments/prototypes/exp010_levers.py <variant> [<variant> ...] [--quick]
Run from the repo root (data/ is read via robust_har.config paths).
"""

from __future__ import annotations

import dataclasses
import sys
import time

import numpy as np
from sklearn.feature_selection import f_classif
from sklearn.svm import SVC

from robust_har.evaluation.shift import BlockPhone, apply_block, random_block_phones
from robust_har.experiments.common import load_data
from robust_har.experiments.fakephones import BASE_DEVICE, score, shapes, summarize
from robust_har.models.final import FINAL_CONFIG
from robust_har.models.pipeline import HARPipeline
from robust_har.preprocessing import DomainStats, OffsetCorrector


# ---------------------------------------------------------------- lever 1: Sit/Stand stage 2
class SitStand(HARPipeline):
    """Binary SVM on classes 3/4 with its own ANOVA selection, applied where the main model says 3/4."""

    s2_k = 60
    s2_C = 10.0

    def fit(self, X, y, devices=None):
        super().fit(X, y, devices)
        Xc = self.correct(X)
        Z = self.reference_.transform(Xc, self.config.clip)
        m = (y == 3) | (y == 4)
        F, _ = f_classif(Z[m], y[m])
        F = np.nan_to_num(F)
        self.s2_cols = np.argsort(F)[::-1][: self.s2_k]
        self.s2 = SVC(C=self.s2_C, gamma="scale").fit(Z[m][:, self.s2_cols], y[m])
        return self

    def predict(self, X, adaptation=None):
        ad = adaptation or self.adapt(X)
        out = super().predict(X, ad)
        Xc = self.correct(X)
        lab = ad.assignment.labels
        for c in range(ad.n_devices):
            members = lab == c
            mask = members & np.isin(out, [3, 4])
            if not mask.any():
                continue
            st = (
                self.reference_
                if ad.fallback[c]
                else DomainStats.fit(Xc[members], self.config.scaling)
            )
            Z = st.transform(Xc[mask], self.config.clip)[:, self.s2_cols]
            out[mask] = self.s2.predict(Z)
        return out


def sitstand(k: int, C: float):
    return type(f"SS{k}_{C}", (SitStand,), {"s2_k": k, "s2_C": C})


# ---------------------------------------------------------------- lever 2: class-conditional corrector
class ClassOffset(HARPipeline):
    """Second correction pass: residual vs the *predicted class* center of the reference device,
    with that class's (much tighter) envelope; re-predict if the flagged residuals agree."""

    factor = 1.5
    min_flagged = 10
    mad_ratio = 0.25

    def fit(self, X, y, devices=None):
        super().fit(X, y, devices)
        names = np.unique(devices)
        ref = self.config.offset_reference if self.config.offset_reference in names else names[0]
        R, yr = self.correct(X[devices == ref]), y[devices == ref]
        self.cc = {}
        for c in np.unique(yr):
            Rc = R[yr == c]
            med = np.median(Rc, axis=0)
            env = np.percentile(np.abs(Rc - med), 99.9, axis=0)
            self.cc[int(c)] = (med, self.factor * env + 1e-6)
        return self

    def _second_pass(self, Xc, pred):
        out = Xc.copy()
        changed = np.zeros(len(Xc), bool)
        for i, (x, p) in enumerate(zip(Xc, pred)):
            med, tol = self.cc[int(p)]
            r = x - med
            fl = np.abs(r) > tol
            if fl.sum() < self.min_flagged:
                continue
            d = float(np.median(r[fl]))
            mad = float(np.median(np.abs(r[fl] - d)))
            if mad > self.mad_ratio * abs(d):
                continue
            carriers = fl & (np.abs(r - d) <= 3.0 * max(mad, 0.05 * abs(d)))
            out[i, carriers] -= d
            changed[i] = True
        return out, changed

    def predict(self, X, adaptation=None):
        pred = super().predict(X, adaptation)
        Xc = self.correct(X)
        X2, changed = self._second_pass(Xc, pred)
        if not changed.any():
            return pred
        # re-run the whole chain on the twice-corrected records (corrector is idempotent on them)
        saved, self.corrector_ = self.corrector_, None
        try:
            pred2 = super().predict(X2)
        finally:
            self.corrector_ = saved
        return pred2


# ---------------------------------------------------------------- lever 3: block augmentation
class Augment(HARPipeline):
    copies = 1
    mag = (1.0, 5.0)

    def fit(self, X, y, devices=None):
        rng = np.random.default_rng(self.config.seed + 1000)  # != harness seed 123
        Xs, ys, ds = [X], [y], [devices]
        for _ in range(self.copies):
            Xa = X.copy()
            for i in range(len(Xa)):
                w = int(rng.integers(20, 250))
                s = int(rng.integers(0, X.shape[1] - w))
                Xa[i, s : s + w] += rng.choice([-1.0, 1.0]) * rng.uniform(*self.mag)
            Xs.append(Xa)
            ys.append(y)
            ds.append(devices)
        return super().fit(np.vstack(Xs), np.concatenate(ys), np.concatenate(ds))


def augment(copies: int, lo: float, hi: float):
    return type(f"Aug{copies}_{lo}_{hi}", (Augment,), {"copies": copies, "mag": (lo, hi)})


# ---------------------------------------------------------------- lever 4: contiguous block fill
class FillCorrector(OffsetCorrector):
    """Same detection; the carriers become the whole span [first, last] carrier, because device
    offsets are contiguous blocks (EXP-008) and wide-spread features inside the block are missed."""

    def offset_of(self, x):
        d, carriers = super().offset_of(x)
        if d == 0.0 or not carriers.any():
            return d, carriers
        idx = np.flatnonzero(carriers)
        span = np.zeros_like(carriers)
        span[idx[0] : idx[-1] + 1] = True
        return d, span


class Fill(HARPipeline):
    def fit(self, X, y, devices=None):
        super().fit(X, y, devices)
        old = self.corrector_
        self.corrector_ = FillCorrector(old.config)
        self.corrector_.center_, self.corrector_.tolerance_ = old.center_, old.tolerance_
        return self


def fill_gate(g: float):
    cfg = dataclasses.replace(FINAL_CONFIG, gate=g)

    class FG(Fill):
        def __init__(self, config=None):
            super().__init__(cfg)

    return FG


VARIANTS = {
    "fill": Fill,
    "fill_g15": fill_gate(0.15),
    "fill_g20": fill_gate(0.2),
    "baseline": HARPipeline,
    "ss60_C10": sitstand(60, 10.0),
    "ss30_C10": sitstand(30, 10.0),
    "ss120_C10": sitstand(120, 10.0),
    "ss60_C100": sitstand(60, 100.0),
    "cc": ClassOffset,
    "aug_small": augment(1, 1.0, 5.0),
    "aug_all": augment(1, 1.0, 15.0),
}


def lodo(data, cls):
    full = data.full
    res = {}
    for held in full.device_names:
        tr, te = full.devices != held, full.devices == held
        p = cls(FINAL_CONFIG).fit(full.X[tr], full.y[tr], full.devices[tr])
        res[held] = float((p.predict(full.X[te]) == full.y[te]).mean())
    res["mean"] = float(np.mean(list(res.values())))
    return res


def main():
    quick = "--quick" in sys.argv
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    data = load_data()
    clean = data.val_devices == BASE_DEVICE
    X, y = data.X_val[clean], data.y_val[clean]
    fs = shapes(data.X_val[~clean], data.y_val[~clean], len(y))
    phones = [BlockPhone(0, 0, 0.0), *random_block_phones(10 if quick else 30, X.shape[1])]
    for n in names:
        cls = VARIANTS[n]
        t = time.time()
        pipe = cls(FINAL_CONFIG).fit(data.train.X, data.train.y, data.train.devices)
        s = summarize(score(pipe, phones, X, y, fs), list(fs))
        lo = lodo(data, cls)
        print(f"\n== {n}  LODO A {100*lo['Device_A']:.2f}  B {100*lo['Device_B']:.2f}  "
              f"mean {100*lo['mean']:.2f}   ({time.time()-t:.0f}s)")
        print("  " + " ".join(f"{k:>12s}" for k in ["", *fs]))
        for st, cells in s.items():
            print(f"  {st:>12s} " + " ".join(
                f"{100*cells[k]['mean']:5.1f}/{100*cells[k]['min']:5.1f}" for k in fs))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
