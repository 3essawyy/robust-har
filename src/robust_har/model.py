"""The shipped model and its ``models/model.pkl`` bundle.

``LeanEnsemble`` = offset corrector -> lean preprocessor (see :mod:`robust_har.preprocess`) ->
soft vote of LightGBM (0.65) and an RBF SVM (0.35). The model is single-sample: every record is
predicted on its own, so the size or activity mix of a test folder cannot change a prediction.

The bundle is a plain pickle of ``{"format", "model", "meta"}``. Only load bundles you produced
yourself: pickle executes code on load.
"""

from __future__ import annotations

import pickle
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import sklearn
from sklearn.svm import SVC

import robust_har
from robust_har.config import MODEL_PATH
from robust_har.preprocess import (
    BLOCK_50_IDX,
    CLEAN_310_IDX,
    LeanPreprocessor,
    OffsetConfig,
    OffsetCorrector,
)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

WEIGHTS = {"lgb": 0.65, "svm": 0.35}
"""Soft-vote weights. Nested tuning inside the training device chose 0.7/0.3 and 0.6/0.4 on the
two folds; a third member (a small MLP) got weight 0 and was dropped."""
REFERENCE_DEVICE = "Device_B"
"""Device whose calibration the offset corrector learns (the first device if it is absent)."""
BUNDLE_FORMAT = 2


def make_lgb(seed: int) -> Any:
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=23,
        colsample_bytree=0.5,
        subsample=0.8,
        subsample_freq=1,
        min_child_samples=20,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )


def make_svm(seed: int) -> SVC:
    return SVC(C=100.0, kernel="rbf", gamma=0.001, probability=True, random_state=seed)


MEMBERS = {"lgb": make_lgb, "svm": make_svm}


class LeanEnsemble:
    """Offset corrector -> lean preprocessor -> weighted soft vote of LightGBM and an RBF SVM."""

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        reference: str = REFERENCE_DEVICE,
        seed: int = 42,
    ) -> None:
        self.weights = dict(weights or WEIGHTS)
        self.reference = reference
        self.seed = seed

    def fit(self, X: FloatArray, y: IntArray, devices: npt.ArrayLike | None = None) -> LeanEnsemble:
        """Fit on raw ``(n, 561)`` records; ``devices`` names each record's device."""
        dev = np.asarray(devices) if devices is not None else np.full(len(X), "train")
        names = np.unique(dev)
        ref = self.reference if self.reference in names else names[0]
        self.corrector_ = OffsetCorrector(OffsetConfig(fill_block=True)).fit(X[dev == ref])
        X = self.corrector_.transform(X)
        self.n_train_ = int(X.shape[0])
        self.pre_ = LeanPreprocessor().fit(X)
        Z = self.pre_.transform(X)
        self.classes_ = np.unique(y)
        self.members_: dict[str, Any] = {
            name: make(self.seed).fit(Z, y)
            for name, make in MEMBERS.items()
            if self.weights.get(name, 0.0) > 0.0
        }
        return self

    def predict_proba(self, X: FloatArray) -> FloatArray:
        Z = self.pre_.transform(self.corrector_.transform(X))
        probs = {
            n: np.asarray(m.predict_proba(Z), dtype=np.float64) for n, m in self.members_.items()
        }
        total = sum(self.weights.get(n, 0.0) for n in probs)
        out = sum(probs[n] * (self.weights.get(n, 0.0) / total) for n in probs)
        return np.asarray(out, dtype=np.float64)

    def predict(self, X: FloatArray) -> IntArray:
        out: IntArray = self.classes_[np.argmax(self.predict_proba(X), axis=1)]
        return out

    def predict_one(self, x: FloatArray) -> int:
        """Predict one raw ``(561,)`` record (what ``infer.py`` times)."""
        return int(self.predict(np.asarray(x, dtype=np.float64)[None, :])[0])

    @property
    def support(self) -> npt.NDArray[np.intp]:
        """The 360 raw features the model reads (0-14, 15-64 row-centred, 266-560)."""
        idx: npt.NDArray[np.intp] = np.sort(np.r_[CLEAN_310_IDX, BLOCK_50_IDX]).astype(np.intp)
        return idx

    def describe(self) -> dict[str, Any]:
        return {
            "model": "lean",
            "weights": self.weights,
            "reference": self.reference,
            "seed": self.seed,
        }


def save(model: LeanEnsemble, path: Path = MODEL_PATH, extra: dict[str, Any] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "har_version": robust_har.__version__,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "python": platform.python_version(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_train": model.n_train_,
        "n_selected_features": int(model.support.size),
        "config": model.describe(),
        **(extra or {}),
    }
    with path.open("wb") as fh:
        pickle.dump({"format": BUNDLE_FORMAT, "model": model, "meta": meta}, fh, protocol=5)
    return path


def load(path: Path = MODEL_PATH) -> tuple[LeanEnsemble, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"model not found: {path} (run python -m robust_har.train)")
    with path.open("rb") as fh:
        payload = pickle.load(fh)  # noqa: S301 - our own bundle
    if not isinstance(payload, dict) or payload.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"{path}: unsupported model bundle format")
    model = payload["model"]
    if not isinstance(model, LeanEnsemble):
        raise TypeError(f"{path}: bundle does not contain a LeanEnsemble")
    meta: dict[str, Any] = payload["meta"]
    return model, meta
