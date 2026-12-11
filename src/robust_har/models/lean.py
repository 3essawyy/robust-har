"""The "lean" single-sample pipeline (the shipped model family).

A team member's independent single-sample design, integrated here with the same indices,
thresholds, hyper-parameters and seeds as the original; it is always trained from source.

Pipeline (one record at a time, no test-folder statistics)::

    raw (561,) --keep 0-14 + 266-560, row-centre 15-64, drop 65-265--> 360 features
               --z-score (training stats)--> zero every out-of-bounds entry (OOB guard)
               --> soft vote of LightGBM + residual MLP + RBF SVM

The block indices were read off Device_A / Device_B in the exploratory analysis (dropped block
65-265, offset-carrying block 15-64). The MLP is trained with PyTorch (``research`` extra) and
predicts in pure NumPy, so inference needs only NumPy, scikit-learn and LightGBM.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from robust_har.preprocessing import OffsetConfig, OffsetCorrector

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

CLEAN_310_IDX = np.r_[0:15, 266:561]
BLOCK_50_IDX = np.r_[15:65]
TRIGGERS = ("count", "block")
"""When the OOB-adaptive ensemble switches weights (see :class:`LeanEnsemble`)."""


class LeanPreprocessor(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """360-feature single-sample preprocessor with offset and OOB guards."""

    def __init__(
        self,
        clean_oob_thresh: float = 1.05,
        blk_centered_oob_thresh: float = 2.05,
        blk_std_thresh: float = 1.05,
    ) -> None:
        self.clean_oob_thresh = clean_oob_thresh
        self.blk_centered_oob_thresh = blk_centered_oob_thresh
        self.blk_std_thresh = blk_std_thresh

    def extract_and_mask(self, X: FloatArray) -> tuple[FloatArray, npt.NDArray[np.bool_]]:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != 561:
            raise ValueError(f"Expected 561 features, got {arr.shape[1]}")
        X_clean = arr[:, CLEAN_310_IDX]
        X_blk = arr[:, BLOCK_50_IDX]
        clean_nonfinite = ~np.isfinite(X_clean)
        X_clean_safe = np.where(clean_nonfinite, 0.0, X_clean)
        blk_nonfinite = ~np.isfinite(X_blk)
        if np.any(blk_nonfinite):
            finite = ~blk_nonfinite
            counts = np.maximum(finite.sum(axis=1, keepdims=True), 1)
            X_blk_zero = np.where(finite, X_blk, 0.0)
            blk_mean = X_blk_zero.sum(axis=1, keepdims=True) / counts
            blk_centered = np.where(finite, X_blk_zero - blk_mean, 0.0)
            blk_var = (np.where(finite, blk_centered, 0.0) ** 2).sum(axis=1, keepdims=True) / counts
            blk_std = np.sqrt(blk_var)
        else:
            blk_mean = X_blk.mean(axis=1, keepdims=True)
            blk_centered = X_blk - blk_mean
            blk_std = np.std(blk_centered, axis=1, keepdims=True)
        oob_clean = clean_nonfinite | (np.abs(X_clean_safe) > self.clean_oob_thresh)
        oob_blk = (
            blk_nonfinite
            | (np.abs(blk_centered) > self.blk_centered_oob_thresh)
            | (blk_std > self.blk_std_thresh)
        )
        return np.hstack([X_clean_safe, blk_centered]), np.hstack([oob_clean, oob_blk])

    def fit(self, X: FloatArray, y: IntArray | None = None) -> LeanPreprocessor:
        features, _ = self.extract_and_mask(X)
        self.scaler_ = StandardScaler().fit(features)
        return self

    def transform_with_mask(self, X: FloatArray) -> tuple[FloatArray, npt.NDArray[np.bool_]]:
        features, oob = self.extract_and_mask(X)
        Z = self.scaler_.transform(features)
        Z[oob] = 0.0
        return Z, oob

    def transform(self, X: FloatArray) -> FloatArray:
        return self.transform_with_mask(X)[0]


# ---------------------------------------------------------------------------- residual MLP
def _silu(x: FloatArray) -> FloatArray:
    out: FloatArray = x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    return out


def _layer_norm(x: FloatArray, w: FloatArray, b: FloatArray, eps: float = 1e-5) -> FloatArray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    out: FloatArray = ((x - mean) / np.sqrt(var + eps)) * w + b
    return out


def _softmax(logits: FloatArray) -> FloatArray:
    e = np.exp(np.clip(logits - logits.max(axis=-1, keepdims=True), -60.0, 60.0))
    out: FloatArray = e / e.sum(axis=-1, keepdims=True)
    return out


class NumpyResidualMLP(BaseEstimator, ClassifierMixin):  # type: ignore[misc]
    """LayerNorm residual MLP trained with PyTorch (random contiguous block masking as
    augmentation), exported to NumPy for inference."""

    def __init__(
        self,
        hidden1: int = 256,
        hidden2: int = 128,
        dropout: float = 0.30,
        lr: float = 1.5e-3,
        weight_decay: float = 1e-2,
        epochs: int = 80,
        batch_size: int = 128,
        label_smoothing: float = 0.05,
        mask_prob: float = 0.30,
        mask_max_len: int = 60,
        random_state: int = 42,
    ) -> None:
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.label_smoothing = label_smoothing
        self.mask_prob = mask_prob
        self.mask_max_len = mask_max_len
        self.random_state = random_state

    def fit(self, X: FloatArray, y: IntArray) -> NumpyResidualMLP:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(y_arr)
        n_classes, in_dim = len(self.classes_), X_arr.shape[1]
        h1, h2, p = self.hidden1, self.hidden2, self.dropout

        class _ResMLP(nn.Module):  # type: ignore[misc,unused-ignore]  # Any without torch (CI)
            def __init__(self) -> None:
                super().__init__()
                self.fc1, self.ln1, self.drop1 = (
                    nn.Linear(in_dim, h1),
                    nn.LayerNorm(h1),
                    nn.Dropout(p),
                )
                self.fc_res, self.ln_res = nn.Linear(h1, h1), nn.LayerNorm(h1)
                self.drop_res = nn.Dropout(p)
                self.fc2, self.ln2, self.drop2 = nn.Linear(h1, h2), nn.LayerNorm(h2), nn.Dropout(p)
                self.head, self.act = nn.Linear(h2, n_classes), nn.SiLU()

            def forward(self, x: Any) -> Any:
                h = self.drop1(self.act(self.ln1(self.fc1(x))))
                h = h + self.drop_res(self.act(self.ln_res(self.fc_res(h))))
                h = self.drop2(self.act(self.ln2(self.fc2(h))))
                return self.head(h)

        net = _ResMLP()
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_arr)),
            batch_size=self.batch_size,
            shuffle=True,
        )
        net.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                if self.mask_prob > 0.0 and rng.random() < self.mask_prob:
                    width = int(rng.integers(1, min(self.mask_max_len, in_dim) + 1))
                    start = int(rng.integers(0, in_dim - width + 1))
                    xb = xb.clone()
                    xb[:, start : start + width] = 0.0
                opt.zero_grad()
                loss = loss_fn(net(xb), yb)
                loss.backward()
                opt.step()
            sched.step()
        net.eval()
        sd = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in net.state_dict().items()}
        self.weights_ = {
            "fc1_w": sd["fc1.weight"].T,
            "fc1_b": sd["fc1.bias"],
            "ln1_w": sd["ln1.weight"],
            "ln1_b": sd["ln1.bias"],
            "fc_res_w": sd["fc_res.weight"].T,
            "fc_res_b": sd["fc_res.bias"],
            "ln_res_w": sd["ln_res.weight"],
            "ln_res_b": sd["ln_res.bias"],
            "fc2_w": sd["fc2.weight"].T,
            "fc2_b": sd["fc2.bias"],
            "ln2_w": sd["ln2.weight"],
            "ln2_b": sd["ln2.bias"],
            "head_w": sd["head.weight"].T,
            "head_b": sd["head.bias"],
        }
        return self

    def predict_proba(self, X: FloatArray) -> FloatArray:
        w = self.weights_
        h = _silu(_layer_norm(np.asarray(X) @ w["fc1_w"] + w["fc1_b"], w["ln1_w"], w["ln1_b"]))
        h = h + _silu(_layer_norm(h @ w["fc_res_w"] + w["fc_res_b"], w["ln_res_w"], w["ln_res_b"]))
        h = _silu(_layer_norm(h @ w["fc2_w"] + w["fc2_b"], w["ln2_w"], w["ln2_b"]))
        return _softmax(h @ w["head_w"] + w["head_b"])

    def predict(self, X: FloatArray) -> IntArray:
        out: IntArray = self.classes_[np.argmax(self.predict_proba(X), axis=1)]
        return out


# ---------------------------------------------------------------------------- members
def make_lgb(seed: int = 42) -> Any:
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


def make_mlp(seed: int = 42) -> NumpyResidualMLP:
    return NumpyResidualMLP(mask_prob=0.30, random_state=seed)


def make_svm(seed: int = 42) -> SVC:
    return SVC(C=100.0, kernel="rbf", gamma=0.001, probability=True, random_state=seed)


MEMBERS = {"lgb": make_lgb, "mlp": make_mlp, "svm": make_svm}


class SoftVote(BaseEstimator, ClassifierMixin):  # type: ignore[misc]
    """Weighted soft vote of the lean members on already-preprocessed features, so the ensemble can
    sit behind *our* front end (zoo name ``soft_vote``). Zero-weight members are not trained."""

    def __init__(self, weights: dict[str, float] | None = None, seed: int = 42) -> None:
        self.weights = weights
        self.seed = seed

    def fit(self, X: FloatArray, y: IntArray) -> SoftVote:
        w = self.weights or LGB_SVM  # default without the MLP: no PyTorch needed
        self.classes_ = np.unique(y)
        self.members_ = {n: MEMBERS[n](self.seed).fit(X, y) for n in MEMBERS if w.get(n, 0.0) > 0.0}
        return self

    def predict_proba(self, X: FloatArray) -> FloatArray:
        w = self.weights or LGB_SVM
        total = sum(w[n] for n in self.members_)
        out = sum(np.asarray(m.predict_proba(X)) * (w[n] / total) for n, m in self.members_.items())
        return np.asarray(out, dtype=np.float64)

    def predict(self, X: FloatArray) -> IntArray:
        out: IntArray = self.classes_[np.argmax(self.predict_proba(X), axis=1)]
        return out


class LeanEnsemble:
    """Preprocessor + soft vote of the named members.

    ``weights`` are the clean-record weights; with ``oob_weights`` set, records the trigger
    flags use those instead (the OOB-adaptive variant; without them it is a static weighted soft
    vote). Members with zero weight in both are not trained. ``trigger``:

    * ``"count"``: at least ``oob_thresh`` OOB entries anywhere in the record;
    * ``"block"``: the whole row-centred block 15-64 is masked (its spread exceeded the guard),
      so offsets on the clean features alone never shift the weights.
    The ``devices`` argument of :meth:`fit` is accepted for the experiment harness and ignored.
    """

    def __init__(
        self,
        weights: dict[str, float],
        oob_weights: dict[str, float] | None = None,
        oob_thresh: int = 15,
        seed: int = 42,
        mlp_seed: int | None = None,
        offset_correction: bool = False,
        offset_reference: str = "Device_B",
        trigger: str = "count",
    ) -> None:
        if trigger not in TRIGGERS:
            raise ValueError(f"trigger must be one of {TRIGGERS}, got {trigger!r}")
        self.trigger = trigger
        self.weights = weights
        self.oob_weights = oob_weights
        self.oob_thresh = oob_thresh
        self.seed = seed
        self.mlp_seed = seed if mlp_seed is None else mlp_seed
        self.offset_correction = offset_correction
        """Run the adaptive SVM's per-sample offset corrector (block fill) first."""
        self.offset_reference = offset_reference

    @property
    def member_names(self) -> list[str]:
        both = dict(self.weights) | (self.oob_weights or {})
        return [n for n in MEMBERS if both.get(n, 0.0) > 0.0 or self.weights.get(n, 0.0) > 0.0]

    def fit(self, X: FloatArray, y: IntArray, devices: npt.ArrayLike | None = None) -> LeanEnsemble:
        self.corrector_: OffsetCorrector | None = None
        if self.offset_correction:
            dev = np.asarray(devices) if devices is not None else np.full(len(X), "train")
            names = np.unique(dev)
            ref = self.offset_reference if self.offset_reference in names else names[0]
            self.corrector_ = OffsetCorrector(OffsetConfig(fill_block=True)).fit(X[dev == ref])
            X = self.corrector_.transform(X)
        self.n_train_seen_ = int(X.shape[0])
        self.pre_ = LeanPreprocessor().fit(X)
        Z = self.pre_.transform(X)
        self.classes_ = np.unique(y)
        self.members_: dict[str, Any] = {}
        for name in self.member_names:
            seed = self.mlp_seed if name == "mlp" else self.seed
            self.members_[name] = MEMBERS[name](seed).fit(Z, y)
        return self

    def member_proba(self, X: FloatArray) -> tuple[dict[str, FloatArray], npt.NDArray[np.bool_]]:
        """Each member's class probabilities and each record's OOB mask (360 columns)."""
        if self.corrector_ is not None:
            X = self.corrector_.transform(X)
        Z, oob = self.pre_.transform_with_mask(X)
        probs = {
            n: np.asarray(m.predict_proba(Z), dtype=np.float64) for n, m in self.members_.items()
        }
        return probs, oob

    @staticmethod
    def _vote(probs: dict[str, FloatArray], w: dict[str, float]) -> FloatArray:
        total = sum(w.get(n, 0.0) for n in probs)
        out = sum(probs[n] * (w.get(n, 0.0) / total) for n in probs)
        return np.asarray(out, dtype=np.float64)

    def predict_proba(self, X: FloatArray) -> FloatArray:
        probs, oob = self.member_proba(X)
        p = self._vote(probs, self.weights)
        if self.oob_weights is not None:
            is_oob = self.shifted(oob)
            if is_oob.any():
                p[is_oob] = self._vote(probs, self.oob_weights)[is_oob]
        return p

    def shifted(self, oob: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
        """Records that get the OOB weights, from their 360-column OOB mask."""
        # bundles pickled before the trigger option existed have no attribute: "count"
        if getattr(self, "trigger", "count") == "block":
            out: npt.NDArray[np.bool_] = oob[:, len(CLEAN_310_IDX) :].all(axis=1)
        else:
            out = oob.sum(axis=1) >= self.oob_thresh
        return out

    def predict(self, X: FloatArray, adaptation: LeanAdaptation | None = None) -> IntArray:
        out: IntArray = self.classes_[np.argmax(self.predict_proba(X), axis=1)]
        return out

    # ---------------------------------------------------- shipped-model interface
    # The inference path (inference/predictor.py, infer.py, app.py) drives a pipeline through
    # adapt() once per folder and predict_one() per record, as for HARPipeline. This model
    # needs no folder statistics, so adapt() only records the folder size.
    @classmethod
    def from_config(cls, config: LeanConfig) -> LeanEnsemble:
        return cls(
            dict(config.weights),
            oob_weights=dict(config.oob_weights) if config.oob_weights else None,
            oob_thresh=config.oob_thresh,
            seed=config.seed,
            offset_correction=config.offset_correction,
            offset_reference=config.offset_reference,
            trigger=config.trigger,
        )

    @property
    def config(self) -> LeanConfig:
        return LeanConfig(
            weights=dict(self.weights),
            oob_weights=dict(self.oob_weights) if self.oob_weights else None,
            oob_thresh=self.oob_thresh,
            seed=self.seed,
            offset_correction=self.offset_correction,
            offset_reference=self.offset_reference,
            trigger=getattr(self, "trigger", "count"),
        )

    @property
    def n_train_(self) -> int:
        return int(getattr(self, "n_train_seen_", 0))

    @property
    def support(self) -> npt.NDArray[np.intp]:
        """The 360 raw features the model reads (0-14, 15-64 row-centred, 266-560)."""
        idx: npt.NDArray[np.intp] = np.sort(np.r_[CLEAN_310_IDX, BLOCK_50_IDX]).astype(np.intp)
        return idx

    def adapt(self, X: FloatArray) -> LeanAdaptation:
        return LeanAdaptation(n_records=int(np.asarray(X).shape[0]))

    def predict_one(self, x: FloatArray, adaptation: Any = None) -> int:
        """Predict one raw ``(561,)`` record (what ``infer.py`` times)."""
        return int(self.predict(np.asarray(x, dtype=np.float64)[None, :])[0])


@dataclass(frozen=True)
class LeanAdaptation:
    """Folder-level state for the inference loop: none is needed (single-sample model)."""

    n_records: int
    n_devices: int = 1


@dataclass(frozen=True)
class LeanConfig:
    """A named, reproducible LeanEnsemble configuration (release configs, models/final.py)."""

    weights: Mapping[str, float]
    oob_weights: Mapping[str, float] | None = None
    oob_thresh: int = 15
    seed: int = 42
    offset_correction: bool = True
    offset_reference: str = "Device_B"
    trigger: str = "count"

    @property
    def needs_torch(self) -> bool:
        """True when the MLP is a member (PyTorch is needed to *train*, not to predict)."""
        w = dict(self.weights) | dict(self.oob_weights or {})
        return w.get("mlp", 0.0) > 0.0

    def describe(self) -> dict[str, Any]:
        return {
            "model": "lean",
            "weights": dict(self.weights),
            "oob_weights": dict(self.oob_weights) if self.oob_weights else None,
            "oob_thresh": self.oob_thresh,
            "seed": self.seed,
            "offset_correction": self.offset_correction,
            "offset_reference": self.offset_reference,
            "trigger": self.trigger,
        }


# Named weight sets of the lean ensemble
STATIC_3 = {"lgb": 0.50, "mlp": 0.10, "svm": 0.40}
"""Static three-member weights (tuned on LODO out-of-fold probabilities)."""
LGB_MLP_55 = {"lgb": 0.55, "mlp": 0.45}
LGB_SVM = {"lgb": 0.65, "svm": 0.35}
"""No MLP: nested tuning (inside the training device) chose lgb/svm 0.7/0.3 and 0.6/0.4."""
OOB_CODE = {"lgb": 0.45, "mlp": 0.55, "svm": 0.00}
"""OOB weights of the adaptive variant."""
OOB_JSON = {"lgb": 0.20, "mlp": 0.70, "svm": 0.10}
"""Alternative OOB weights (MLP-heavy)."""
