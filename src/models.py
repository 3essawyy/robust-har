"""Model builders, pure-NumPy Residual MLP, ensemble wrapper, and data loaders."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.preprocess import RobustHARPreprocessor


def build_baseline_svm_pipeline(C: float = 50.0, gamma: str | float = "scale") -> Pipeline:
    """Create the Phase 1 baseline pipeline: RobustHARPreprocessor + RBF-SVM."""
    return Pipeline(
        [
            ("preprocess", RobustHARPreprocessor()),
            ("clf", SVC(C=C, kernel="rbf", gamma=gamma)),
        ]
    )


def build_final_ensemble_pipeline() -> Pipeline:
    """Create the Phase 3 winning ensemble: single RobustHARPreprocessor + LGB/MLP/SVM."""
    from lightgbm import LGBMClassifier

    ensemble = WeightedSoftEnsemble(
        estimators=[
            (
                "lgb",
                LGBMClassifier(
                    n_estimators=400,
                    learning_rate=0.05,
                    num_leaves=23,
                    colsample_bytree=0.5,
                    subsample=0.8,
                    subsample_freq=1,
                    min_child_samples=20,
                    reg_lambda=1.0,
                    random_state=42,
                    n_jobs=1,
                    verbose=-1,
                ),
                0.50,
            ),
            ("mlp", NumpyResidualMLP(mask_prob=0.30, random_state=42), 0.10),
            (
                "svm",
                SVC(C=100.0, kernel="rbf", gamma=0.001, probability=True, random_state=42),
                0.40,
            ),
        ]
    )
    return Pipeline([("preprocess", RobustHARPreprocessor()), ("clf", ensemble)])


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _layer_norm(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(np.clip(shifted, -60.0, 60.0))
    return exp / exp.sum(axis=-1, keepdims=True)


class NumpyResidualMLP(BaseEstimator, ClassifierMixin):
    """Zero-PyTorch-dependency LayerNorm Residual MLP for fast CPU inference."""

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

    def fit(self, X: np.ndarray, y: np.ndarray) -> NumpyResidualMLP:
        """Train with PyTorch, then export weights to pure NumPy arrays."""
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(y_arr)
        n_classes = len(self.classes_)
        in_dim = X_arr.shape[1]

        class _ResMLP(nn.Module):
            def __init__(self_m) -> None:
                super().__init__()
                self_m.fc1 = nn.Linear(in_dim, self.hidden1)
                self_m.ln1 = nn.LayerNorm(self.hidden1)
                self_m.drop1 = nn.Dropout(self.dropout)

                self_m.fc_res = nn.Linear(self.hidden1, self.hidden1)
                self_m.ln_res = nn.LayerNorm(self.hidden1)
                self_m.drop_res = nn.Dropout(self.dropout)

                self_m.fc2 = nn.Linear(self.hidden1, self.hidden2)
                self_m.ln2 = nn.LayerNorm(self.hidden2)
                self_m.drop2 = nn.Dropout(self.dropout)

                self_m.head = nn.Linear(self.hidden2, n_classes)
                self_m.act = nn.SiLU()

            def forward(self_m, x: torch.Tensor) -> torch.Tensor:
                h = self_m.drop1(self_m.act(self_m.ln1(self_m.fc1(x))))
                h = h + self_m.drop_res(self_m.act(self_m.ln_res(self_m.fc_res(h))))
                h = self_m.drop2(self_m.act(self_m.ln2(self_m.fc2(h))))
                return self_m.head(h)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = _ResMLP().to(device)
        opt = torch.optim.AdamW(
            net.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)

        ds = TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_arr))
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        net.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                xb = xb.to(device)
                yb = yb.to(device)
                if self.mask_prob > 0.0 and rng.random() < self.mask_prob:
                    width = int(rng.integers(1, min(self.mask_max_len, in_dim) + 1))
                    start = int(rng.integers(0, in_dim - width + 1))
                    xb = xb.clone()
                    xb[:, start : start + width] = 0.0

                opt.zero_grad()
                out = net(xb)
                loss = loss_fn(out, yb)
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

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        x = np.asarray(X, dtype=np.float64)
        w = self.weights_
        h = _silu(_layer_norm(x @ w["fc1_w"] + w["fc1_b"], w["ln1_w"], w["ln1_b"]))
        h = h + _silu(
            _layer_norm(h @ w["fc_res_w"] + w["fc_res_b"], w["ln_res_w"], w["ln_res_b"])
        )
        h = _silu(_layer_norm(h @ w["fc2_w"] + w["fc2_b"], w["ln2_w"], w["ln2_b"]))
        logits = h @ w["head_w"] + w["head_b"]
        return _softmax(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class WeightedSoftEnsemble(BaseEstimator, ClassifierMixin):
    """Weighted soft-voting ensemble over pre-configured (name, estimator, weight) tuples."""

    def __init__(self, estimators: list[tuple[str, Any, float]]) -> None:
        self.estimators = estimators

    def fit(self, X: np.ndarray, y: np.ndarray) -> WeightedSoftEnsemble:
        self.classes_ = np.unique(y)
        self.fitted_estimators_: list[tuple[str, Any, float]] = []
        for name, est, weight in self.estimators:
            fitted = est.fit(X, y)
            self.fitted_estimators_.append((name, fitted, weight))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        total_weight = sum(w for _, _, w in self.fitted_estimators_)
        prob_sum = None
        for _, est, w in self.fitted_estimators_:
            p = est.predict_proba(X) * (w / total_weight)
            prob_sum = p if prob_sum is None else (prob_sum + p)
        return prob_sum

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class OOBAdaptiveEnsemble(BaseEstimator, ClassifierMixin):
    """Single-sample OOB-adaptive soft-voting ensemble over 561-feature inputs."""

    def __init__(
        self,
        estimators: list[tuple[str, Any, float, float]],
        blk_mask_min: int = 50,
    ) -> None:
        # Each tuple: (name, estimator, clean_weight, blocked_weight)
        self.estimators = estimators
        self.blk_mask_min = blk_mask_min

    def fit(self, X: np.ndarray, y: np.ndarray) -> OOBAdaptiveEnsemble:
        self.preprocess_ = RobustHARPreprocessor()
        Z = self.preprocess_.fit_transform(X)
        self.classes_ = np.unique(y)
        self.fitted_estimators_: list[tuple[str, Any, float, float]] = []
        for name, est, w_clean, w_oob in self.estimators:
            fitted = est.fit(Z, y)
            self.fitted_estimators_.append((name, fitted, w_clean, w_oob))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        features_360, oob_mask = self.preprocess_._extract_and_mask(X)
        Z = self.preprocess_.scaler_.transform(features_360)
        if np.any(oob_mask):
            Z[oob_mask] = 0.0
        # Trigger only when the offset-recovered 15-64 block (z-cols 310..359) is
        # fully neutralized by the block-std/OOB guard.
        blk_masked = oob_mask[:, 310:].sum(axis=1) >= self.blk_mask_min
        is_oob = blk_masked[:, None]

        clean_total = sum(wc for _, _, wc, _ in self.fitted_estimators_)
        oob_total = sum(wo for _, _, _, wo in self.fitted_estimators_)

        prob_sum = None
        for _, est, wc, wo in self.fitted_estimators_:
            w = np.where(is_oob, wo / oob_total, wc / clean_total)
            p = est.predict_proba(Z) * w
            prob_sum = p if prob_sum is None else (prob_sum + p)
        return prob_sum

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


def build_oob_adaptive_ensemble_pipeline(blk_mask_min: int = 50) -> OOBAdaptiveEnsemble:
    """LGB+MLP+SVM ensemble that shifts weight to the MLP only when block 15-64 is masked."""
    from lightgbm import LGBMClassifier

    return OOBAdaptiveEnsemble(
        estimators=[
            (
                "lgb",
                LGBMClassifier(
                    n_estimators=400,
                    learning_rate=0.05,
                    num_leaves=23,
                    colsample_bytree=0.5,
                    subsample=0.8,
                    subsample_freq=1,
                    min_child_samples=20,
                    reg_lambda=1.0,
                    random_state=42,
                    n_jobs=1,
                    verbose=-1,
                ),
                0.50,
                0.45,
            ),
            ("mlp", NumpyResidualMLP(mask_prob=0.30, random_state=42), 0.10, 0.55),
            (
                "svm",
                SVC(C=100.0, kernel="rbf", gamma=0.001, probability=True, random_state=42),
                0.40,
                0.00,
            ),
        ],
        blk_mask_min=blk_mask_min,
    )


def load_device_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a Device_A/Device_B train_data.csv without requiring pandas."""
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        if "target" not in header:
            raise ValueError(f"Expected 'target' column in {csv_path}")
        target_idx = header.index("target")
        feat_indices = [i for i in range(len(header)) if i != target_idx]
        if len(feat_indices) != 561:
            raise ValueError(
                f"Expected 561 feature columns in {csv_path}, got {len(feat_indices)}"
            )

    raw = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=np.float64)
    X = raw[:, feat_indices]
    y = raw[:, target_idx].astype(np.int64)
    return X, y
