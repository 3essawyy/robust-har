"""Single-sample robust preprocessing for 561-feature HAR telemetry."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

CLEAN_310_IDX = np.r_[0:15, 266:561]
BLOCK_50_IDX = np.r_[15:65]


class RobustHARPreprocessor(BaseEstimator, TransformerMixin):
    """Single-sample 360-feature HAR preprocessor with offset & OOB guards.

    Slices the 310 clean features (0-14, 266-560) and the 50 offset-affected
    features (15-64), permanently dropping the spurious 65-265 noise block.
    Row-centers block 15-64 per sample, standardizes with a training-fitted
    StandardScaler, and neutralizes any out-of-bounds or non-finite entries
    to 0.0 in standardized space.
    """

    def __init__(
        self,
        clean_oob_thresh: float = 1.05,
        blk_centered_oob_thresh: float = 2.05,
        blk_std_thresh: float = 1.05,
    ) -> None:
        self.clean_oob_thresh = clean_oob_thresh
        self.blk_centered_oob_thresh = blk_centered_oob_thresh
        self.blk_std_thresh = blk_std_thresh

    def _extract_and_mask(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
            finite_mask = ~blk_nonfinite
            counts = np.maximum(finite_mask.sum(axis=1, keepdims=True), 1)
            X_blk_zero = np.where(finite_mask, X_blk, 0.0)
            blk_mean = X_blk_zero.sum(axis=1, keepdims=True) / counts
            blk_centered = np.where(finite_mask, X_blk_zero - blk_mean, 0.0)
            blk_var = (np.where(finite_mask, blk_centered, 0.0) ** 2).sum(
                axis=1, keepdims=True
            ) / counts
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

        features_360 = np.hstack([X_clean_safe, blk_centered])
        oob_mask = np.hstack([oob_clean, oob_blk])
        return features_360, oob_mask

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> RobustHARPreprocessor:
        features_360, _ = self._extract_and_mask(X)
        self.scaler_ = StandardScaler()
        self.scaler_.fit(features_360)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        features_360, oob_mask = self._extract_and_mask(X)
        Z = self.scaler_.transform(features_360)
        if np.any(oob_mask):
            Z[oob_mask] = 0.0
        return Z
