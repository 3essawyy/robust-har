"""Front end of the model: per-sample offset correction, then the lean preprocessor.

**Offset corrector.** The device effect in the data is a *shared constant offset on a block of
features*. For one raw record ``x`` the corrector

1. computes the residual to the reference device, ``r = x - median_train``;
2. flags the features whose residual is larger than anything seen in training
   (``|r_j| > k * envelope_j``): the activity cannot explain a value there;
3. if at least ``min_flagged`` features are flagged and their residuals agree (small median
   absolute deviation), subtracts the median residual from the features that carry it, and
   (``fill_block``) from the whole contiguous span between the first and last carrier.

Isolated spikes do not agree with each other and are left alone. No batch is needed, so tiny or
single-activity test folders are safe.

**Lean preprocessor.** Keeps features 0-14 and 266-560, row-centres 15-64 (cancels a constant
offset on that block), drops the noisy block 65-265, z-scores with training statistics and zeroes
every out-of-bounds (OOB) entry, so a value the training data never produced cannot steer the
classifiers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

# Feature groups (0-based). 65-265 is in neither list, so it is dropped.
CLEAN_310_IDX = np.r_[0:15, 266:561]
"""Features used as they are (the device offset never reaches them in the data)."""
BLOCK_50_IDX = np.r_[15:65]
"""Features used row-centred."""


@dataclass(frozen=True)
class OffsetConfig:
    envelope_factor: float = 1.5
    """A residual is flagged when it exceeds this multiple of the training envelope."""
    envelope_percentile: float = 99.9
    min_flagged: int = 5
    max_mad_ratio: float = 0.25
    """Flagged residuals count as one shared offset if MAD <= ratio * |median|."""
    fill_block: bool = False
    """Correct the whole span from the first to the last carrier. Device
    offsets are contiguous blocks, and features with a wide natural spread inside the block
    are never flagged, so without the fill they keep the offset."""
    fill_min_density: float = 0.5
    """Fill only when the carriers already cover at least this share of their span (a block).
    Scattered carriers (generic or drifting devices) stay as they are."""


class OffsetCorrector:
    """Per-sample removal of a shared device offset (see the module docstring)."""

    def __init__(self, config: OffsetConfig | None = None) -> None:
        self.config = config or OffsetConfig()
        # Both are learned in fit(): one number per feature (561 each).
        self.center_: FloatArray | None = None
        self.tolerance_: FloatArray | None = None

    def fit(self, X: FloatArray) -> OffsetCorrector:
        """Learn the reference calibration (per-feature median and envelope) from one device."""
        # X holds the reference device's records only (rows = records, columns = features).
        # Missing or infinite values become 0 so they cannot break the statistics.
        Xf = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        # Typical value of each feature: median down each column.
        center = np.median(Xf, axis=0)
        # How far normal records reach from that median (99.9% are closer).
        envelope = np.percentile(np.abs(Xf - center), self.config.envelope_percentile, axis=0)
        self.center_ = center.astype(np.float64)
        # Flagging limit: envelope plus slack. 1e-6 keeps it above zero.
        self.tolerance_ = (self.config.envelope_factor * envelope + 1e-6).astype(np.float64)
        return self

    def offset_of(self, x: FloatArray) -> tuple[float, npt.NDArray[np.bool_]]:
        """Shared offset of one record and the mask of features that carry it (0.0 if none)."""
        if self.center_ is None or self.tolerance_ is None:
            raise RuntimeError("OffsetCorrector.fit must be called first")
        cfg = self.config
        # x is one record. r is its gap from the reference device, feature by feature.
        r = x - self.center_
        r = np.where(np.isfinite(r), r, 0.0)
        # Each feature is judged against its own limit.
        flagged = np.abs(r) > self.tolerance_
        none = np.zeros(x.shape[0], dtype=np.bool_)
        # Check 1: a few odd values are not a device offset.
        if int(flagged.sum()) < cfg.min_flagged:
            return 0.0, none
        rf = r[flagged]
        # The offset estimate: the middle gap of the flagged features.
        delta = float(np.median(rf))
        # Check 2: a device offset is shared, so the gaps must be close together.
        # Widely different gaps mean noise, and the record is left as it is.
        mad = float(np.median(np.abs(rf - delta)))
        if mad > cfg.max_mad_ratio * abs(delta):
            return 0.0, none
        # Carriers: flagged features whose gap is near delta.
        carriers = flagged & (np.abs(r - delta) <= 3.0 * max(mad, 0.05 * abs(delta)))
        # Block fill: shifted features with a wide natural spread are not flagged, so
        # take the whole stretch, but only if carriers already cover enough of it.
        if cfg.fill_block and carriers.any():
            idx = np.flatnonzero(carriers)
            span = idx[-1] - idx[0] + 1
            if idx.size >= cfg.fill_min_density * span:
                carriers = np.zeros_like(carriers)
                carriers[idx[0] : idx[-1] + 1] = True
        return delta, carriers

    def transform_one(self, x: FloatArray) -> FloatArray:
        delta, carriers = self.offset_of(x)
        if delta == 0.0:
            return x
        # Copy first: the caller's record must not change.
        out = x.copy()
        out[carriers] -= delta
        return out

    def transform(self, X: FloatArray) -> FloatArray:
        if self.center_ is None or self.tolerance_ is None:
            raise RuntimeError("OffsetCorrector.fit must be called first")
        out: FloatArray = np.array(X, dtype=np.float64, copy=True)
        # only records with enough flagged features can carry an offset
        # Shortcut: records with too few flags are skipped without further work.
        n_flagged = (np.abs(out - self.center_) > self.tolerance_).sum(axis=1)
        for i in np.flatnonzero(n_flagged >= self.config.min_flagged):
            out[i] = self.transform_one(out[i])
        return out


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
        # Accept one record (561,) or a table (n, 561).
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != 561:
            raise ValueError(f"Expected 561 features, got {arr.shape[1]}")
        # Split into the 310 kept features and the 50-feature block (15-64).
        X_clean = arr[:, CLEAN_310_IDX]
        X_blk = arr[:, BLOCK_50_IDX]
        # Remember missing values (they get masked), then fill them with 0.
        clean_nonfinite = ~np.isfinite(X_clean)
        X_clean_safe = np.where(clean_nonfinite, 0.0, X_clean)
        blk_nonfinite = ~np.isfinite(X_blk)
        # With missing values, use only the finite ones for the mean and spread.
        if np.any(blk_nonfinite):
            finite = ~blk_nonfinite
            counts = np.maximum(finite.sum(axis=1, keepdims=True), 1)
            X_blk_zero = np.where(finite, X_blk, 0.0)
            blk_mean = X_blk_zero.sum(axis=1, keepdims=True) / counts
            blk_centered = np.where(finite, X_blk_zero - blk_mean, 0.0)
            blk_var = (np.where(finite, blk_centered, 0.0) ** 2).sum(axis=1, keepdims=True) / counts
            blk_std = np.sqrt(blk_var)
        else:
            # Row-centring: each record's own mean over its 50 values (nothing learned).
            # Subtracting it cancels any shift shared by the whole block.
            blk_mean = X_blk.mean(axis=1, keepdims=True)
            blk_centered = X_blk - blk_mean
            blk_std = np.std(blk_centered, axis=1, keepdims=True)
        # Out-of-bounds mask: values the training data could not have produced.
        oob_clean = clean_nonfinite | (np.abs(X_clean_safe) > self.clean_oob_thresh)
        # For the block: a single extreme value, or a too-wide spread (masks all 50).
        oob_blk = (
            blk_nonfinite
            | (np.abs(blk_centered) > self.blk_centered_oob_thresh)
            | (blk_std > self.blk_std_thresh)
        )
        # 360 columns: the 310 kept features first, then the 50 centred ones.
        return np.hstack([X_clean_safe, blk_centered]), np.hstack([oob_clean, oob_blk])

    def fit(self, X: FloatArray, y: IntArray | None = None) -> LeanPreprocessor:
        features, _ = self.extract_and_mask(X)
        # Training only: learn one mean and std for each of the 360 features.
        self.scaler_ = StandardScaler().fit(features)
        return self

    def transform_with_mask(self, X: FloatArray) -> tuple[FloatArray, npt.NDArray[np.bool_]]:
        features, oob = self.extract_and_mask(X)
        # z = (x - training mean) / training std
        Z = self.scaler_.transform(features)
        # 0 is the training mean in z-space: a masked value carries no information.
        Z[oob] = 0.0
        return Z, oob

    def transform(self, X: FloatArray) -> FloatArray:
        return self.transform_with_mask(X)[0]
