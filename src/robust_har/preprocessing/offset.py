"""Per-sample calibration-offset correction (ADR-014, EXP-008).

The audit of the released data (EXP-008) showed that the device effect is a **shared constant
offset on a block of features** (+10 on features 0-100, present or absent). Per-device
z-scoring removes it, but only by assuming that every test device has a training-like
activity mix; a device that recorded mostly one activity is destroyed by its own statistics.

This corrector needs no batch. For one raw record ``x`` it

1. computes the residual to the reference calibration, ``r = x - median_train``;
2. **flags** the features whose residual is larger than anything seen in training
   (``|r_j| > k * envelope_j``): a value there cannot be explained by the activity;
3. if at least ``min_flagged`` features are flagged and their residuals **agree**
   (median absolute deviation small relative to the median), treats the median residual as
   the device offset and subtracts it from the features that carry it.

Isolated flagged features (spikes in outlier records) do not agree with each other, are left
alone, and are clipped later by the standardizer. The offset value and the block are not
hard-coded: any shared offset on any block that leaves the training envelope is corrected.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class OffsetConfig:
    envelope_factor: float = 1.5
    """A residual is flagged when it exceeds this multiple of the training envelope."""
    envelope_percentile: float = 99.9
    min_flagged: int = 5
    max_mad_ratio: float = 0.25
    """Flagged residuals count as one shared offset if MAD <= ratio * |median|."""
    fill_block: bool = False
    """Correct the whole span from the first to the last carrier (ADR-019, EXP-010). Device
    offsets are contiguous blocks, and features with a wide natural spread inside the block
    are never flagged, so without the fill they keep the offset."""
    fill_min_density: float = 0.5
    """Fill only when the carriers already cover at least this share of their span (a block).
    Scattered carriers (generic or drifting devices) stay as they are (EXP-010)."""


class OffsetCorrector:
    def __init__(self, config: OffsetConfig | None = None) -> None:
        self.config = config or OffsetConfig()
        self.center_: FloatArray | None = None
        self.tolerance_: FloatArray | None = None

    def fit(self, X: FloatArray) -> OffsetCorrector:
        """Learn the reference calibration (per-feature median and envelope) from one device."""
        Xf = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        center = np.median(Xf, axis=0)
        envelope = np.percentile(np.abs(Xf - center), self.config.envelope_percentile, axis=0)
        self.center_ = center.astype(np.float64)
        self.tolerance_ = (self.config.envelope_factor * envelope + 1e-6).astype(np.float64)
        return self

    def offset_of(self, x: FloatArray) -> tuple[float, npt.NDArray[np.bool_]]:
        """Shared offset of one record and the mask of features that carry it (0.0 if none)."""
        if self.center_ is None or self.tolerance_ is None:
            raise RuntimeError("OffsetCorrector.fit must be called first")
        cfg = self.config
        r = x - self.center_
        r = np.where(np.isfinite(r), r, 0.0)
        flagged = np.abs(r) > self.tolerance_
        none = np.zeros(x.shape[0], dtype=np.bool_)
        if int(flagged.sum()) < cfg.min_flagged:
            return 0.0, none
        rf = r[flagged]
        delta = float(np.median(rf))
        mad = float(np.median(np.abs(rf - delta)))
        if mad > cfg.max_mad_ratio * abs(delta):
            return 0.0, none
        carriers = flagged & (np.abs(r - delta) <= 3.0 * max(mad, 0.05 * abs(delta)))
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
        out = x.copy()
        out[carriers] -= delta
        return out

    def transform(self, X: FloatArray) -> FloatArray:
        if self.center_ is None or self.tolerance_ is None:
            raise RuntimeError("OffsetCorrector.fit must be called first")
        out: FloatArray = np.array(X, dtype=np.float64, copy=True)
        # only records with enough flagged features can carry an offset
        n_flagged = (np.abs(out - self.center_) > self.tolerance_).sum(axis=1)
        for i in np.flatnonzero(n_flagged >= self.config.min_flagged):
            out[i] = self.transform_one(out[i])
        return out
