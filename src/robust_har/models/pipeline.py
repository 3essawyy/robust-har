"""The end-to-end HAR pipeline: preprocessing → selection → reduction → classifier.

Training (labelled source devices)::

    raw X ──per-device standardize──▶ Z ──clip──▶ select(F-score) ──▶ reduce ──▶ classifier

Inference (unlabeled target set, ADR-004)::

    raw X_test ──DeviceClusterer.partition──▶ k discovered devices
               ──per-discovered-device standardize (own stats)──▶ same chain as training

``adapt`` is the one-off transductive step (cluster + statistics over the whole test set);
``predict_one`` is the cheap per-sample step that ``infer.py`` times individually.
With ``adapt=False`` the pipeline is a classic model: one global standardizer fit on the
training data and applied unchanged to every test record (ablation baseline).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from robust_har.features import FeatureSelector, Reducer, ReductionConfig, SelectionConfig
from robust_har.models.fast import GenericPredictor, Predictor, compile_predictor
from robust_har.models.zoo import make_model
from robust_har.preprocessing import (
    ClusterConfig,
    DeviceAssignment,
    DeviceClusterer,
    DomainStats,
    OffsetConfig,
    OffsetCorrector,
    Scaling,
)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class PipelineConfig:
    scaling: Scaling = "zscore"
    clip: float | None = 8.0
    adapt: bool = True
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    reduction: ReductionConfig = field(default_factory=ReductionConfig)
    model: str = "svc_rbf"
    model_params: Mapping[str, Any] = field(default_factory=dict)
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    min_stats_size: int = 30
    """A discovered device needs at least this many records for its own statistics;
    smaller groups use the training reference statistics (``Adaptation.fallback``)."""
    fallback_model: str | None = None
    """Classifier used for records whose device fell back to reference statistics
    (no adaptation possible, e.g. tiny test sets). ``None`` = use the main model (ADR-013)."""
    fallback_params: Mapping[str, Any] = field(default_factory=dict)
    offset_correction: bool = False
    """Remove shared block offsets per sample before anything else (ADR-014)."""
    offset_reference: str | None = None
    """Training device used as the clean calibration reference for the offset corrector
    (ADR-017). ``None``, or a name absent from the training data (e.g. a leave-one-device-out
    fold without it), falls back to the first device in sorted order."""
    offset: OffsetConfig = field(default_factory=OffsetConfig)
    gate: float | None = None
    """With a value, a discovered device keeps the **reference** statistics (and the fallback
    model) unless more than this fraction of its selected-feature medians lies outside the
    training class envelope, i.e. unless it still looks shifted after offset correction.
    ``None`` = always use the device's own statistics when it is large enough (ADR-004)."""
    seed: int = 0

    def describe(self) -> dict[str, Any]:
        return {
            "scaling": self.scaling,
            "clip": self.clip,
            "adapt": self.adapt,
            "selection": vars(self.selection),
            "reduction": vars(self.reduction),
            "model": self.model,
            "model_params": dict(self.model_params),
            "cluster": vars(self.cluster),
            "min_stats_size": self.min_stats_size,
            "fallback_model": self.fallback_model,
            "fallback_params": dict(self.fallback_params),
            "offset_correction": self.offset_correction,
            "offset_reference": self.offset_reference,
            "offset": vars(self.offset),
            "gate": self.gate,
            "seed": self.seed,
        }


@dataclass
class Adaptation:
    """Everything ``predict_one`` needs about one test set (output of ``adapt``)."""

    assignment: DeviceAssignment
    stats: list[DomainStats]
    """One entry per discovered device, restricted to the selected columns."""
    fallback: list[bool]
    """True where a cluster was too small and the training reference stats were used."""

    @property
    def n_devices(self) -> int:
        return len(self.stats)


class HARPipeline:
    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()
        self.selector = FeatureSelector(self.config.selection)
        self.reducer = Reducer(self.config.reduction)
        self.clusterer = DeviceClusterer(self.config.cluster)
        self.model: Any = None
        self.reference_: DomainStats | None = None
        self.train_device_stats_: dict[str, DomainStats] = {}
        self.n_train_: int = 0
        self._fast: Predictor | None = None
        self.fallback_: Any = None
        self._fast_fallback: Predictor | None = None
        self.corrector_: OffsetCorrector | None = None
        self.gate_lo_: FloatArray | None = None
        self.gate_hi_: FloatArray | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_fast"] = None  # rebuilt lazily after unpickling; keeps model.pkl small
        state["_fast_fallback"] = None
        return state

    # ------------------------------------------------------------------ training
    def _standardize_train(self, X: FloatArray, devices: npt.NDArray[np.str_]) -> FloatArray:
        cfg = self.config
        Z = np.empty_like(X, dtype=np.float64)
        self.reference_ = DomainStats.fit(X, cfg.scaling)
        if not cfg.adapt:
            return self.reference_.transform(X, cfg.clip)
        self.train_device_stats_ = {}
        for d in np.unique(devices):
            mask = devices == d
            s = DomainStats.fit(X[mask], cfg.scaling)
            self.train_device_stats_[str(d)] = s
            Z[mask] = s.transform(X[mask], cfg.clip)
        return Z

    def fit(
        self, X: FloatArray, y: IntArray, devices: npt.NDArray[np.str_] | None = None
    ) -> HARPipeline:
        devices = devices if devices is not None else np.full(X.shape[0], "train")
        if self.config.offset_correction:
            # reference calibration = the named clean device (ADR-017), else the first training
            # device; every other device (and every test record) is brought onto it
            names = np.unique(devices)
            ref = self.config.offset_reference
            ref = ref if ref is not None and ref in names else names[0]
            reference = X[devices == ref]
            self.corrector_ = OffsetCorrector(self.config.offset).fit(reference)
            X = self.corrector_.transform(X)
        Z = self._standardize_train(X, devices)
        self.selector.fit(Z, y)
        Zs = self.selector.transform(Z)
        self.reducer.fit(Zs, y)
        self.model = make_model(self.config.model, self.config.model_params, self.config.seed)
        Zr = self.reducer.transform(Zs)
        self.model.fit(Zr, y)
        self._fast = self._compile(Zr[: min(500, Zr.shape[0])])
        if self.config.adapt:
            self.clusterer.fit(X, y)
            if self.config.fallback_model is not None and self.reference_ is not None:
                # trained on the *reference* standardization: exactly what it sees at test time
                Zref = self.reducer.transform(
                    self.selector.transform(self.reference_.transform(X, self.config.clip))
                )
                self.fallback_ = make_model(
                    self.config.fallback_model, self.config.fallback_params, self.config.seed
                ).fit(Zref, y)
                self._fast_fallback = self._compile_for(self.fallback_, Zref[:500])
        self.n_train_ = int(X.shape[0])
        self._fit_gate(X[:, self.support], y)
        return self

    def _fit_gate(self, Xsel: FloatArray, y: IntArray) -> None:
        """Envelope of class medians (+/- pooled within-class std) on the selected features."""
        classes = np.unique(y)
        med = np.stack([np.median(Xsel[y == c], axis=0) for c in classes])
        sd = np.sqrt(np.mean([Xsel[y == c].var(axis=0) for c in classes], axis=0))
        self.gate_lo_ = med.min(axis=0) - sd
        self.gate_hi_ = med.max(axis=0) + sd

    def shift_score(self, members_sel: FloatArray) -> float:
        """Fraction of selected features whose median is outside the training class envelope.

        A skewed activity mix keeps every median inside the envelope (it sits at one class's
        median); a residual calibration shift pushes many medians out.
        """
        if self.gate_lo_ is None or self.gate_hi_ is None:
            raise RuntimeError("pipeline is not fitted")
        m = np.nanmedian(np.where(np.isfinite(members_sel), members_sel, np.nan), axis=0)
        return float(((m < self.gate_lo_) | (m > self.gate_hi_)).mean())

    def correct(self, X: FloatArray) -> FloatArray:
        """Per-sample offset correction of raw records (identity when disabled)."""
        return X if self.corrector_ is None else self.corrector_.transform(X)

    # ------------------------------------------------------------------ inference
    @property
    def support(self) -> npt.NDArray[np.intp]:
        if self.selector.support_ is None:
            raise RuntimeError("pipeline is not fitted")
        return self.selector.support_

    def adapt(self, X: FloatArray) -> Adaptation:
        """One-off, label-free step over the whole test set (ADR-004)."""
        if self.reference_ is None:
            raise RuntimeError("pipeline is not fitted")
        sup = self.support
        ref = self.reference_.subset(sup)
        if not self.config.adapt or X.shape[0] == 0:
            assignment = DeviceAssignment(
                np.zeros(X.shape[0], dtype=np.int64),
                1,
                None,
                np.empty(0, dtype=np.intp),
                np.empty(0),
                np.empty(0),
            )
            return Adaptation(assignment, [ref], [not self.config.adapt])
        X = self.correct(X)
        assignment = self.clusterer.partition(X)
        stats: list[DomainStats] = []
        fallback: list[bool] = []
        gate = self.config.gate
        for c in range(assignment.k):
            members = X[assignment.labels == c][:, sup]
            too_small = members.shape[0] < self.config.min_stats_size
            if too_small or (gate is not None and self.shift_score(members) <= gate):
                stats.append(ref)
                fallback.append(True)
            else:
                stats.append(DomainStats.fit(members, self.config.scaling))
                fallback.append(False)
        return Adaptation(assignment, stats, fallback)

    def _compile(self, check: FloatArray | None = None) -> Predictor:
        """Fast single-row predictor for the main model."""
        return self._compile_for(self.model, check)

    @staticmethod
    def _compile_for(model: Any, check: FloatArray | None = None) -> Predictor:
        """Fast single-row predictor; verified against ``model.predict`` when ``check`` given."""
        fast = compile_predictor(model)
        # Only a re-implementation needs verifying; the generic fallback *is* model.predict.
        if check is not None and check.shape[0] > 0 and not isinstance(fast, GenericPredictor):
            reference = model.predict(check)
            if any(fast(row) != ref for row, ref in zip(check, reference, strict=True)):
                fast = GenericPredictor(model)  # pragma: no cover - safety net
        return fast

    def _uses_fallback(self, adaptation: Adaptation, c: int) -> bool:
        return self.fallback_ is not None and adaptation.fallback[c] and self.config.adapt

    def _features(self, Xsel: FloatArray, stats: DomainStats) -> FloatArray:
        return self.reducer.transform(stats.transform(Xsel, self.config.clip))

    def predict_one(self, x: FloatArray, adaptation: Adaptation) -> int:
        """Predict one raw ``(561,)`` sample; this is the per-sample step ``infer.py`` times."""
        if self.corrector_ is not None:
            x = self.corrector_.transform_one(x)
        c = adaptation.assignment.assign(x) if adaptation.n_devices > 1 else 0
        z = self._features(x[self.support][None, :], adaptation.stats[c])
        if self._uses_fallback(adaptation, c):
            if self._fast_fallback is None:
                self._fast_fallback = self._compile_for(self.fallback_)
            return self._fast_fallback(z[0])
        if self._fast is None:
            self._fast = self._compile()
        return self._fast(z[0])

    def predict(self, X: FloatArray, adaptation: Adaptation | None = None) -> IntArray:
        """Batch prediction (experiments); same result as ``predict_one`` row by row."""
        adaptation = adaptation or self.adapt(X)
        labels = adaptation.assignment.labels
        out = np.empty(X.shape[0], dtype=np.int64)
        Xsel = self.correct(X)[:, self.support]
        for c in range(adaptation.n_devices):
            mask = labels == c
            if mask.any():
                model = self.fallback_ if self._uses_fallback(adaptation, c) else self.model
                out[mask] = model.predict(self._features(Xsel[mask], adaptation.stats[c]))
        return out
