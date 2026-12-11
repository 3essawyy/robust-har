"""Named model configurations; the shipped one is :data:`SHIPPED_CONFIG`.

Two pipeline families exist:

* **Adaptive SVM** (:class:`HARPipeline`): per-sample offset correction, device discovery and
  per-device standardization, ANOVA feature selection, RBF SVM. It is the reference model of the
  experiments (model comparison, ablation, tuning, stress, fake phones).
* **Lean ensemble** (:class:`LeanEnsemble`): the same offset correction, then a fixed 360-feature
  single-sample preprocessor and a LightGBM + RBF SVM soft vote. This is the shipped model: it
  scored higher on leave-one-device-out and on every simulated-phone scenario.

Change the shipped configuration only together with a new experiments run: the report, the
committed ``models/model.pkl`` and this file must agree.
"""

from __future__ import annotations

import dataclasses

from robust_har.features import SelectionConfig
from robust_har.models.lean import LGB_SVM, LeanConfig, LeanEnsemble
from robust_har.models.pipeline import HARPipeline, PipelineConfig
from robust_har.preprocessing import ClusterConfig, OffsetConfig

SVM_CORRECTED_CONFIG = PipelineConfig(
    scaling="zscore",
    clip=3.0,
    adapt=True,
    selection=SelectionConfig(method="anova", threshold=100.0),
    model="svc_rbf",
    model_params={"C": 100.0, "gamma": "scale"},
    # The device offset is removed per sample, so records are classified on the *training*
    # statistics by the fallback model below (an RBF SVM fitted on that standardization). A
    # discovered device is z-scored with its own statistics (main model) only if it still looks
    # shifted after the offset correction (gate).
    offset_correction=True,
    # Calibrate on the clean device. Device_A carries its own block offset, so using it as the
    # reference leaves two residual levels on any new shifted device.
    offset_reference="Device_B",
    gate=0.1,
    cluster=ClusterConfig(min_size=5),
    min_stats_size=12,
    fallback_model="svc_rbf",
    fallback_params={"C": 100.0, "gamma": "scale"},
)
"""Adaptive SVM that corrects only the features flagged as offset carriers."""

FILL_CONFIG = dataclasses.replace(SVM_CORRECTED_CONFIG, offset=OffsetConfig(fill_block=True))
"""Correct the whole contiguous block, not only the flagged features."""

ADAPTIVE_SVM_CONFIG = dataclasses.replace(FILL_CONFIG, gate=0.15)
"""The final adaptive-SVM configuration: block fill plus a looser gate, so walking-only folders
keep the reference statistics. Reference of every adaptive-SVM experiment."""

SVM_VARIANTS: dict[str, PipelineConfig] = {
    "svm-corrected": SVM_CORRECTED_CONFIG,
    "svm-fill": FILL_CONFIG,
    "adaptive-svm": ADAPTIVE_SVM_CONFIG,
}
"""Adaptive-SVM variants (the fake-phones harness scores each of them)."""

LEAN_CONFIG = LeanConfig(weights=LGB_SVM, offset_correction=True, offset_reference="Device_B")
"""Lean single-sample pipeline with LightGBM + RBF SVM (0.65 / 0.35, no MLP) behind the
adaptive SVM's per-sample offset corrector."""

ModelConfig = PipelineConfig | LeanConfig

SHIPPED_CONFIG: ModelConfig = LEAN_CONFIG
"""The shipped configuration (``models/model.pkl`` is trained from it). To ship the adaptive SVM
instead, set this to :data:`ADAPTIVE_SVM_CONFIG` and run ``uv run poe train``."""


def build(config: ModelConfig) -> HARPipeline | LeanEnsemble:
    """An unfitted pipeline for a configuration of either family."""
    if isinstance(config, LeanConfig):
        return LeanEnsemble.from_config(config)
    return HARPipeline(config)
