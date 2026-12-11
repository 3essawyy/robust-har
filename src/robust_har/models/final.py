"""Release configurations; the shipped one is ``SHIPPED_CONFIG`` (R7 since EXP-011 / ADR-020;
R1-R6 were HARPipeline configs chosen by experiments E4-E10, ADR-007 ... ADR-019).

Change this only together with a new experiments run and an ADR update: the report, the
committed ``models/model.pkl`` and this file must agree.
"""

from __future__ import annotations

import dataclasses

from robust_har.features import SelectionConfig
from robust_har.models.lean import LGB_SVM, LeanConfig, LeanEnsemble
from robust_har.models.pipeline import HARPipeline, PipelineConfig
from robust_har.preprocessing import ClusterConfig, OffsetConfig

R5_CONFIG = PipelineConfig(
    scaling="zscore",
    clip=3.0,
    adapt=True,
    selection=SelectionConfig(method="anova", threshold=100.0),
    model="svc_rbf",
    model_params={"C": 100.0, "gamma": "scale"},
    # ADR-014 (EXP-008): the device offset is removed per sample, so records are classified
    # on the *training* statistics by the fallback model below (an RBF SVM fitted on that
    # standardization). A discovered device is z-scored with its own statistics (ADR-004,
    # main model) only if it still looks shifted after the offset correction (gate).
    offset_correction=True,
    # ADR-017 (EXP-009): calibrate on the clean device. Device_A carries its own block offset, so
    # using it as the reference leaves two residual levels on any new shifted device.
    offset_reference="Device_B",
    gate=0.1,
    cluster=ClusterConfig(min_size=5),
    min_stats_size=12,
    fallback_model="svc_rbf",
    fallback_params={"C": 100.0, "gamma": "scale"},
)

# Named release configs (S007, versioning): every shipped or candidate model stays one name away,
# so a fallback is a one-line change of FINAL_CONFIG plus `poe train`.
# History: docs/source-of-truth/releases.md.
FILL_CONFIG = dataclasses.replace(R5_CONFIG, offset=OffsetConfig(fill_block=True))
"""ADR-019 / EXP-010: correct the whole contiguous block, not only the flagged features."""
FILL_G15_CONFIG = dataclasses.replace(FILL_CONFIG, gate=0.15)
"""FILL_CONFIG with a looser gate: walking-only folders keep the reference statistics."""

R6_CONFIG = FILL_G15_CONFIG
"""R6 (ADR-019): the last HARPipeline release; fallback of R7."""

RELEASES: dict[str, PipelineConfig] = {
    "R5": R5_CONFIG,
    "fill": FILL_CONFIG,
    "fill-g15": FILL_G15_CONFIG,
}
"""HARPipeline release configs (the fake-phones harness scores each of them)."""

FINAL_CONFIG = R6_CONFIG
"""The final **HARPipeline** configuration (R6). It is the reference of every HARPipeline-family
experiment (compare, ablation, tuning, stress, fake phones, notebooks). Since R7 the shipped model
is :data:`SHIPPED_CONFIG`, a different pipeline family."""

R7_CONFIG = LeanConfig(weights=LGB_SVM, offset_correction=True, offset_reference="Device_B")
"""R7 (ADR-020, EXP-011): the lean single-sample pipeline (feat/lean-pipeline, Mohamed Ashraf)
with LightGBM + RBF SVM (0.65 / 0.35, no MLP) behind R6's per-sample offset corrector."""

ReleaseConfig = PipelineConfig | LeanConfig

SHIPPED_CONFIG: ReleaseConfig = R7_CONFIG
"""The shipped configuration (models/model.pkl is trained from it). Fallback to R6: set this to
``R6_CONFIG`` and run ``uv run poe train`` (or check out tag ``r6``)."""


def build(config: ReleaseConfig) -> HARPipeline | LeanEnsemble:
    """An unfitted pipeline for a release config of either family."""
    if isinstance(config, LeanConfig):
        return LeanEnsemble.from_config(config)
    return HARPipeline(config)
