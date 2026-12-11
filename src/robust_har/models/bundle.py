"""Saving / loading the trained pipeline as ``models/model.pkl`` (brief §5.3, ADR-008).

The bundle is a plain pickle of a dict holding the fitted pipeline and metadata (library
versions, training size, config). The pipeline is a :class:`HARPipeline` (R1-R6) or a
:class:`~robust_har.models.lean.LeanEnsemble` (R7, ADR-020); both expose ``adapt`` /
``predict_one`` / ``predict``, which is all the inference path uses. Only load bundles you
produced yourself: pickle executes code on load.
"""

from __future__ import annotations

import pickle
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import sklearn

import robust_har
from robust_har.models.lean import LeanEnsemble
from robust_har.models.pipeline import HARPipeline

BUNDLE_FORMAT = 1

Pipeline = HARPipeline | LeanEnsemble
"""Any shipped pipeline (see the module docstring)."""


def save_bundle(pipeline: Pipeline, path: Path, extra: dict[str, Any] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": BUNDLE_FORMAT,
        "pipeline": pipeline,
        "meta": {
            "har_version": robust_har.__version__,
            "sklearn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "python": platform.python_version(),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "n_train": pipeline.n_train_,
            "n_selected_features": int(pipeline.support.size),
            "config": pipeline.config.describe(),
            **(extra or {}),
        },
    }
    with path.open("wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_bundle(path: Path) -> tuple[Pipeline, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"model bundle not found: {path} (run `uv run poe train`)")
    with path.open("rb") as fh:
        payload = pickle.load(fh)
    if not isinstance(payload, dict) or payload.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"{path}: unsupported model bundle format")
    pipeline = payload["pipeline"]
    if not isinstance(pipeline, HARPipeline | LeanEnsemble):
        raise TypeError(f"{path}: bundle does not contain a HARPipeline or LeanEnsemble")
    meta: dict[str, Any] = payload["meta"]
    return pipeline, meta
