"""Checks against the real dataset — skipped when ``data/`` is absent (e.g. in CI).

the TA re-release (``Student_Release_v2``, Device_A + Device_B) is the only data. The
old labelled ``eval_data`` is gone, so the old "shipped model ≥ 95 % on validation" check is
replaced by two checks: leave-one-device-out (the honest unseen-device estimate) and the shipped
model on the brief-format holdout folder (contract + device discovery; it has seen those rows).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from robust_har.config import MODEL_PATH, TRAIN_DIR
from robust_har.data import load_training, split_training, write_holdout
from robust_har.data.io import load_ground_truth, load_samples
from robust_har.models import load_bundle
from robust_har.models.final import ADAPTIVE_SVM_CONFIG, SHIPPED_CONFIG, build
from robust_har.models.lean import LeanEnsemble
from robust_har.models.pipeline import HARPipeline

pytestmark = [
    pytest.mark.dataset,
    pytest.mark.skipif(not TRAIN_DIR.is_dir(), reason="dataset not present"),
]

LODO_FLOOR = 0.965
"""Measured 0.9767 (held-out A) / 0.9770 (held-out B) on 2026-11-28 with ADAPTIVE_SVM_CONFIG,
minus 1 pp. Raise it when the model improves; never lower it to make a change pass."""

SHIPPED_LODO_FLOOR = 0.974
"""Shipped model: measured 0.9853 (held-out A) / 0.9839 (held-out B) on 2026-12-11,
minus 1 pp. Same rule: raise it when the shipped model improves, never lower it."""


def test_both_devices_present() -> None:
    ts = load_training(TRAIN_DIR)
    assert ts.device_names == ("Device_A", "Device_B")
    for dev in ts.device_names:
        assert np.bincount(ts.y[ts.devices == dev], minlength=6).min() > 0


@pytest.mark.parametrize("held", ["Device_A", "Device_B"])
def test_leave_one_device_out_accuracy(held: str) -> None:
    ts = load_training(TRAIN_DIR)
    tr, te = ts.devices != held, ts.devices == held
    pipe = HARPipeline(ADAPTIVE_SVM_CONFIG).fit(ts.X[tr], ts.y[tr], ts.devices[tr])
    assert (pipe.predict(ts.X[te]) == ts.y[te]).mean() >= LODO_FLOOR


@pytest.mark.parametrize("held", ["Device_A", "Device_B"])
def test_shipped_config_leave_one_device_out_accuracy(held: str) -> None:
    ts = load_training(TRAIN_DIR)
    tr, te = ts.devices != held, ts.devices == held
    pipe = build(SHIPPED_CONFIG).fit(ts.X[tr], ts.y[tr], ts.devices[tr])
    assert (pipe.predict(ts.X[te]) == ts.y[te]).mean() >= SHIPPED_LODO_FLOOR


def test_shipped_model_on_holdout_folder(tmp_path: Path) -> None:
    _, val = split_training(load_training(TRAIN_DIR))
    write_holdout(val, tmp_path)
    _, X = load_samples(tmp_path / "data")
    y = load_ground_truth(tmp_path / "ground_truth.txt")
    pipeline, _ = load_bundle(MODEL_PATH)
    pred = pipeline.predict(X)
    assert (pred == y).mean() >= 0.95  # seen rows: a sanity check, not an accuracy estimate
    if isinstance(pipeline, HARPipeline):
        assert pipeline.adapt(X).n_devices == 2  # the adaptive SVM discovers both devices
    else:
        assert isinstance(pipeline, LeanEnsemble)
        # the lean model is single-sample: nothing to discover
        assert pipeline.adapt(X).n_devices == 1
    assert np.bincount(pred, minlength=6).min() > 0
