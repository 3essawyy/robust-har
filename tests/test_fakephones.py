"""Fake-phones harness on synthetic data (the real dataset is not needed)."""

from __future__ import annotations

import numpy as np
import pytest

from robust_har.data import TrainingSet
from robust_har.experiments import fakephones
from robust_har.experiments.common import Data
from tests.conftest import make_synthetic


def _data(names: tuple[str, str] = ("Device_A", "Device_B")) -> Data:
    s = make_synthetic(n=600, n_shift=0, seed=1)
    devices = np.array([names[0]] * 300 + [names[1]] * 300)
    full = TrainingSet(s.X, s.y, devices, names)
    val = np.r_[0:60, 300:360]
    tr = np.setdiff1d(np.arange(600), val)
    train = TrainingSet(s.X[tr], s.y[tr], devices[tr], names)
    return Data(train, s.X[val], s.y[val], devices[val], full)


@pytest.fixture
def no_write(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fakephones, "save_json", lambda name, payload: None)


@pytest.mark.usefixtures("no_write")
def test_run_scores_every_group_and_shape_from_the_base_device() -> None:
    out = fakephones.run(_data(), quick=True)
    assert out["base_device"] == fakephones.BASE_DEVICE
    summary = out["candidates"]["baseline"]["summary"]
    assert summary["control"]["n"] == 1
    for cells in summary.values():
        for shape in ("natural", "static", "sit+stand", "walking", "small30", "mixed"):
            assert 0.0 <= cells[shape]["min"] <= cells[shape]["mean"] <= 1.0


@pytest.mark.usefixtures("no_write")
def test_missing_base_device_fails_loudly() -> None:
    with pytest.raises(ValueError, match="base device"):
        fakephones.run(_data(("Device_A", "Device_C")), quick=True)
