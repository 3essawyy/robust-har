"""Train/validation split and the brief-format holdout writer (ADR-015)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from robust_har.config import N_CLASSES, N_FEATURES
from robust_har.data import (
    load_ground_truth,
    load_samples,
    split_indices,
    split_training,
    write_holdout,
)
from robust_har.data.io import TrainingSet


def _two_devices(n_per: int = 300, seed: int = 0) -> TrainingSet:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(2 * n_per, N_FEATURES))
    y = rng.integers(0, N_CLASSES, size=2 * n_per).astype(np.int64)
    devices = np.array(["Device_A"] * n_per + ["Device_B"] * n_per)
    return TrainingSet(X, y, devices, ("Device_A", "Device_B"))


def test_split_is_disjoint_complete_and_stratified_per_device() -> None:
    ts = _two_devices()
    tr, va = split_indices(ts.y, ts.devices, frac=0.2, seed=0)
    assert np.intersect1d(tr, va).size == 0
    assert np.array_equal(np.sort(np.concatenate([tr, va])), np.arange(len(ts.y)))
    for dev in ("Device_A", "Device_B"):
        for c in range(N_CLASSES):
            group = np.flatnonzero((ts.devices == dev) & (ts.y == c))
            held = np.intersect1d(group, va).size
            assert held == round(len(group) * 0.2)


def test_split_is_deterministic_and_seed_dependent() -> None:
    ts = _two_devices()
    a = split_indices(ts.y, ts.devices, seed=0)[1]
    b = split_indices(ts.y, ts.devices, seed=0)[1]
    c = split_indices(ts.y, ts.devices, seed=1)[1]
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_split_rejects_bad_fraction() -> None:
    ts = _two_devices(20)
    with pytest.raises(ValueError, match="frac"):
        split_indices(ts.y, ts.devices, frac=1.0)


def test_validation_rows_keep_device_order() -> None:
    _, va = split_training(_two_devices())
    first_b = int(np.argmax(va.devices == "Device_B"))
    assert (va.devices[:first_b] == "Device_A").all()
    assert (va.devices[first_b:] == "Device_B").all()


def test_write_holdout_round_trips_in_brief_format(tmp_path: Path) -> None:
    _, va = split_training(_two_devices(50))
    n = write_holdout(va, tmp_path)
    files, X = load_samples(tmp_path / "data")
    y = load_ground_truth(tmp_path / "ground_truth.txt")
    devs = (tmp_path / "devices.txt").read_text(encoding="utf-8").split()
    assert n == len(files) == X.shape[0] == len(y) == len(devs) == va.X.shape[0]
    assert [f.stem for f in files] == [str(i) for i in range(1, n + 1)]
    # every written row is one of the validation rows, with its own label and device
    for i in range(n):
        j = int(np.flatnonzero((X[i] == va.X).all(axis=1))[0])
        assert va.y[j] == y[i]
        assert va.devices[j] == devs[i]


def test_write_holdout_replaces_stale_files(tmp_path: Path) -> None:
    _, big = split_training(_two_devices(100))
    _, small = split_training(_two_devices(30))
    write_holdout(big, tmp_path)
    n = write_holdout(small, tmp_path)
    assert len(list((tmp_path / "data").glob("*.csv"))) == n
