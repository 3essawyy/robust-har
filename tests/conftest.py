"""Synthetic data and file writers so the suite runs without the (gitignored) course dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from robust_har.config import N_CLASSES, N_FEATURES
from robust_har.model import LeanEnsemble

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def unit_range(n: int, seed: int) -> tuple[FloatArray, IntArray]:
    """Records shaped like the real features: class-separable and inside [-1, 1].

    The class means depend on ``seed``, so records of one task must come from one call.
    """
    rng = np.random.default_rng(seed)
    means = rng.uniform(-0.6, 0.6, size=(N_CLASSES, N_FEATURES))
    y = rng.integers(0, N_CLASSES, size=n).astype(np.int64)
    X = np.clip(means[y] + rng.normal(0, 0.15, size=(n, N_FEATURES)), -1, 1)
    return X, y


@pytest.fixture(scope="session")
def records() -> tuple[FloatArray, IntArray, npt.NDArray[np.str_]]:
    """540 records of two devices (A: first 270); the last 120 are never used for fitting."""
    X, y = unit_range(540, 0)
    devices = np.where(np.arange(len(y)) < 270, "Device_A", "Device_B")
    return X, y, devices


@pytest.fixture(scope="session")
def fitted(records: tuple[FloatArray, IntArray, npt.NDArray[np.str_]]) -> LeanEnsemble:
    X, y, devices = records
    return LeanEnsemble().fit(X[:420], y[:420], devices[:420])


def write_device_folder(root: Path, name: str, X: FloatArray, y: IntArray) -> Path:
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(X, columns=[str(i) for i in range(N_FEATURES)])
    df["target"] = y
    df.to_csv(folder / "train_data.csv", index=False)
    return folder


def write_sample_folder(folder: Path, X: FloatArray) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    cols = [str(i) for i in range(N_FEATURES)]
    for i, row in enumerate(X, start=1):
        pd.DataFrame([row], columns=cols).to_csv(folder / f"{i}.csv", index=False)
    return folder
