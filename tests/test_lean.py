"""The lean single-sample pipeline and the shipped configuration, on synthetic data."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from robust_har.config import N_CLASSES, N_FEATURES, REPO_ROOT
from robust_har.inference.predictor import run as infer_run
from robust_har.models import load_bundle, save_bundle
from robust_har.models.final import ADAPTIVE_SVM_CONFIG, LEAN_CONFIG, SHIPPED_CONFIG, build
from robust_har.models.lean import (
    BLOCK_50_IDX,
    LGB_SVM,
    LeanEnsemble,
    LeanPreprocessor,
)
from robust_har.models.pipeline import HARPipeline
from tests.conftest import write_sample_folder


def unit_range(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Records shaped like the real features: class-separable and inside [-1, 1]."""
    rng = np.random.default_rng(seed)
    means = rng.uniform(-0.6, 0.6, size=(N_CLASSES, N_FEATURES))
    y = rng.integers(0, N_CLASSES, size=n).astype(np.int64)
    X = np.clip(means[y] + rng.normal(0, 0.15, size=(n, N_FEATURES)), -1, 1)
    return X, y


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X, y = unit_range(420, 0)
    devices = np.where(np.arange(len(y)) < 210, "Device_A", "Device_B")
    return X, y, devices


@pytest.fixture(scope="module")
def shipped(data: tuple[np.ndarray, np.ndarray, np.ndarray]) -> LeanEnsemble:
    X, y, devices = data
    model = build(LEAN_CONFIG)
    assert isinstance(model, LeanEnsemble)
    return model.fit(X, y, devices)


def test_preprocessor_keeps_360_features_and_zeroes_out_of_bounds() -> None:
    X, _ = unit_range(50, 1)
    pre = LeanPreprocessor().fit(X)
    Z = pre.transform(X)
    assert Z.shape == (50, 360)
    shifted = X.copy()
    shifted[:, 300:320] += 5.0  # far outside [-1, 1]
    Zs, oob = pre.transform_with_mask(shifted)
    assert oob.sum(axis=1).min() >= 20
    assert np.all(Zs[oob] == 0.0)


def test_row_centering_cancels_a_constant_offset_on_15_64() -> None:
    X, _ = unit_range(50, 2)
    pre = LeanPreprocessor().fit(X)
    shifted = X.copy()
    shifted[:, BLOCK_50_IDX] += 0.4
    np.testing.assert_allclose(pre.transform(X), pre.transform(shifted), atol=1e-9)


def test_non_finite_records_still_get_a_label(shipped: LeanEnsemble) -> None:
    x = np.full(N_FEATURES, np.nan)
    assert 0 <= shipped.predict_one(x) < N_CLASSES


def test_shipped_config_is_lgb_svm_without_torch() -> None:
    assert SHIPPED_CONFIG == LEAN_CONFIG
    assert dict(LEAN_CONFIG.weights) == LGB_SVM
    assert LEAN_CONFIG.offset_correction
    assert LEAN_CONFIG.offset_reference == "Device_B"
    assert not LEAN_CONFIG.needs_torch
    assert isinstance(build(ADAPTIVE_SVM_CONFIG), HARPipeline)


def test_config_round_trip(shipped: LeanEnsemble) -> None:
    assert shipped.config == LEAN_CONFIG
    assert LeanEnsemble.from_config(shipped.config).config == LEAN_CONFIG


def test_corrector_is_fitted_on_the_reference_device(shipped: LeanEnsemble) -> None:
    assert shipped.corrector_ is not None


def test_predict_one_matches_predict(
    shipped: LeanEnsemble, data: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> None:
    X, y, _ = data
    batch = shipped.predict(X[:40])
    one = np.array([shipped.predict_one(x, shipped.adapt(X)) for x in X[:40]])
    np.testing.assert_array_equal(batch, one)
    assert (batch == y[:40]).mean() > 0.9


def test_bundle_round_trip_and_inference_path(shipped: LeanEnsemble, tmp_path: Path) -> None:
    path = save_bundle(shipped, tmp_path / "model.pkl")
    loaded, meta = load_bundle(path)
    assert isinstance(loaded, LeanEnsemble)
    assert meta["config"]["model"] == "lean"
    assert meta["n_selected_features"] == 360
    X, _ = unit_range(30, 3)
    res = infer_run(loaded, X, [Path(f"{i}.csv") for i in range(1, 31)])
    assert res.predictions == [int(p) for p in loaded.predict(X)]
    assert len(res.seconds) == 30
    assert res.n_devices == 1


def test_infer_cli_with_lean_bundle(shipped: LeanEnsemble, tmp_path: Path) -> None:
    model = save_bundle(shipped, tmp_path / "model.pkl")
    X, _ = unit_range(12, 4)
    data_dir = write_sample_folder(tmp_path / "data", X)
    out = tmp_path / "out"
    out.mkdir()
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    proc = subprocess.run(  # noqa: S603 - fixed argv
        [sys.executable, str(REPO_ROOT / "infer.py"), str(data_dir), "--model", str(model)],
        cwd=out,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    labels = (out / "results.txt").read_text().splitlines()
    assert labels == [str(int(p)) for p in shipped.predict(X)]
    assert all(len(t.split(".")[1]) == 3 for t in (out / "time.txt").read_text().splitlines())


def test_block_trigger_fires_on_block_noise_not_on_clean_offsets(
    data: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """The count trigger shifts weights on any heavy masking; the block trigger only when the
    whole row-centred block 15-64 is masked (its spread exceeds the guard)."""
    X, y, _ = data
    rng = np.random.default_rng(1)
    noisy = X[:20].copy()
    noisy[:, 15:65] += rng.normal(0.0, 3.0, size=(20, 50))
    offset = X[:20].copy()
    offset[:, 300:400] += 5.0  # 100 clean features out of bounds
    count = LeanEnsemble({"svm": 1.0}, oob_weights={"svm": 1.0}).fit(X, y)
    block = LeanEnsemble({"svm": 1.0}, oob_weights={"svm": 1.0}, trigger="block").fit(X, y)
    for model, fires_on_offset in ((count, True), (block, False)):
        _, oob_noise = model.member_proba(noisy)
        _, oob_offset = model.member_proba(offset)
        _, oob_clean = model.member_proba(X[:20])
        assert model.shifted(oob_noise).all()
        assert model.shifted(oob_offset).all() == fires_on_offset
        assert not model.shifted(oob_clean).any()


def test_trigger_round_trips_and_old_bundles_default_to_count(
    data: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    X, y, _ = data
    model = LeanEnsemble({"svm": 1.0}, oob_weights={"svm": 1.0}, trigger="block").fit(X, y)
    assert LeanEnsemble.from_config(model.config).trigger == "block"
    assert model.config.describe()["trigger"] == "block"
    del model.trigger  # a bundle pickled before the option existed
    assert model.config.trigger == "count"
    assert model.predict(X[:5]).shape == (5,)


def test_unknown_trigger_is_rejected() -> None:
    with pytest.raises(ValueError, match="trigger"):
        LeanEnsemble({"svm": 1.0}, trigger="sometimes")
