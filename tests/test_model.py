"""The shipped model: offset corrector, lean preprocessor, ensemble and bundle (synthetic data)."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from robust_har.config import N_CLASSES, N_FEATURES
from robust_har.model import WEIGHTS, LeanEnsemble, load, save
from robust_har.preprocess import BLOCK_50_IDX, LeanPreprocessor, OffsetConfig, OffsetCorrector
from tests.conftest import unit_range

Records = tuple[np.ndarray, np.ndarray, npt.NDArray[np.str_]]


# ------------------------------------------------------------------------- offset corrector
def test_offset_corrector_removes_shared_block_offset_per_sample() -> None:
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(400, 60))
    c = OffsetCorrector().fit(X)
    x = rng.uniform(-1, 1, size=60)
    # in-range record: untouched
    np.testing.assert_array_equal(c.transform_one(x), x)
    # a shared offset on a block is removed without any batch, for any value
    for delta in (10.0, -7.5):
        shifted = x.copy()
        shifted[:25] += delta
        np.testing.assert_allclose(c.transform_one(shifted), x, atol=0.6)
        np.testing.assert_allclose(c.transform(shifted[None, :])[0], c.transform_one(shifted))


def test_isolated_spikes_are_not_treated_as_a_device_offset() -> None:
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, size=(400, 60))
    c = OffsetCorrector().fit(X)
    spiky = rng.uniform(-1, 1, size=60)
    spiky[[3, 17, 40, 41, 55]] += np.array([30.0, -25.0, 60.0, -40.0, 12.0])
    np.testing.assert_array_equal(c.transform_one(spiky), spiky)


def _wide_feature_reference() -> tuple[np.ndarray, list[int]]:
    """Reference device whose features 10 and 12 have a huge natural spread (like the
    high-index frequency features): an offset of 8 stays inside their envelope."""
    rng = np.random.default_rng(2)
    X = rng.uniform(-1, 1, size=(400, 60))
    wide = [10, 12]
    X[:, wide] *= 20.0
    return X, wide


def test_block_fill_corrects_unflagged_features_inside_the_block() -> None:
    X, _wide = _wide_feature_reference()
    x = np.random.default_rng(3).uniform(-1, 1, size=60)
    shifted = x.copy()
    shifted[:25] += 8.0  # one contiguous block, features 10 and 12 inside it
    filled = OffsetCorrector(OffsetConfig(fill_block=True)).fit(X).transform_one(shifted)
    np.testing.assert_allclose(filled, x, atol=0.6)  # whole block, wide features included


def test_without_block_fill_wide_features_keep_the_offset() -> None:
    X, wide = _wide_feature_reference()
    x = np.random.default_rng(3).uniform(-1, 1, size=60)
    shifted = x.copy()
    shifted[:25] += 8.0
    out = OffsetCorrector().fit(X).transform_one(shifted)
    # default behaviour (flagged features only) unchanged
    np.testing.assert_allclose(out[wide], shifted[wide])
    np.testing.assert_allclose(out[25:], x[25:])  # nothing outside the block is touched


def test_block_fill_leaves_scattered_carriers_alone() -> None:
    """A generic device shifts scattered features; filling the span between them would subtract
    the offset from many untouched features, so scattered carriers are not filled."""
    X, _wide = _wide_feature_reference()
    x = np.random.default_rng(4).uniform(-1, 1, size=60)
    shifted = x.copy()
    scattered = [0, 9, 20, 31, 42, 53]  # same offset, but 6 features spread over a 54-wide span
    shifted[scattered] += 8.0
    out = OffsetCorrector(OffsetConfig(fill_block=True)).fit(X).transform_one(shifted)
    untouched = np.setdiff1d(np.arange(60), scattered)
    np.testing.assert_allclose(out[untouched], x[untouched])


# ---------------------------------------------------------------------- lean preprocessor
def test_preprocessor_keeps_360_features_and_zeroes_out_of_bounds() -> None:
    X, _ = unit_range(50, 1)
    pre = LeanPreprocessor().fit(X)
    assert pre.transform(X).shape == (50, 360)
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


# ------------------------------------------------------------------------------- ensemble
def test_shipped_defaults_are_lgb_svm_with_device_b_reference(fitted: LeanEnsemble) -> None:
    assert WEIGHTS == {"lgb": 0.65, "svm": 0.35}
    assert fitted.weights == WEIGHTS
    assert list(fitted.members_) == ["lgb", "svm"]
    assert fitted.reference == "Device_B"
    assert fitted.support.size == 360


def test_corrector_learns_the_reference_device(records: Records) -> None:
    """The corrector is fitted on Device_B rows only (the first device when B is absent)."""
    X, y, devices = records
    X = X.copy()
    X[devices == "Device_A", :100] += 10.0  # only Device_A carries an offset
    model = LeanEnsemble({"svm": 1.0}).fit(X[:420], y[:420], devices[:420])
    b_median = np.median(X[:420][devices[:420] == "Device_B"], axis=0)
    only_a = LeanEnsemble({"svm": 1.0}).fit(X[:200], y[:200], devices[:200])
    assert model.corrector_.center_ is not None
    assert only_a.corrector_.center_ is not None
    np.testing.assert_allclose(model.corrector_.center_, b_median)
    np.testing.assert_allclose(only_a.corrector_.center_, np.median(X[:200], axis=0))


def test_non_finite_records_still_get_a_label(fitted: LeanEnsemble) -> None:
    assert 0 <= fitted.predict_one(np.full(N_FEATURES, np.nan)) < N_CLASSES


def test_predict_one_matches_predict_and_learns(fitted: LeanEnsemble, records: Records) -> None:
    X, y, _ = records
    unseen, labels = X[420:], y[420:]
    batch = fitted.predict(unseen)
    np.testing.assert_array_equal(batch, [fitted.predict_one(x) for x in unseen])
    assert (batch == labels).mean() > 0.9
    np.testing.assert_allclose(fitted.predict_proba(unseen).sum(axis=1), 1.0)


# --------------------------------------------------------------------------------- bundle
def test_bundle_round_trip(fitted: LeanEnsemble, records: Records, tmp_path: Path) -> None:
    loaded, meta = load(save(fitted, tmp_path / "model.pkl", {"note": "x"}))
    assert isinstance(loaded, LeanEnsemble)
    assert meta["config"]["model"] == "lean"
    assert meta["n_selected_features"] == 360
    assert meta["note"] == "x"
    np.testing.assert_array_equal(
        loaded.predict(records[0][420:]), fitted.predict(records[0][420:])
    )


def test_unknown_bundle_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "old.pkl"
    path.write_bytes(pickle.dumps({"format": 1, "pipeline": None}))
    with pytest.raises(ValueError, match="format"):
        load(path)
    with pytest.raises(FileNotFoundError):
        load(tmp_path / "missing.pkl")
