from __future__ import annotations

import numpy as np

from robust_har.preprocessing import OffsetCorrector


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
    from robust_har.preprocessing import OffsetConfig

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
    from robust_har.preprocessing import OffsetConfig

    X, _wide = _wide_feature_reference()
    x = np.random.default_rng(4).uniform(-1, 1, size=60)
    shifted = x.copy()
    scattered = [0, 9, 20, 31, 42, 53]  # same offset, but 6 features spread over a 54-wide span
    shifted[scattered] += 8.0
    out = OffsetCorrector(OffsetConfig(fill_block=True)).fit(X).transform_one(shifted)
    untouched = np.setdiff1d(np.arange(60), scattered)
    np.testing.assert_allclose(out[untouched], x[untouched])
