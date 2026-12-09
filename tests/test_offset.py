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
