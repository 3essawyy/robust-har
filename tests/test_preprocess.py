"""Unit tests for single-sample invariance and OOB guards in RobustHARPreprocessor."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import load_device_csv
from src.preprocess import BLOCK_50_IDX, CLEAN_310_IDX, RobustHARPreprocessor


def test_single_sample_and_shift_invariance() -> None:
    Xa, _ = load_device_csv(PROJECT_ROOT / "Device_A" / "train_data.csv")
    Xb, _ = load_device_csv(PROJECT_ROOT / "Device_B" / "train_data.csv")

    prep = RobustHARPreprocessor().fit(np.vstack([Xa, Xb]))

    # 1. Batch vs single-sample exact parity (zero batch statistics leakage)
    Z_batch = prep.transform(Xb[:16])
    Z_single = np.vstack([prep.transform(Xb[i : i + 1]) for i in range(16)])
    assert np.allclose(Z_batch, Z_single, atol=1e-12), "Batch vs single-sample mismatch"

    # 2. Zero false-positive OOB triggers on clean Device_A / Device_B samples
    _, mask_a = prep._extract_and_mask(Xa)
    _, mask_b = prep._extract_and_mask(Xb)
    assert not np.any(mask_a), f"Unexpected OOB triggers on Device_A: {mask_a.sum()}"
    assert not np.any(mask_b), f"Unexpected OOB triggers on Device_B: {mask_b.sum()}"

    # 3. Constant offset invariance on block 15-64
    Xb_off = Xb[:20].copy()
    Xb_off[:, BLOCK_50_IDX] += 12.5
    assert np.allclose(prep.transform(Xb[:20]), prep.transform(Xb_off), atol=1e-12)

    # 4. OOB guard neutralizes unseen clean-block offset to 0.0 in z-space
    Xb_atk = Xb[:5].copy()
    Xb_atk[:, 300:350] += 12.5
    Z_atk = prep.transform(Xb_atk)
    atk_pos_in_310 = np.isin(CLEAN_310_IDX, np.arange(300, 350))
    assert np.allclose(Z_atk[:, : len(CLEAN_310_IDX)][:, atk_pos_in_310], 0.0)

    # 5. Block-std guard neutralizes entire 15-64 block under heavy noise
    rng = np.random.default_rng(0)
    Xb_noise = Xb[:5].copy()
    Xb_noise[:, BLOCK_50_IDX] += rng.normal(0.0, 3.0, size=(5, len(BLOCK_50_IDX)))
    Z_noise = prep.transform(Xb_noise)
    assert np.allclose(Z_noise[:, len(CLEAN_310_IDX) :], 0.0)

    # 6. NaN / Inf sanitization does not crash or poison finite columns
    Xb_nan = Xb[:2].copy()
    Xb_nan[0, 0] = np.nan
    Xb_nan[1, 20] = np.inf
    Z_nan = prep.transform(Xb_nan)
    assert np.all(np.isfinite(Z_nan))
    assert Z_nan[0, 0] == 0.0

    print("All RobustHARPreprocessor unit tests PASSED.")


if __name__ == "__main__":
    test_single_sample_and_shift_invariance()
