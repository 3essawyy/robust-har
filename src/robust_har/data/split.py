"""Train/validation split of the training devices and the brief-format holdout folder (ADR-015).

The TA re-release (2026-11-28) is a train set only, so validation is carved out of it:

* :func:`split_training` holds out ``VAL_FRACTION`` of **each device**, stratified by class, with
  a fixed seed. Experiments and ``poe holdout`` both call it, so they can never disagree on which
  rows are held out.
* :func:`write_holdout` writes those rows the way the hidden test arrives (brief §9.1):
  ``data/1.csv … N.csv`` (header + one row each, shuffled order) plus ``ground_truth.txt`` and a
  ``devices.txt`` (one device name per file, for per-device reporting; not part of the brief).

Usage: ``uv run poe holdout`` (or ``har-holdout --train-dir … --out …``).
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import numpy as np

from robust_har.config import HOLDOUT_DIR, N_FEATURES, SEED, TRAIN_DIR, VAL_FRACTION
from robust_har.data.io import IntArray, TrainingSet, load_training

log = logging.getLogger(__name__)

_HEADER = ",".join(str(i) for i in range(N_FEATURES))


def split_indices(
    y: IntArray, devices: np.ndarray, frac: float = VAL_FRACTION, seed: int = SEED
) -> tuple[IntArray, IntArray]:
    """Return sorted ``(train_idx, val_idx)``: ``frac`` of every (device, class) group held out."""
    if not 0.0 < frac < 1.0:
        raise ValueError(f"frac must be in (0, 1), got {frac}")
    rng = np.random.default_rng(seed)
    val: list[IntArray] = []
    for dev in sorted(set(devices.tolist())):
        for c in np.unique(y[devices == dev]):
            group = np.flatnonzero((devices == dev) & (y == c))
            n_val = round(len(group) * frac)
            val.append(rng.choice(group, n_val, replace=False))
    val_idx = np.sort(np.concatenate(val)).astype(np.int64)
    train_idx = np.setdiff1d(np.arange(len(y)), val_idx).astype(np.int64)
    return train_idx, val_idx


def subset(ts: TrainingSet, idx: IntArray) -> TrainingSet:
    """Rows ``idx`` of ``ts`` (device names kept)."""
    return TrainingSet(ts.X[idx], ts.y[idx], ts.devices[idx], ts.device_names)


def split_training(
    ts: TrainingSet, frac: float = VAL_FRACTION, seed: int = SEED
) -> tuple[TrainingSet, TrainingSet]:
    """``(train, val)`` split of ``ts``; validation rows keep device order (A rows, then B rows)."""
    train_idx, val_idx = split_indices(ts.y, ts.devices, frac, seed)
    return subset(ts, train_idx), subset(ts, val_idx)


def write_holdout(val: TrainingSet, out: Path = HOLDOUT_DIR, seed: int = SEED) -> int:
    """Write ``val`` as ``out/data/1.csv … N.csv`` + ``ground_truth.txt`` + ``devices.txt``.

    The file order is shuffled (the released eval folder was shuffled too, EXP-008). An existing
    ``out/data`` is replaced so stale files from a larger split can never linger. Returns ``N``.
    """
    order = np.random.default_rng(seed).permutation(val.X.shape[0])
    data_dir = out / "data"
    if data_dir.exists():
        shutil.rmtree(data_dir)
    data_dir.mkdir(parents=True)
    for i, r in enumerate(order, start=1):
        row = ",".join(repr(float(v)) for v in val.X[r])
        (data_dir / f"{i}.csv").write_text(f"{_HEADER}\n{row}\n", encoding="utf-8")
    (out / "ground_truth.txt").write_text(
        "".join(f"{int(v)}\n" for v in val.y[order]), encoding="utf-8"
    )
    (out / "devices.txt").write_text("".join(f"{d}\n" for d in val.devices[order]), encoding="utf-8")
    return len(order)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--out", type=Path, default=HOLDOUT_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    _, val = split_training(load_training(args.train_dir))
    n = write_holdout(val, args.out)
    log.info("wrote %d samples to %s (devices: %s)", n, args.out / "data", val.device_names)
    log.info("note: the shipped model trains on every row, so scores here check the contract only")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
