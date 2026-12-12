"""Reading the dataset, the train/validation split and the brief-format holdout folder.

* A training *device folder* (``Device_A/``, ``Device_B/``) holds CSVs with columns ``"0"`` …
  ``"560"`` plus ``"target"``. Empty device folders are skipped with a warning.
* An evaluation folder holds ``1.csv`` … ``N.csv``, one sample each (header + one data row),
  processed in increasing *numerical* order (``10.csv`` after ``9.csv``).
* :func:`split_training` holds out ``VAL_FRACTION`` of each device, stratified by class, with a
  fixed seed; :func:`write_holdout` writes those rows the way the hidden test arrives.

It can also extract the course archive (``download_main``) and write that folder (``holdout_main``).
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from robust_har.config import (
    DATA_DIR,
    HOLDOUT_DIR,
    N_CLASSES,
    N_FEATURES,
    SEED,
    TARGET_COLUMN,
    TRAIN_DIR,
    VAL_FRACTION,
)

log = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

_NUMERIC_STEM = re.compile(r"^\d+$")
_FEATURE_COLUMNS = [str(i) for i in range(N_FEATURES)]
_HEADER = ",".join(_FEATURE_COLUMNS)


class DataFormatError(ValueError):
    """A file does not match the documented dataset format."""


@dataclass(frozen=True)
class TrainingSet:
    """Labelled records with the device each record came from."""

    X: FloatArray
    y: IntArray
    devices: npt.NDArray[np.str_]
    device_names: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        n = self.X.shape[0]
        if self.y.shape != (n,) or self.devices.shape != (n,):
            raise DataFormatError("X, y and devices must have the same number of rows")


# ------------------------------------------------------------------------------ training data
def load_device_folder(folder: Path) -> tuple[FloatArray, IntArray]:
    """Read every CSV in one device folder; returns ``(X, y)`` (possibly 0 rows)."""
    files = sorted(folder.glob("*.csv"))
    if not files:
        return np.empty((0, N_FEATURES)), np.empty(0, dtype=np.int64)
    Xs: list[FloatArray] = []
    ys: list[IntArray] = []
    for f in files:
        df = pd.read_csv(f)
        if TARGET_COLUMN not in df.columns:
            raise DataFormatError(f"{f}: no '{TARGET_COLUMN}' column")
        y = df[TARGET_COLUMN].to_numpy()
        if not np.isin(y, np.arange(N_CLASSES)).all():
            raise DataFormatError(f"{f}: labels outside 0..{N_CLASSES - 1}")
        missing = [c for c in _FEATURE_COLUMNS if c not in df.columns]
        if missing:
            raise DataFormatError(f"{f}: missing feature columns, e.g. {missing[:5]}")
        Xs.append(df[_FEATURE_COLUMNS].to_numpy(dtype=np.float64))
        ys.append(y.astype(np.int64))
    return np.vstack(Xs), np.concatenate(ys)


def load_training(root: Path = TRAIN_DIR) -> TrainingSet:
    """Load every device sub-folder of ``root`` into one :class:`TrainingSet`."""
    if not root.is_dir():
        raise FileNotFoundError(f"training root not found: {root} (needs Device_A/, Device_B/)")
    Xs: list[FloatArray] = []
    ys: list[IntArray] = []
    devs: list[npt.NDArray[np.str_]] = []
    names: list[str] = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        X, y = load_device_folder(folder)
        if X.shape[0] == 0:
            log.warning("device folder %s is empty; skipped", folder.name)
            continue
        Xs.append(X)
        ys.append(y)
        devs.append(np.full(X.shape[0], folder.name))
        names.append(folder.name)
    if not Xs:
        raise DataFormatError(f"no training records under {root}")
    return TrainingSet(np.vstack(Xs), np.concatenate(ys), np.concatenate(devs), tuple(names))


# ---------------------------------------------------------------------------- evaluation data
def list_sample_files(folder: Path) -> list[Path]:
    """``folder``'s ``<int>.csv`` files sorted by their integer stem.

    A ``.csv`` whose stem is not an integer is an error: skipping or mis-ordering a sample
    would shift every later prediction line.
    """
    if not folder.is_dir():
        raise FileNotFoundError(f"evaluation folder not found: {folder}")
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".csv"]
    bad = [p.name for p in files if not _NUMERIC_STEM.match(p.stem)]
    if bad:
        raise DataFormatError(f"non-numeric sample file names in {folder}: {bad[:5]}")
    return sorted(files, key=lambda p: int(p.stem))


def _is_header(cells: list[str]) -> bool:
    """A header names the columns "0" ... "560" or holds some non-numeric name."""
    if set(_FEATURE_COLUMNS) <= set(cells):
        return True
    try:
        _ = [float(c) for c in cells if c]
    except ValueError:
        return True
    return False


def read_rows(path: Path) -> FloatArray:
    """Every data row of a CSV as ``(n, 561)``, with or without a header line.

    A plain-text parser (about 20x faster than ``pandas.read_csv`` for one row). If the header
    names ``"0"`` … ``"560"`` the values are reordered by name; a ``target`` column is dropped;
    empty fields become NaN. Without a header every line must hold exactly the 561 features,
    in order.
    """
    lines = [ln for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    if not lines:
        raise DataFormatError(f"{path}: empty file")
    first = [c.strip().strip('"') for c in lines[0].split(",")]
    if _is_header(first):
        header, body = first, lines[1:]
    elif len(first) == N_FEATURES:
        header, body = _FEATURE_COLUMNS, lines
    else:
        raise DataFormatError(f"{path}: no header and {len(first)} values, not {N_FEATURES}")
    if not body:
        raise DataFormatError(f"{path}: header without a data row")
    if header[:N_FEATURES] == _FEATURE_COLUMNS and len(header) in (N_FEATURES, N_FEATURES + 1):
        keep = list(range(N_FEATURES))
    elif set(_FEATURE_COLUMNS) <= set(header):
        index = {h: i for i, h in enumerate(header)}
        keep = [index[c] for c in _FEATURE_COLUMNS]
    else:
        keep = [i for i, h in enumerate(header) if h != TARGET_COLUMN]
        if len(keep) != N_FEATURES:
            raise DataFormatError(f"{path}: expected {N_FEATURES} features, got {len(keep)}")
    rows = np.empty((len(body), N_FEATURES))
    for n, line in enumerate(body):
        cells = [c.strip() for c in line.split(",")]
        if len(cells) != len(header):
            raise DataFormatError(f"{path}: {len(header)} columns but {len(cells)} values")
        values = np.array([float(c) if c else np.nan for c in cells], dtype=np.float64)
        rows[n] = values[keep]
    return rows


def read_sample(path: Path) -> FloatArray:
    """The single sample of a one-row CSV as a ``(561,)`` vector (one file = one result line)."""
    rows = read_rows(path)
    if len(rows) != 1:
        raise DataFormatError(f"{path}: expected 1 data row, found {len(rows)}")
    return np.asarray(rows[0], dtype=np.float64)


def load_samples(folder: Path) -> tuple[list[Path], FloatArray]:
    """Every sample of an evaluation folder in numeric order: ``(files, X)``."""
    files = list_sample_files(folder)
    if not files:
        return files, np.empty((0, N_FEATURES))
    return files, np.vstack([read_sample(f) for f in files])


def load_ground_truth(path: Path) -> IntArray:
    """A ``ground_truth.txt`` / ``results.txt`` style file: one integer label per line."""
    return np.array([int(t) for t in path.read_text().split()], dtype=np.int64)


# ------------------------------------------------------------------------ split and holdout
def split_indices(
    y: IntArray, devices: np.ndarray, frac: float = VAL_FRACTION, seed: int = SEED
) -> tuple[IntArray, IntArray]:
    """Sorted ``(train_idx, val_idx)``: ``frac`` of every (device, class) group held out."""
    if not 0.0 < frac < 1.0:
        raise ValueError(f"frac must be in (0, 1), got {frac}")
    rng = np.random.default_rng(seed)
    val: list[IntArray] = []
    for dev in sorted(set(devices.tolist())):
        for c in np.unique(y[devices == dev]):
            group = np.flatnonzero((devices == dev) & (y == c))
            val.append(rng.choice(group, round(len(group) * frac), replace=False))
    val_idx = np.sort(np.concatenate(val)).astype(np.int64)
    train_idx = np.setdiff1d(np.arange(len(y)), val_idx).astype(np.int64)
    return train_idx, val_idx


def subset(ts: TrainingSet, idx: IntArray) -> TrainingSet:
    """Rows ``idx`` of ``ts`` (device names kept)."""
    return TrainingSet(ts.X[idx], ts.y[idx], ts.devices[idx], ts.device_names)


def split_training(
    ts: TrainingSet, frac: float = VAL_FRACTION, seed: int = SEED
) -> tuple[TrainingSet, TrainingSet]:
    """``(train, val)``; validation rows keep device order (A rows, then B rows)."""
    train_idx, val_idx = split_indices(ts.y, ts.devices, frac, seed)
    return subset(ts, train_idx), subset(ts, val_idx)


def write_holdout(val: TrainingSet, out: Path = HOLDOUT_DIR, seed: int = SEED) -> int:
    """Write ``val`` as ``out/data/1.csv … N.csv`` + ``ground_truth.txt`` + ``devices.txt``.

    File order is shuffled; an existing ``out/data`` is replaced so stale files never linger.
    Returns ``N``.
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
    (out / "devices.txt").write_text(
        "".join(f"{d}\n" for d in val.devices[order]), encoding="utf-8"
    )
    return len(order)


def holdout_main(argv: list[str] | None = None) -> int:
    """Write the validation split as a brief-format folder."""
    parser = argparse.ArgumentParser(description="Write the validation split as data/holdout.")
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--out", type=Path, default=HOLDOUT_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    _, val = split_training(load_training(args.train_dir))
    n = write_holdout(val, args.out)
    log.info("wrote %d samples to %s", n, args.out / "data")
    log.info("note: the shipped model trains on every row, so scores here check the contract only")
    return 0


# ---------------------------------------------------------------------------------- download
def extract(archive: Path, out_dir: Path) -> None:
    """Extract a ``.zip`` (standard library) or ``.7z`` (optional ``py7zr``) archive."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if archive.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(out_dir)
        return
    try:
        import py7zr
    except ImportError as exc:  # pragma: no cover - depends on the env
        raise SystemExit("py7zr missing: run `uv sync --extra research`") from exc
    with py7zr.SevenZipFile(archive, mode="r") as z:
        z.extractall(path=out_dir)


def download_main(argv: list[str] | None = None) -> int:
    """Extract the course archive into ``data/`` (never committed)."""
    parser = argparse.ArgumentParser(description="Extract the course dataset into data/.")
    parser.add_argument("--archive", type=Path, help="the downloaded .zip (or .7z)")
    parser.add_argument("--force", action="store_true", help="re-extract even if data exists")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if TRAIN_DIR.exists() and not args.force:
        log.info("dataset already present at %s (use --force to re-extract)", TRAIN_DIR)
        return 0
    if args.archive is None:
        log.error("no archive given: pass --archive path/to/Student_Release_v2.zip")
        return 1
    extract(args.archive, DATA_DIR)
    if not TRAIN_DIR.is_dir():
        log.error("expected %s after extraction; check the archive layout", TRAIN_DIR)
        return 1
    log.info("done: %s", TRAIN_DIR)
    return 0
