"""Inference: a folder of ``1.csv … N.csv`` -> ``results.txt`` + ``time.txt``.

Contract: files in increasing numeric order; one integer label (0-5) per line in
``results.txt``; one per-sample time in seconds with 3 decimals per line in ``time.txt``; both
written to the working directory. An unreadable file still gets a line (predicted from an
all-missing record, which the preprocessor maps to the training mean), so lines never shift.

Timing: each line is the time of that record's own ``predict_one`` call plus an equal share of
the one-off warm-up prediction, so no setup cost is hidden.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from robust_har.config import MODEL_PATH, N_FEATURES
from robust_har.data import DataFormatError, list_sample_files, read_rows, read_sample
from robust_har.model import LeanEnsemble, load

log = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class InferenceRun:
    predictions: list[int]
    seconds: list[float]
    """Per-sample time charged in ``time.txt`` (before rounding)."""
    warmup_seconds: float
    files: list[Path]


def resolve_data_dir(path: Path) -> Path:
    """Accept the ``data`` folder itself or a parent that contains ``data/``."""
    if path.is_dir() and not any(path.glob("*.csv")) and (path / "data").is_dir():
        return path / "data"
    return path


def read_all(files: list[Path]) -> FloatArray:
    rows: list[FloatArray] = []
    for f in files:
        try:
            rows.append(read_sample(f))
        except (DataFormatError, ValueError, OSError) as exc:
            log.error("could not read %s (%s); predicting from an all-missing row", f.name, exc)
            rows.append(np.full(N_FEATURES, np.nan))
    return np.vstack(rows) if rows else np.empty((0, N_FEATURES))


def combined_file(path: Path) -> Path | None:
    """The one CSV holding every sample, if the input is that rather than ``1.csv … N.csv``."""
    if path.is_file():
        return path
    csvs = [p for p in path.glob("*") if p.is_file() and p.suffix.lower() == ".csv"]
    if len(csvs) != 1:
        return None
    lines = [ln for ln in csvs[0].read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    return csvs[0] if len(lines) > 2 or not csvs[0].stem.isdigit() else None


def load_inputs(data: Path) -> tuple[list[Path], FloatArray]:
    """``(files, X)`` for a folder of samples, or for one combined CSV (one line per row)."""
    path = resolve_data_dir(data)
    single = combined_file(path)
    if single is None:
        files = list_sample_files(path)
        return files, read_all(files)
    # A bad combined file raises: one all-missing line would silently pass for a result.
    X = read_rows(single)
    log.warning("reading %d samples from the single file %s, in row order", len(X), single.name)
    return [single] * len(X), X


def run(model: LeanEnsemble, X: FloatArray, files: list[Path]) -> InferenceRun:
    n = X.shape[0]
    if n == 0:
        return InferenceRun([], [], 0.0, files)
    t0 = time.perf_counter()
    model.predict_one(X[0])  # warm-up, charged to every line
    warmup = time.perf_counter() - t0
    share = warmup / n
    preds: list[int] = []
    secs: list[float] = []
    for i in range(n):
        start = time.perf_counter()
        preds.append(model.predict_one(X[i]))
        secs.append(time.perf_counter() - start + share)
    return InferenceRun(preds, secs, warmup, files)


def write_outputs(result: InferenceRun, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.txt"
    time_path = out_dir / "time.txt"
    results_path.write_text("".join(f"{p}\n" for p in result.predictions))
    time_path.write_text("".join(f"{s:.3f}\n" for s in result.seconds))
    return results_path, time_path


def infer_folder(data_dir: Path, model_path: Path, out_dir: Path) -> InferenceRun:
    model, meta = load(model_path)
    log.info("model: %s (%s features)", meta["config"]["model"], meta["n_selected_features"])
    files, X = load_inputs(data_dir)
    result = run(model, X, files)
    write_outputs(result, out_dir)
    mean_ms = 1000 * float(np.mean(result.seconds)) if result.seconds else 0.0
    log.info("%d samples, mean %.3f ms/sample", len(files), mean_ms)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="infer.py",
        description="Predict an activity (0-5) for every <i>.csv in DATA_DIR, in numeric order; "
        "writes results.txt and time.txt to the working directory.",
    )
    parser.add_argument("data_dir", type=Path, help="folder containing 1.csv … N.csv")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="model bundle (.pkl)")
    parser.add_argument(
        "--out-dir", type=Path, default=Path.cwd(), help="where to write results.txt/time.txt"
    )
    parser.add_argument("-q", "--quiet", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(message)s",
        stream=sys.stderr,
    )
    infer_folder(args.data_dir, args.model, args.out_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
