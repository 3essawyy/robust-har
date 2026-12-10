"""Inference entry point for Robust HAR evaluation.

Usage:
    python infer.py /path/to/data
"""

from __future__ import annotations

import argparse
import csv
import pickle
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_PATH = PROJECT_ROOT / "artifacts" / "model.pkl"
DROP_HEADER_NAMES = {"target", "unnamed: 0", ""}


def _is_header_row(row: list[str]) -> bool:
    """Detect whether a CSV row is a header (including numeric '0'..'560')."""
    if len(row) >= 5 and [c.strip() for c in row[:5]] == ["0", "1", "2", "3", "4"]:
        return True
    for cell in row:
        try:
            float(cell)
        except ValueError:
            return True
    return False


def load_single_sample_csv(csv_path: Path) -> np.ndarray:
    """Read a single-sample CSV into a (1, 561) float64 array outside the timer."""
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.reader(f) if r and any(cell.strip() for cell in r)]

    if not rows:
        raise ValueError(f"Empty CSV file: {csv_path}")

    if len(rows) == 1:
        data_row = rows[0]
        if len(data_row) != 561:
            raise ValueError(
                f"Expected 561 values in headerless {csv_path}, got {len(data_row)}"
            )
        return np.array([float(v) for v in data_row], dtype=np.float64).reshape(1, 561)

    if _is_header_row(rows[0]):
        header = [c.strip().lower() for c in rows[0]]
        keep_idx = [i for i, col in enumerate(header) if col not in DROP_HEADER_NAMES]
        data_row = [rows[1][i] for i in keep_idx]
    else:
        data_row = rows[0]

    if len(data_row) != 561:
        raise ValueError(f"Expected 561 features in {csv_path}, got {len(data_row)}")

    return np.array([float(v) for v in data_row], dtype=np.float64).reshape(1, 561)


def run_inference(data_dir: Path, output_dir: Path | None = None) -> tuple[Path, Path]:
    """Run strictly ordered single-sample inference and write results.txt & time.txt."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

    csv_files = sorted(
        (p for p in data_dir.glob("*.csv") if p.stem.isdigit()),
        key=lambda p: int(p.stem),
    )
    if not csv_files:
        raise ValueError(f"No numerically named *.csv files found in {data_dir}")

    with MODEL_PATH.open("rb") as f:
        model = pickle.load(f)

    # Warmup call outside the timing loop
    _ = model.predict(np.zeros((1, 561), dtype=np.float64))

    preds: list[str] = []
    times: list[str] = []

    for csv_path in csv_files:
        sample = load_single_sample_csv(csv_path)

        t0 = time.perf_counter()
        pred = int(model.predict(sample)[0])
        dt = time.perf_counter() - t0

        preds.append(str(pred))
        times.append(f"{dt:.3f}")

    out_dir = output_dir if output_dir is not None else Path.cwd()
    results_path = out_dir / "results.txt"
    time_path = out_dir / "time.txt"

    results_path.write_text("\n".join(preds) + "\n", encoding="utf-8")
    time_path.write_text("\n".join(times) + "\n", encoding="utf-8")
    return results_path, time_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Robust HAR single-sample inference.")
    parser.add_argument("data_dir", type=Path, help="Path to evaluation data directory.")
    args = parser.parse_args()
    run_inference(args.data_dir)


if __name__ == "__main__":
    main()
