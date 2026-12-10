"""Mock grading suite for Robust HAR inference compliance and latency."""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import load_device_csv

RESULTS_RE = re.compile(r"^[0-5]$")
TIME_RE = re.compile(r"^\d+\.\d{3}$")


def export_mock_dataset(
    out_dir: Path,
    n_samples: int = 500,
    seed: int = 42,
    include_stress: bool = False,
) -> np.ndarray:
    """Export n_samples single-row CSVs (1.csv..N.csv) with '0'..'560' headers."""
    Xa, ya = load_device_csv(PROJECT_ROOT / "Device_A" / "train_data.csv")
    Xb, yb = load_device_csv(PROJECT_ROOT / "Device_B" / "train_data.csv")

    rng = np.random.default_rng(seed)
    half = n_samples // 2
    idx_a = rng.choice(len(Xa), size=half, replace=False)
    idx_b = rng.choice(len(Xb), size=n_samples - half, replace=False)

    X_eval = np.vstack([Xa[idx_a], Xb[idx_b]])
    y_eval = np.concatenate([ya[idx_a], yb[idx_b]])
    perm = rng.permutation(n_samples)
    X_eval = X_eval[perm].copy()
    y_eval = y_eval[perm]

    if include_stress:
        # Inject unseen Device-C attacks on 40% of samples (20% +12.5 offset, 20% 1.5x scale)
        n_off = n_samples // 5
        X_eval[:n_off, 300:400] += 12.5
        X_eval[n_off : 2 * n_off, 300:400] *= 1.5

    header = [str(i) for i in range(561)]
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_samples):
        csv_path = out_dir / f"{i + 1}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerow(X_eval[i].tolist())

    return y_eval


def validate_outputs(
    work_dir: Path,
    y_true: np.ndarray,
    expected_n: int,
) -> None:
    """Validate results.txt and time.txt format, accuracy, and latency."""
    results_path = work_dir / "results.txt"
    time_path = work_dir / "time.txt"
    if not results_path.is_file():
        raise AssertionError(f"Missing {results_path}")
    if not time_path.is_file():
        raise AssertionError(f"Missing {time_path}")

    res_lines = results_path.read_text(encoding="utf-8").splitlines()
    time_lines = time_path.read_text(encoding="utf-8").splitlines()

    if len(res_lines) != expected_n:
        raise AssertionError(
            f"results.txt line count {len(res_lines)} != {expected_n}"
        )
    if len(time_lines) != expected_n:
        raise AssertionError(
            f"time.txt line count {len(time_lines)} != {expected_n}"
        )

    for idx, line in enumerate(res_lines, start=1):
        if not RESULTS_RE.match(line):
            raise AssertionError(
                f"results.txt line {idx} invalid format: {line!r}"
            )
    for idx, line in enumerate(time_lines, start=1):
        if not TIME_RE.match(line):
            raise AssertionError(
                f"time.txt line {idx} invalid format: {line!r}"
            )

    preds = np.array([int(x) for x in res_lines], dtype=np.int64)
    times = np.array([float(x) for x in time_lines], dtype=np.float64)
    acc = float(np.mean(preds == y_true))
    mean_ms = float(np.mean(times) * 1000.0)
    p95_ms = float(np.percentile(times, 95) * 1000.0)

    print(
        f"Mock Grade PASSED: N={expected_n} | Accuracy={acc:.4f} | "
        f"Reported mean={mean_ms:.3f} ms, p95={p95_ms:.3f} ms"
    )


def run_mock_grade(
    n_samples: int = 500,
    use_docker: bool = False,
    docker_image: str = "robust-har:latest",
    include_stress: bool = False,
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        data_dir = tmp_path / "data"
        out_dir = tmp_path / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        y_true = export_mock_dataset(
            data_dir, n_samples=n_samples, include_stress=include_stress
        )

        t0 = time.perf_counter()
        if use_docker:
            cmd = [
                "docker",
                "run",
                "--rm",
                "-v",
                f"{data_dir}:/data:ro",
                "-v",
                f"{out_dir}:/out",
                "-w",
                "/out",
                docker_image,
                "/data",
            ]
        else:
            cmd = [sys.executable, str(PROJECT_ROOT / "infer.py"), str(data_dir)]

        proc = subprocess.run(
            cmd,
            cwd=out_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        wall_s = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"Inference failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

        validate_outputs(out_dir, y_true, expected_n=n_samples)
        print(f"End-to-end wall time (incl. CSV I/O): {wall_s:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mock grading suite.")
    parser.add_argument("--n-samples", type=int, default=500)
    parser.add_argument("--docker", action="store_true")
    parser.add_argument("--image", type=str, default="robust-har:latest")
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    run_mock_grade(
        n_samples=args.n_samples,
        use_docker=args.docker,
        docker_image=args.image,
        include_stress=args.stress,
    )


if __name__ == "__main__":
    main()
