"""Train the Robust HAR pipeline on Device_A + Device_B and export artifacts/model.pkl."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score

from src.models import (
    build_baseline_svm_pipeline,
    build_oob_adaptive_ensemble_pipeline,
    load_device_csv,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def evaluate_lodo(
    builder_fn,
    Xa: np.ndarray,
    ya: np.ndarray,
    Xb: np.ndarray,
    yb: np.ndarray,
) -> tuple[float, float]:
    """Run 2-fold Leave-One-Device-Out (A->B and B->A) evaluation."""
    pipe_ab = builder_fn()
    pipe_ab.fit(Xa, ya)
    acc_ab = float(accuracy_score(yb, pipe_ab.predict(Xb)))

    pipe_ba = builder_fn()
    pipe_ba.fit(Xb, yb)
    acc_ba = float(accuracy_score(ya, pipe_ba.predict(Xa)))
    return acc_ab, acc_ba


def train_and_save(
    data_root: Path = ROOT_DIR,
    output_path: Path = ROOT_DIR / "artifacts" / "model.pkl",
    skip_lodo: bool = False,
    baseline: bool = False,
) -> Path:
    """Fit the final pipeline on 100% of Device_A + Device_B and serialize it."""
    Xa, ya = load_device_csv(data_root / "Device_A" / "train_data.csv")
    Xb, yb = load_device_csv(data_root / "Device_B" / "train_data.csv")

    builder_fn = build_baseline_svm_pipeline if baseline else build_oob_adaptive_ensemble_pipeline
    label = "Baseline RBF-SVM(C=50)" if baseline else "OOB-Adaptive Ensemble LGB+MLP+SVM"

    if not skip_lodo:
        acc_ab, acc_ba = evaluate_lodo(builder_fn, Xa, ya, Xb, yb)
        mean_lodo = 0.5 * (acc_ab + acc_ba)
        print(
            f"LODO {label}: A->B={acc_ab:.4f}, "
            f"B->A={acc_ba:.4f}, Mean={mean_lodo:.4f}"
        )

    X_all = np.vstack([Xa, Xb])
    y_all = np.concatenate([ya, yb])

    pipeline = builder_fn()
    pipeline.fit(X_all, y_all)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        pickle.dump(pipeline, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Saved fitted pipeline ({len(X_all)} samples) to {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Robust HAR baseline model.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT_DIR,
        help="Directory containing Device_A/ and Device_B/ folders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT_DIR / "artifacts" / "model.pkl",
        help="Output pickle path.",
    )
    parser.add_argument(
        "--skip-lodo",
        action="store_true",
        help="Skip 2-fold LODO check and train directly on pooled data.",
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Train the Phase 1 baseline RBF-SVM instead of the final ensemble.",
    )
    args = parser.parse_args()
    train_and_save(
        data_root=args.data_root,
        output_path=args.output,
        skip_lodo=args.skip_lodo,
        baseline=args.baseline,
    )


if __name__ == "__main__":
    main()
