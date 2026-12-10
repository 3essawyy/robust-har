"""Model builders and dataset loading helpers for Robust HAR."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.preprocess import RobustHARPreprocessor


def build_baseline_svm_pipeline(C: float = 50.0, gamma: str | float = "scale") -> Pipeline:
    """Create the Phase 1 baseline pipeline: RobustHARPreprocessor + RBF-SVM."""
    return Pipeline(
        [
            ("preprocess", RobustHARPreprocessor()),
            ("clf", SVC(C=C, kernel="rbf", gamma=gamma)),
        ]
    )


def load_device_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a Device_A/Device_B train_data.csv without requiring pandas."""
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        if "target" not in header:
            raise ValueError(f"Expected 'target' column in {csv_path}")
        target_idx = header.index("target")
        feat_indices = [i for i in range(len(header)) if i != target_idx]
        if len(feat_indices) != 561:
            raise ValueError(
                f"Expected 561 feature columns in {csv_path}, got {len(feat_indices)}"
            )

    raw = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=np.float64)
    X = raw[:, feat_indices]
    y = raw[:, target_idx].astype(np.int64)
    return X, y
