"""Project-wide constants and default paths.

Everything here is plain data so every module can import it (it sits below ``robust_har.data``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

N_FEATURES: Final = 561
"""Number of numeric feature columns per record (columns ``"0"`` … ``"560"``)."""

TARGET_COLUMN: Final = "target"

CLASS_NAMES: Final[tuple[str, ...]] = (
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs",
    "Sitting",
    "Standing",
    "Laying",
)
N_CLASSES: Final = len(CLASS_NAMES)

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
"""Repository root (``src/robust_har/config.py`` → two levels up from ``src``)."""

DATA_DIR: Final = REPO_ROOT / "data"
TRAIN_DIR: Final = DATA_DIR / "Student_Release_v2"
"""TA re-release of 2026-11-28 (``Device_A/``, ``Device_B/``); the only data we use (ADR-015)."""
HOLDOUT_DIR: Final = DATA_DIR / "holdout"
"""Brief-format folder written by ``uv run poe holdout`` from the validation split (§9.1)."""
HOLDOUT_DATA: Final = HOLDOUT_DIR / "data"
HOLDOUT_LABELS: Final = HOLDOUT_DIR / "ground_truth.txt"
HOLDOUT_DEVICES: Final = HOLDOUT_DIR / "devices.txt"
VAL_FRACTION: Final = 0.2
"""Share of each device (stratified by class) held out for tuning and reporting (ADR-015)."""

MODEL_PATH: Final = REPO_ROOT / "models" / "model.pkl"
REPORTS_DIR: Final = REPO_ROOT / "docs" / "ws" / "report"
"""LaTeX report sources + everything `poe experiments` writes; the built PDF is copied to docs/Report.pdf."""
RESULTS_DIR: Final = REPORTS_DIR / "results"
FIGURES_DIR: Final = REPORTS_DIR / "figures"
GENERATED_TEX_DIR: Final = REPORTS_DIR / "generated"

SEED: Final = 0
