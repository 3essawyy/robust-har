"""Metrics, scoring, and the rule that reported accuracy comes from rows the model never saw."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt
import pytest

import robust_har.evaluate as ev_mod
from robust_har.config import MODEL_PATH, TRAIN_DIR
from robust_har.data import (
    TrainingSet,
    load_ground_truth,
    load_samples,
    load_training,
    split_training,
    write_holdout,
)
from robust_har.evaluate import evaluate, lodo, score, validation
from robust_har.model import LeanEnsemble, load

Records = tuple[np.ndarray, np.ndarray, npt.NDArray[np.str_]]


def test_evaluate_basic() -> None:
    y = np.array([0, 0, 3, 4, 4, 5])
    p = np.array([0, 1, 4, 4, 4, 5])
    ev = evaluate(y, p)
    assert ev.accuracy == pytest.approx(4 / 6)
    assert ev.confusion[3][4] == 1
    assert ev.top_confusions[0][2] == 1
    assert len(ev.per_class) == 6


def test_evaluate_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shape"):
        evaluate(np.zeros(3, dtype=np.int64), np.zeros(4, dtype=np.int64))


def test_score_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "r.txt").write_text("0\n1\n2\n")
    (tmp_path / "g.txt").write_text("0\n1\n3\n")
    (tmp_path / "t.txt").write_text("0.001\n0.002\n0.003\n")
    assert score([str(tmp_path / f) for f in ("r.txt", "g.txt", "t.txt")]) == 0
    assert '"accuracy": 0.6667' in capsys.readouterr().out
    (tmp_path / "g.txt").write_text("0\n")
    assert score([str(tmp_path / "r.txt"), str(tmp_path / "g.txt")]) == 1


class _Spy(LeanEnsemble):
    """Records every row a model is fitted on and every row it scores."""

    fitted_rows: ClassVar[list[np.ndarray]] = []
    scored_rows: ClassVar[list[np.ndarray]] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__({"svm": 1.0})

    def fit(self, X: np.ndarray, y: np.ndarray, devices: Any = None) -> _Spy:
        _Spy.fitted_rows.append(X.copy())
        super().fit(X, y, devices)
        return self

    def predict(self, X: np.ndarray) -> Any:
        _Spy.scored_rows.append(X.copy())
        return super().predict(X)


def _overlap(fitted: np.ndarray, scored: np.ndarray) -> int:
    seen = {row.tobytes() for row in fitted}
    return sum(row.tobytes() in seen for row in scored)


def test_reported_accuracy_never_scores_rows_the_model_was_fitted_on(
    records: Records, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: the report once scored the shipped model on rows it was trained on (100 %)."""
    X, y, devices = records
    full = TrainingSet(X, y, devices, ("Device_A", "Device_B"))
    train, val = split_training(full)
    monkeypatch.setattr(ev_mod, "LeanEnsemble", _Spy)
    _Spy.fitted_rows, _Spy.scored_rows = [], []
    validation(train, val)
    assert len(_Spy.fitted_rows) == len(_Spy.scored_rows) == 1
    assert _overlap(_Spy.fitted_rows[0], _Spy.scored_rows[0]) == 0
    _Spy.fitted_rows, _Spy.scored_rows = [], []
    res = lodo(full)
    assert set(res) == {"held_out_Device_A", "held_out_Device_B", "mean"}
    for fit_rows, scored in zip(_Spy.fitted_rows, _Spy.scored_rows, strict=True):
        assert _overlap(fit_rows, scored) == 0


# ------------------------------------------------------------------- real dataset (local only)
dataset = pytest.mark.skipif(not TRAIN_DIR.is_dir(), reason="dataset not present")

LODO_FLOOR = 0.974
"""Measured 0.9853 (held-out A) / 0.9839 (held-out B) on 2026-12-11, minus 1 pp. Raise it when
the model improves; never lower it to make a change pass."""
VALIDATION_FLOOR = 0.982
"""Held-out validation measured 0.9924 on 2026-12-11, minus 1 pp. Same rule."""


@pytest.mark.dataset
@dataset
def test_both_devices_present() -> None:
    ts = load_training(TRAIN_DIR)
    assert ts.device_names == ("Device_A", "Device_B")
    for dev in ts.device_names:
        assert np.bincount(ts.y[ts.devices == dev], minlength=6).min() > 0


@pytest.mark.dataset
@dataset
def test_leave_one_device_out_accuracy() -> None:
    res = lodo(load_training(TRAIN_DIR))
    assert min(res["held_out_Device_A"], res["held_out_Device_B"]) >= LODO_FLOOR


@pytest.mark.dataset
@dataset
def test_held_out_validation_accuracy() -> None:
    train, val = split_training(load_training(TRAIN_DIR))
    ev, _ = validation(train, val)
    assert ev.accuracy >= VALIDATION_FLOOR


@pytest.mark.dataset
@dataset
def test_shipped_model_on_holdout_folder(tmp_path: Path) -> None:
    _, val = split_training(load_training(TRAIN_DIR))
    write_holdout(val, tmp_path)
    _, X = load_samples(tmp_path / "data")
    y = load_ground_truth(tmp_path / "ground_truth.txt")
    model, _ = load(MODEL_PATH)
    pred = model.predict(X)
    assert (pred == y).mean() >= 0.95  # seen rows: a contract check, not an accuracy estimate
    assert np.bincount(pred, minlength=6).min() > 0
