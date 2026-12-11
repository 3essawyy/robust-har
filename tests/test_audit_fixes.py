"""Regressions for evaluation provenance, estimator routing and submission handling."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from robust_har.experiments import compare, final, tuning
from robust_har.inference import predictor
from robust_har.models.lean import LeanEnsemble
from tools import package_submission


class StopEvaluation(Exception):
    """Stop before any estimator is fitted in these configuration tests."""


def test_final_rejects_training_rows_before_fitting(monkeypatch: pytest.MonkeyPatch) -> None:
    build = Mock()
    monkeypatch.setattr(final, "build", build)
    data: Any = SimpleNamespace(
        train=SimpleNamespace(X=np.zeros((2, 561))), X_val=np.zeros((1, 561))
    )
    with pytest.raises(ValueError, match="identical feature rows"):
        final.run(data)
    build.assert_not_called()


def test_comparison_changes_fallback_family(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compare, "MODEL_NAMES", ("extra_trees",))

    def check(config: Any, *args: object, **kwargs: object) -> None:
        assert config.model == config.fallback_model == "extra_trees"
        assert config.model_params == config.fallback_params == {}
        raise StopEvaluation

    monkeypatch.setattr(compare, "in_domain_cv", check)
    data: Any = SimpleNamespace(train=SimpleNamespace(X=None, y=None, devices=None))
    with pytest.raises(StopEvaluation):
        compare.run(data)


def test_tuning_changes_fallback_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    def check(config: Any, *args: object, **kwargs: object) -> None:
        assert config.model_params == config.fallback_params == {"C": 1.0, "gamma": "scale"}
        raise StopEvaluation

    monkeypatch.setattr(tuning, "validate", check)
    data: Any = SimpleNamespace(
        train=SimpleNamespace(X=None, y=None, devices=None), X_val=None, y_val=None
    )
    with pytest.raises(StopEvaluation):
        tuning.run(data)


def test_lean_inference_predicts_each_file_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = LeanEnsemble({"svm": 1.0})
    calls: list[float] = []

    def predict(x: Any) -> int:
        calls.append(float(x[0]))
        return int(x[0])

    monkeypatch.setattr(model, "predict_one", predict)
    monkeypatch.setattr(model, "adapt", Mock(side_effect=AssertionError("unexpected adaptation")))
    monkeypatch.setattr(
        predictor,
        "load_bundle",
        lambda _: (model, {"config": {"model": "lean"}, "n_selected_features": 360}),
    )
    for i in (2, 1):
        (tmp_path / f"{i}.csv").touch()
    monkeypatch.setattr(
        predictor, "read_sample", lambda path: np.full(561, int(path.stem), dtype=float)
    )
    result = predictor.infer_folder(tmp_path, tmp_path / "unused.pkl", tmp_path)
    assert calls == [1.0, 2.0]
    assert result.predictions == [1, 2]
    assert result.adapt_seconds == 0.0


def test_package_includes_metadata_readme_and_requires_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(package_submission, "ROOT", tmp_path)
    for name in ["README.md", *package_submission.INCLUDE_FILES]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    names = {name for _, name in package_submission.collect()}
    assert {"README.md", "readme.md", "models/model.pkl"} <= names
    (tmp_path / "models/model.pkl").unlink()
    with pytest.raises(FileNotFoundError, match="models/model.pkl"):
        package_submission.collect()
