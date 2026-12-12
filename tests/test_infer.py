"""End-to-end contract of ``infer.py``: ordering, file formats, timing rule, lean imports."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from robust_har.config import REPO_ROOT
from robust_har.infer import infer_folder, resolve_data_dir
from robust_har.model import LeanEnsemble, save
from tests.conftest import write_sample_folder

Records = tuple[np.ndarray, np.ndarray, npt.NDArray[np.str_]]


@pytest.fixture(scope="module")
def model_path(fitted: LeanEnsemble, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return save(fitted, tmp_path_factory.mktemp("model") / "model.pkl")


@pytest.fixture(scope="module")
def data_dir(records: Records, tmp_path_factory: pytest.TempPathFactory) -> Path:
    # 120 unseen records -> names 1..120 exercise numeric (not lexicographic) ordering
    return write_sample_folder(tmp_path_factory.mktemp("eval") / "data", records[0][420:])


def _run_infer(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    return subprocess.run(  # noqa: S603 - fixed argv
        [sys.executable, str(REPO_ROOT / "infer.py"), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_infer_cli_writes_brief_formats(model_path: Path, data_dir: Path, tmp_path: Path) -> None:
    proc = _run_infer([str(data_dir), "--model", str(model_path)], tmp_path)
    assert proc.returncode == 0, proc.stderr
    results = (tmp_path / "results.txt").read_text()
    r_lines = results.splitlines()
    t_lines = (tmp_path / "time.txt").read_text().splitlines()
    assert len(r_lines) == len(t_lines) == 120
    assert all(re.fullmatch(r"[0-5]", ln) for ln in r_lines)
    assert all(re.fullmatch(r"\d+\.\d{3}", ln) for ln in t_lines)
    assert results.endswith("\n")


def test_predictions_follow_numeric_file_order(
    records: Records, model_path: Path, data_dir: Path, tmp_path: Path
) -> None:
    run = infer_folder(data_dir, model_path, tmp_path)
    assert [int(f.stem) for f in run.files] == list(range(1, 121))
    acc = (np.array(run.predictions) == records[1][420:]).mean()
    assert acc > 0.9  # only possible if line i really is file i.csv


def test_warmup_is_charged(model_path: Path, data_dir: Path, tmp_path: Path) -> None:
    run = infer_folder(data_dir, model_path, tmp_path)
    assert sum(run.seconds) >= run.warmup_seconds  # every millisecond shows up in time.txt


def test_unreadable_file_still_yields_one_line(
    model_path: Path, records: Records, tmp_path: Path
) -> None:
    d = write_sample_folder(tmp_path / "data", records[0][420:460])
    (d / "41.csv").write_text("garbage\n")
    run = infer_folder(d, model_path, tmp_path)
    assert len(run.predictions) == 41
    assert len((tmp_path / "results.txt").read_text().splitlines()) == 41


def test_parent_folder_is_accepted(data_dir: Path) -> None:
    assert resolve_data_dir(data_dir.parent) == data_dir
    assert resolve_data_dir(data_dir) == data_dir


def test_empty_folder_gives_empty_outputs(model_path: Path, tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    run = infer_folder(tmp_path / "data", model_path, tmp_path)
    assert run.predictions == []
    assert (tmp_path / "results.txt").read_text() == ""


def test_inference_never_imports_research_code() -> None:
    """infer.py ships in a small Docker image: no report code, no matplotlib."""
    code = (
        "import sys; import robust_har.infer; "
        "bad = [m for m in ('robust_har.evaluate', 'matplotlib') if m in sys.modules]; "
        "print(bad); sys.exit(1 if bad else 0)"
    )
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    proc = subprocess.run(  # noqa: S603 - fixed argv
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_requirements_txt_lists_every_runtime_dependency() -> None:
    import tomllib

    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]
    names = {
        d.split(">")[0].split("=")[0].split("[")[0].strip().lower() for d in project["dependencies"]
    }
    req = (REPO_ROOT / "requirements.txt").read_text().lower()
    pinned = {line.split("==")[0].strip() for line in req.splitlines() if "==" in line}
    missing = names - pinned
    assert not missing, f"run `uv run poe requirements`; missing: {missing}"


def test_model_bundle_is_committed() -> None:
    assert (REPO_ROOT / "models" / "model.pkl").is_file()


@pytest.mark.parametrize(("name", "header"), [("test.csv", True), ("1.csv", False)])
def test_one_combined_csv_gives_one_line_per_row(
    records: Records, model_path: Path, tmp_path: Path, name: str, header: bool
) -> None:
    d = tmp_path / "data"
    d.mkdir()
    rows = [",".join(repr(float(v)) for v in r) for r in records[0][420:440]]
    if header:
        rows.insert(0, ",".join(str(i) for i in range(records[0].shape[1])))
    (d / name).write_text("\n".join(rows) + "\n")
    for target in (d, d / name):
        run = infer_folder(target, model_path, tmp_path)
        assert len(run.predictions) == 20
    assert (np.array(run.predictions) == records[1][420:440]).mean() > 0.9
