"""Dataset I/O (numeric order, sample parsing, device folders), the split and the holdout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from robust_har.config import N_CLASSES, N_FEATURES
from robust_har.data import (
    DataFormatError,
    TrainingSet,
    list_sample_files,
    load_ground_truth,
    load_samples,
    load_training,
    read_sample,
    split_indices,
    split_training,
    write_holdout,
)
from tests.conftest import write_device_folder, write_sample_folder

HEADER = ",".join(str(i) for i in range(N_FEATURES))


def test_numeric_order_not_lexicographic(tmp_path: Path) -> None:
    for i in (1, 2, 10, 3, 11):
        (tmp_path / f"{i}.csv").write_text(HEADER + "\n" + ",".join(["0"] * N_FEATURES) + "\n")
    assert [p.stem for p in list_sample_files(tmp_path)] == ["1", "2", "3", "10", "11"]


def test_non_numeric_sample_name_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "1.csv").write_text("x")
    (tmp_path / "sample.csv").write_text("x")
    with pytest.raises(DataFormatError):
        list_sample_files(tmp_path)


def test_non_csv_files_are_ignored(tmp_path: Path) -> None:
    (tmp_path / "1.csv").write_text("x")
    (tmp_path / "notes.txt").write_text("x")
    assert [p.name for p in list_sample_files(tmp_path)] == ["1.csv"]


def test_read_sample_plain(tmp_path: Path) -> None:
    values = np.arange(N_FEATURES, dtype=float) / 7
    p = tmp_path / "1.csv"
    p.write_text(HEADER + "\n" + ",".join(f"{v:.6f}" for v in values) + "\n")
    np.testing.assert_allclose(read_sample(p), values, atol=1e-6)


def test_read_sample_drops_target_and_reorders(tmp_path: Path) -> None:
    cols = [*(str(i) for i in range(N_FEATURES - 1, -1, -1)), "target"]
    vals = [*(str(int(c)) for c in cols[:-1]), "3"]
    p = tmp_path / "1.csv"
    p.write_text(",".join(cols) + "\n" + ",".join(vals) + "\n")
    np.testing.assert_array_equal(read_sample(p), np.arange(N_FEATURES, dtype=float))


def test_read_sample_empty_field_is_nan(tmp_path: Path) -> None:
    cells = ["1"] * N_FEATURES
    cells[5] = ""
    p = tmp_path / "1.csv"
    p.write_text(HEADER + "\n" + ",".join(cells) + "\n")
    row = read_sample(p)
    assert np.isnan(row[5])
    assert np.isfinite(np.delete(row, 5)).all()


def test_read_sample_rejects_two_rows(tmp_path: Path) -> None:
    line = ",".join(["0"] * N_FEATURES)
    p = tmp_path / "1.csv"
    p.write_text(f"{HEADER}\n{line}\n{line}\n")
    with pytest.raises(DataFormatError):
        read_sample(p)


def test_read_sample_rejects_wrong_width(tmp_path: Path) -> None:
    p = tmp_path / "1.csv"
    p.write_text("a,b\n1,2\n")
    with pytest.raises(DataFormatError):
        read_sample(p)


def test_load_training_skips_empty_device(tmp_path: Path) -> None:
    X = np.random.default_rng(0).normal(size=(20, N_FEATURES))
    y = np.arange(20) % 6
    (tmp_path / "Device_A").mkdir()
    write_device_folder(tmp_path, "Device_B", X, y)
    ts = load_training(tmp_path)
    assert ts.device_names == ("Device_B",)
    assert ts.X.shape == (20, N_FEATURES)
    assert set(ts.devices) == {"Device_B"}
    np.testing.assert_allclose(ts.X, X)


def test_load_training_rejects_bad_labels(tmp_path: Path) -> None:
    X = np.zeros((3, N_FEATURES))
    write_device_folder(tmp_path, "Device_B", X, np.array([0, 1, 9]))
    with pytest.raises(DataFormatError):
        load_training(tmp_path)


def test_load_samples_and_ground_truth(tmp_path: Path) -> None:
    X = np.random.default_rng(1).normal(size=(12, N_FEATURES))
    write_sample_folder(tmp_path / "data", X)
    files, Xr = load_samples(tmp_path / "data")
    assert [int(f.stem) for f in files] == list(range(1, 13))
    np.testing.assert_allclose(Xr, X, rtol=1e-12)
    gt = tmp_path / "gt.txt"
    gt.write_text("0\n5\n3\n")
    np.testing.assert_array_equal(load_ground_truth(gt), [0, 5, 3])


# ---------------------------------------------------------------- split and holdout
def _two_devices(n_per: int = 300, seed: int = 0) -> TrainingSet:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(2 * n_per, N_FEATURES))
    y = rng.integers(0, N_CLASSES, size=2 * n_per).astype(np.int64)
    devices = np.array(["Device_A"] * n_per + ["Device_B"] * n_per)
    return TrainingSet(X, y, devices, ("Device_A", "Device_B"))


def test_split_is_disjoint_complete_and_stratified_per_device() -> None:
    ts = _two_devices()
    tr, va = split_indices(ts.y, ts.devices, frac=0.2, seed=0)
    assert np.intersect1d(tr, va).size == 0
    assert np.array_equal(np.sort(np.concatenate([tr, va])), np.arange(len(ts.y)))
    for dev in ("Device_A", "Device_B"):
        for c in range(N_CLASSES):
            group = np.flatnonzero((ts.devices == dev) & (ts.y == c))
            held = np.intersect1d(group, va).size
            assert held == round(len(group) * 0.2)


def test_split_is_deterministic_and_seed_dependent() -> None:
    ts = _two_devices()
    a = split_indices(ts.y, ts.devices, seed=0)[1]
    b = split_indices(ts.y, ts.devices, seed=0)[1]
    c = split_indices(ts.y, ts.devices, seed=1)[1]
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_split_rejects_bad_fraction() -> None:
    ts = _two_devices(20)
    with pytest.raises(ValueError, match="frac"):
        split_indices(ts.y, ts.devices, frac=1.0)


def test_validation_rows_keep_device_order() -> None:
    _, va = split_training(_two_devices())
    first_b = int(np.argmax(va.devices == "Device_B"))
    assert (va.devices[:first_b] == "Device_A").all()
    assert (va.devices[first_b:] == "Device_B").all()


def test_write_holdout_round_trips_in_brief_format(tmp_path: Path) -> None:
    _, va = split_training(_two_devices(50))
    n = write_holdout(va, tmp_path)
    files, X = load_samples(tmp_path / "data")
    y = load_ground_truth(tmp_path / "ground_truth.txt")
    devs = (tmp_path / "devices.txt").read_text(encoding="utf-8").split()
    assert n == len(files) == X.shape[0] == len(y) == len(devs) == va.X.shape[0]
    assert [f.stem for f in files] == [str(i) for i in range(1, n + 1)]
    # every written row is one of the validation rows, with its own label and device
    for i in range(n):
        j = int(np.flatnonzero((X[i] == va.X).all(axis=1))[0])
        assert va.y[j] == y[i]
        assert va.devices[j] == devs[i]


def test_write_holdout_replaces_stale_files(tmp_path: Path) -> None:
    _, big = split_training(_two_devices(100))
    _, small = split_training(_two_devices(30))
    write_holdout(big, tmp_path)
    n = write_holdout(small, tmp_path)
    assert len(list((tmp_path / "data").glob("*.csv"))) == n


def test_read_sample_without_header(tmp_path: Path) -> None:
    p = tmp_path / "1.csv"
    p.write_text(",".join(str(i + 0.5) for i in range(N_FEATURES)) + "\n")
    np.testing.assert_array_equal(read_sample(p), np.arange(N_FEATURES) + 0.5)


def test_header_without_data_is_rejected(tmp_path: Path) -> None:
    p = tmp_path / "1.csv"
    p.write_text(",".join(str(i) for i in range(N_FEATURES)) + "\n")
    with pytest.raises(DataFormatError):
        read_sample(p)
