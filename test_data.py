import pandas as pd
import pytest

from scripts.generate_synthetic_sample import generate
from src.data import load_windows


def _write(tmp_path, df):
    path = tmp_path / "windows.csv"
    df.to_csv(path, index=False)
    return path


def test_load_windows_shapes(tmp_path):
    df = generate(n_subjects=3, windows_per_subject=4, length=128)
    X, y, subjects, encoder = load_windows(_write(tmp_path, df), sequence_length=128)
    assert X.shape == (12, 128, 4)
    assert len(y) == len(subjects) == 12
    assert list(encoder.classes_) == ["0", "1"]


def test_short_windows_are_padded(tmp_path):
    df = generate(n_subjects=2, windows_per_subject=2, length=50)
    X, _, _, _ = load_windows(_write(tmp_path, df), sequence_length=128)
    assert X.shape[1] == 128


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_windows(tmp_path / "nope.csv")


def test_missing_columns_raise(tmp_path):
    df = generate(n_subjects=1, windows_per_subject=2, length=10).drop(columns=["workload_label"])
    with pytest.raises(ValueError):
        load_windows(_write(tmp_path, df))


def test_mixed_labels_in_one_window_raise(tmp_path):
    df = generate(n_subjects=1, windows_per_subject=1, length=10)
    df.loc[df.index[0], "workload_label"] = 1 - df.loc[df.index[0], "workload_label"]
    with pytest.raises(ValueError):
        load_windows(_write(tmp_path, df))
