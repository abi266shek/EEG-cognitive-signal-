from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "processed" / "eeg_windows.csv"
REQUIRED = {"subject_id", "window_id", "timestamp", "channel", "value", "workload_label"}

def load_windows(csv_path=CSV_PATH, sequence_length=128):
    if not Path(csv_path).exists():
        raise FileNotFoundError(
            f"Missing {csv_path}. Prepare the STEW data as described in README.md; "
            "the presentation did not include raw dataset files or a label mapping."
        )
    df = pd.read_csv(csv_path)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["value", "timestamp", "workload_label"])
    X_rows, labels, subjects = [], [], []
    for (subject, window), group in df.groupby(["subject_id", "window_id"], sort=False):
        wide = group.pivot_table(index="timestamp", columns="channel", values="value", aggfunc="mean").sort_index()
        if wide.empty:
            continue
        wide = wide.interpolate(limit_direction="both").ffill().bfill().fillna(0)
        arr = wide.to_numpy(dtype=np.float32)
        if len(arr) < sequence_length:
            pad = np.zeros((sequence_length - len(arr), arr.shape[1]), dtype=np.float32)
            arr = np.vstack([arr, pad])
        else:
            arr = arr[:sequence_length]
        label_values = group["workload_label"].dropna().unique()
        if len(label_values) != 1:
            raise ValueError(f"Window {window} for subject {subject} has multiple workload labels.")
        X_rows.append(arr)
        labels.append(str(label_values[0]))
        subjects.append(str(subject))
    if not X_rows:
        raise ValueError("No valid EEG windows found in the prepared CSV.")
    X = np.stack(X_rows)
    # Standardize each channel using training data later; keep raw scale here.
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    return X, y, np.array(subjects), encoder
