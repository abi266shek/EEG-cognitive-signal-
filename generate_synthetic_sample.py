"""Create a SYNTHETIC EEG-style CSV for smoke-testing the pipeline.

The data is random noise whose amplitude depends on the class. It is NOT STEW data and
must never be used to report results. It only checks that loading, training and the
dashboard run end to end.

Usage (from the repository root):
    python scripts/generate_synthetic_sample.py
    python -m src.train --csv data/processed/synthetic_eeg_windows.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import settings  # noqa: E402

CHANNELS = ["AF3", "F7", "F3", "FC5"]


def generate(n_subjects=6, windows_per_subject=8, length=128, seed=settings.SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_subjects):
        for w in range(windows_per_subject):
            label = w % 2                       # 0 = low, 1 = high (synthetic)
            scale = 1.0 + 0.8 * label
            for t in range(length):
                for ch in CHANNELS:
                    rows.append((f"S{s:02d}", w, t, ch, float(rng.normal(0, scale)), label))
    return pd.DataFrame(rows, columns=["subject_id", "window_id", "timestamp", "channel", "value", "workload_label"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(settings.PROCESSED_DIR / "synthetic_eeg_windows.csv"))
    args = parser.parse_args()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    generate().to_csv(out, index=False)
    print(f"Wrote synthetic sample to {out}")
