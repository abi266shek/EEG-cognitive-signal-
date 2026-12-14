# Dataset notes

The project targets the public **STEW (Simultaneous Task EEG Workload)** dataset.
This repository does not include the dataset.

## Prepared CSV format
Save your prepared data as `data/processed/eeg_windows.csv`, one row per time sample:

| Column | Meaning |
|--------|---------|
| `subject_id` | Participant identifier |
| `window_id` | Identifier shared by samples of one segment/window |
| `timestamp` | Sample timestamp or sequence number |
| `channel` | EEG channel name |
| `value` | Signal amplitude |
| `workload_label` | Integer class label |

## Labels
Use the label definitions from the official dataset documentation. Do not infer labels
from file names unless the documentation says to.

## Synthetic smoke-test data
`scripts/generate_synthetic_sample.py` writes random, class-dependent noise to
`data/processed/synthetic_eeg_windows.csv`. It checks that the code runs; it is not EEG
and any metrics from it are meaningless.
