# EEG Signal-Based Cognitive Load and Attention Detection Using Deep Learning

A reconstructed implementation based on the supplied Final Year Project Review I and Project Review 2 presentations.

## Project described in the presentations
- Dataset: STEW (Simultaneous Task EEG Workload) EEG dataset
- Input: multi-channel EEG time-series recordings
- Pipeline: preprocessing → segmentation → feature extraction → CNN+LSTM classification → dashboard
- Evaluation: accuracy, precision, recall, and F1-score
- Dashboard: Streamlit / Plotly
- Scope: offline analysis of a public dataset; no live EEG hardware acquisition or clinical diagnosis

## Important data limitation
The PPTs do not include the actual STEW dataset, its downloaded files, or a confirmed file-to-label mapping. Therefore this repository does **not** pretend to contain trained results or verified STEW performance. The included training pipeline expects a prepared CSV in the schema below. You must map the official STEW files and labels into this schema before training.

## Expected prepared CSV schema
`data/processed/eeg_windows.csv` with one row per time sample:
- `subject_id`: participant identifier
- `window_id`: identifier shared by samples in the same segment/window
- `timestamp`: sample timestamp or sequence number
- `channel`: EEG channel name
- `value`: numeric signal amplitude
- `workload_label`: integer class label (use the official dataset's documented mapping)

The loader groups rows by `(subject_id, window_id)`, pivots channels into columns, and creates fixed-length windows. Confirm the STEW dataset's actual label definitions before preparing this file. Do not infer labels from filenames unless the dataset documentation explicitly supports that.

## Setup
Python 3.10 or 3.11 is recommended.
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Train
After preparing `data/processed/eeg_windows.csv`:
```bash
python -m src.train
```
The script trains a CNN+LSTM baseline, prints holdout metrics, and saves the model, preprocessing statistics, `metrics.json`, and `label_mapping.json` under `models/`. It uses a subject-wise split when enough subjects are present; otherwise it warns and uses a stratified window split, which is less robust.

## Dashboard
```bash
streamlit run app.py
```
The dashboard displays the generated training metrics (`models/metrics.json`) and plots EEG signal trends from an uploaded prepared CSV. It will explain when trained artifacts are missing. Live model prediction in the dashboard is not implemented.

## Smoke test without the dataset
To check that everything runs before you have prepared STEW data, you can generate a clearly synthetic file (random noise, not EEG):
```bash
python scripts/generate_synthetic_sample.py
python -m src.train --csv data/processed/synthetic_eeg_windows.csv
```
Metrics from this file are meaningless and must not be reported.

## Tests
```bash
pip install pytest
python -m pytest
```

## Repository structure
```text
eeg-cognitive-load-detection/
├── app.py                 # Streamlit dashboard
├── config/                # Paths and hyper-parameters
├── data/
│   ├── raw/               # original dataset files (not committed)
│   └── processed/         # prepared CSV (not committed)
├── docs/                  # Dataset format and methodology notes
├── models/                # Generated model + metrics (not committed)
├── outputs/               # Generated plots / reports (not committed)
├── scripts/               # Synthetic sample generator
├── src/                   # data.py, model.py, train.py
├── tests/                 # Unit tests for the data loader
├── requirements.txt
├── pytest.ini
├── LICENSE
└── README.md
```

## Research and safety note
This is an educational prototype, not a medical device. Predictions must not be used for diagnosis, treatment, driver monitoring decisions, or other safety-critical decisions. Report actual measured results only after training and evaluation on the documented dataset.

## License
MIT — see [LICENSE](LICENSE).
