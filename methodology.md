# Methodology

1. **Load** – `src/data.py` groups rows by `(subject_id, window_id)`, pivots channels into
   columns, then trims or zero-pads each window to `SEQUENCE_LENGTH` samples.
2. **Split** – with 3 or more subjects, a subject-wise holdout (`GroupShuffleSplit`) keeps
   participants out of both train and test sets. With fewer subjects a stratified window split
   is used and flagged as optimistic.
3. **Scale** – a `StandardScaler` is fitted on training windows only, to avoid test leakage.
4. **Model** – `src/model.py`: two Conv1D layers, an LSTM, dense layers with dropout, softmax output.
5. **Evaluate** – accuracy and weighted precision, recall and F1 on the holdout set, saved to
   `models/metrics.json` and shown in the dashboard.

All hyper-parameters live in `config/settings.py`.

## Limitations
Offline analysis only; no live EEG acquisition. Not a medical device and not for diagnosis.
