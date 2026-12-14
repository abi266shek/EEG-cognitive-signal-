from pathlib import Path
import argparse
import json
import numpy as np
import tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from sklearn.preprocessing import StandardScaler
from config import settings
from src.data import load_windows
from src.model import build_cnn_lstm

def main(csv_path=None):
    X, y, subjects, encoder = load_windows(csv_path or settings.CSV_PATH)
    if len(np.unique(y)) < 2:
        raise ValueError("Training requires at least two workload classes in the prepared dataset.")

    unique_subjects = np.unique(subjects)
    if len(unique_subjects) >= settings.MIN_SUBJECTS_FOR_SUBJECT_SPLIT:
        splitter = GroupShuffleSplit(n_splits=1, test_size=settings.TEST_SIZE, random_state=settings.SEED)
        train_idx, test_idx = next(splitter.split(X, y, groups=subjects))
        split_note = "subject-wise holdout"
    else:
        train_idx, test_idx = train_test_split(
            np.arange(len(y)), test_size=settings.TEST_SIZE, random_state=settings.SEED, stratify=y
        )
        split_note = "window-wise holdout (limited subject count; results may be optimistic)"

    # Fit scaling only on training samples to avoid test leakage.
    n_channels = X.shape[-1]
    scaler = StandardScaler()
    scaler.fit(X[train_idx].reshape(-1, n_channels))
    X_scaled = scaler.transform(X.reshape(-1, n_channels)).reshape(X.shape).astype("float32")

    model = build_cnn_lstm(X_scaled.shape[1:], len(encoder.classes_))
    model.fit(
        X_scaled[train_idx], y[train_idx],
        validation_split=settings.VALIDATION_SPLIT, epochs=settings.EPOCHS,
        batch_size=settings.BATCH_SIZE,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            patience=settings.EARLY_STOPPING_PATIENCE, restore_best_weights=True
        )],
        verbose=1
    )
    probabilities = model.predict(X_scaled[test_idx], verbose=0)
    predictions = probabilities.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y[test_idx], predictions, average="weighted", zero_division=0
    )
    metrics = {
        "split": split_note,
        "accuracy": float(accuracy_score(y[test_idx], predictions)),
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "f1_weighted": float(f1),
        "class_names": encoder.classes_.tolist(),
        "test_windows": int(len(test_idx))
    }
    model_dir = settings.MODELS_DIR
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(model_dir / "cnn_lstm.keras")
    np.savez(model_dir / "preprocessing.npz", mean=scaler.mean_, scale=scaler.scale_)
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (model_dir / "label_mapping.json").write_text(
        json.dumps({str(i): c for i, c in enumerate(encoder.classes_)}, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))
    print(classification_report(y[test_idx], predictions, target_names=encoder.classes_, zero_division=0))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the CNN+LSTM baseline.")
    parser.add_argument("--csv", default=None, help="Path to a prepared EEG window CSV (default: data/processed/eeg_windows.csv)")
    main(parser.parse_args().csv)
