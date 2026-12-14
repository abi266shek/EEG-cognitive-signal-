"""Central settings for the EEG cognitive-load pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
CSV_PATH = PROCESSED_DIR / "eeg_windows.csv"

# Windowing
SEQUENCE_LENGTH = 128          # samples per window fed to the network

# Training
SEED = 42
TEST_SIZE = 0.2
VALIDATION_SPLIT = 0.15
EPOCHS = 25
BATCH_SIZE = 32
EARLY_STOPPING_PATIENCE = 4
MIN_SUBJECTS_FOR_SUBJECT_SPLIT = 3
