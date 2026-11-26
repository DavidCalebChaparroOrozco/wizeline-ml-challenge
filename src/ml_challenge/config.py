from pathlib import Path

# Project base routes
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

DEFAULT_TRAIN_PATH = DATA_DIR / "training_data.csv"
DEFAULT_BLIND_TEST_PATH = DATA_DIR / "blind_test_data.csv"
DEFAULT_MODEL_PATH = MODELS_DIR / "model_pipeline.joblib"
DEFAULT_METADATA_PATH = MODELS_DIR / "model_metadata.json"
DEFAULT_PREDICTIONS_PATH = OUTPUTS_DIR / "predictions.csv"

# Expected dataset schema
NUM_FEATURES = 20
FEATURE_COLUMNS: list[str] = [f"feature_{i}" for i in range(NUM_FEATURES)]
TARGET_COLUMN = "target"
PREDICTION_COLUMN = "target_pred"

# Reproducibility
RANDOM_STATE = 42
