import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ml_challenge.config import FEATURE_COLUMNS, TARGET_COLUMN

logger = logging.getLogger(__name__)


class DataValidationError(ValueError):
    """Raised when the input data does not meet the expected schema."""


def validate_features_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate that a DataFrame contains the 20 numeric features without null or infinite values"""
    if df.empty:
        raise DataValidationError("The provided dataset is empty.")

    missing_columns = [column for column in FEATURE_COLUMNS if column not in df.columns]
    if missing_columns:
        raise DataValidationError(f"Missing required columns in the dataset: {missing_columns}")

    features_df = df[FEATURE_COLUMNS].copy()

    # Check that all columns contain numeric data.
    non_numeric_columns = [
        column
        for column in FEATURE_COLUMNS
        if not pd.api.types.is_numeric_dtype(features_df[column])
    ]
    if non_numeric_columns:
        raise DataValidationError(
            f"The following columns contain non-numeric data: {non_numeric_columns}"
        )

    # Check for missing values (NaN).
    if features_df.isna().any().any():
        null_counts = features_df.isna().sum()
        columns_with_nulls = null_counts[null_counts > 0].to_dict()
        raise DataValidationError(f"Missing values detected in the features: {columns_with_nulls}")

    # Check for infinite values.
    if np.isinf(features_df.to_numpy()).any():
        raise DataValidationError("Infinite values detected in the features.")

    return features_df


def load_training_data(file_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load and validate the training dataset, separating X (features) and y (target)."""
    if not file_path.exists():
        raise FileNotFoundError(f"Training data file not found: {file_path}")

    logger.info("Loading training data from %s", file_path)
    df = pd.read_csv(file_path)

    if TARGET_COLUMN not in df.columns:
        raise DataValidationError(
            f"Missing target column '{TARGET_COLUMN}' in the training dataset."
        )

    x_train = validate_features_dataframe(df)
    y_train = df[TARGET_COLUMN].copy()

    if not pd.api.types.is_numeric_dtype(y_train):
        raise DataValidationError(f"Target column '{TARGET_COLUMN}' must contain numeric values.")

    if y_train.isna().any() or np.isinf(y_train.to_numpy()).any():
        raise DataValidationError(
            f"Target column '{TARGET_COLUMN}' contains missing or infinite values."
        )

    logger.info(
        "Training data validated successfully: %d rows, %d features.",
        x_train.shape[0],
        x_train.shape[1],
    )

    return x_train, y_train


def load_inference_data(file_path: Path) -> pd.DataFrame:
    """Load and validate the dataset for batch inference."""
    if not file_path.exists():
        raise FileNotFoundError(f"Inference data file not found: {file_path}")

    logger.info("Loading inference data from %s", file_path)
    df = pd.read_csv(file_path)

    x_infer = validate_features_dataframe(df)

    logger.info(
        "Inference data validated successfully: %d rows, %d features.",
        x_infer.shape[0],
        x_infer.shape[1],
    )

    return x_infer
