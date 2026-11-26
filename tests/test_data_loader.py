from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_challenge.config import FEATURE_COLUMNS
from ml_challenge.data_loader import (
    DataValidationError,
    load_inference_data,
    load_training_data,
    validate_features_dataframe,
)


def test_validate_features_success(synthetic_features_df: pd.DataFrame) -> None:
    validated = validate_features_dataframe(synthetic_features_df)
    assert list(validated.columns) == FEATURE_COLUMNS
    assert validated.shape == synthetic_features_df.shape


def test_validate_features_empty_dataframe() -> None:
    empty_df = pd.DataFrame(columns=FEATURE_COLUMNS)
    with pytest.raises(DataValidationError, match="vacío|empty"):
        validate_features_dataframe(empty_df)


def test_validate_features_missing_column(synthetic_features_df: pd.DataFrame) -> None:
    broken_df = synthetic_features_df.drop(columns=["feature_19"])
    with pytest.raises(DataValidationError, match="feature_19"):
        validate_features_dataframe(broken_df)


def test_validate_features_with_nulls(synthetic_features_df: pd.DataFrame) -> None:
    dirty_df = synthetic_features_df.copy()
    dirty_df.loc[0, "feature_3"] = np.nan
    with pytest.raises(DataValidationError, match=r"(?i)missing|null"):
        validate_features_dataframe(dirty_df)


def test_validate_features_with_inf(synthetic_features_df: pd.DataFrame) -> None:
    dirty_df = synthetic_features_df.copy()
    dirty_df.loc[1, "feature_5"] = np.inf
    with pytest.raises(DataValidationError, match=r"(?i)infinite"):
        validate_features_dataframe(dirty_df)


def test_validate_features_non_numeric(synthetic_features_df: pd.DataFrame) -> None:
    dirty_df = synthetic_features_df.copy()
    dirty_df["feature_0"] = "invalid_text"
    with pytest.raises(DataValidationError, match="numericas|numeric"):
        validate_features_dataframe(dirty_df)


def test_load_training_and_inference_csv(
    sample_csv_paths: tuple[Path, Path],
) -> None:
    train_csv, infer_csv = sample_csv_paths
    x_train, y_train = load_training_data(train_csv)
    x_infer = load_inference_data(infer_csv)

    assert len(x_train) == len(y_train) == 40
    assert len(x_infer) == 40


def test_load_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_inference_data(tmp_path / "non_existent.csv")
