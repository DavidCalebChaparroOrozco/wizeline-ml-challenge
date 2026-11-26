from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_challenge.config import FEATURE_COLUMNS, TARGET_COLUMN


@pytest.fixture
def synthetic_features_df() -> pd.DataFrame:
    """Generate a valid synthetic DataFrame with 40 rows and 20 features."""
    rng = np.random.default_rng(42)
    data = rng.normal(loc=100.0, scale=25.0, size=(40, len(FEATURE_COLUMNS)))
    return pd.DataFrame(data, columns=FEATURE_COLUMNS)


@pytest.fixture
def synthetic_training_df(synthetic_features_df: pd.DataFrame) -> pd.DataFrame:
    """Generate a synthetic training DataFrame with a non-linear relationship."""
    df = synthetic_features_df.copy()
    df[TARGET_COLUMN] = (
        0.05 * df["feature_0"] - 0.03 * df["feature_1"] + 0.001 * (df["feature_2"] ** 2)
    )
    return df


@pytest.fixture
def sample_csv_paths(
    tmp_path: Path,
    synthetic_training_df: pd.DataFrame,
    synthetic_features_df: pd.DataFrame,
) -> tuple[Path, Path]:
    """Create temporary CSV files for training and inference."""
    train_csv = tmp_path / "train.csv"
    infer_csv = tmp_path / "blind.csv"
    synthetic_training_df.to_csv(train_csv, index=False)
    synthetic_features_df.to_csv(infer_csv, index=False)
    return train_csv, infer_csv
