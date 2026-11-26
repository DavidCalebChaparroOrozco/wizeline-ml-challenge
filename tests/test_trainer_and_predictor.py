from pathlib import Path

import pandas as pd
import pytest

from ml_challenge.config import PREDICTION_COLUMN, TARGET_COLUMN
from ml_challenge.predictor import BatchPredictor
from ml_challenge.trainer import train_and_select_model


def test_end_to_end_train_and_batch_predict(
    tmp_path: Path,
    synthetic_training_df: pd.DataFrame,
    synthetic_features_df: pd.DataFrame,
) -> None:
    x_train = synthetic_training_df.drop(columns=[TARGET_COLUMN])
    y_train = synthetic_training_df[TARGET_COLUMN]

    model_path = tmp_path / "models" / "model.joblib"
    metadata_path = tmp_path / "models" / "metadata.json"
    output_csv = tmp_path / "outputs" / "predictions.csv"

    _, report = train_and_select_model(
        x_train=x_train,
        y_train=y_train,
        model_output_path=model_path,
        metadata_output_path=metadata_path,
        n_splits=3,
    )

    assert model_path.exists()
    assert metadata_path.exists()
    assert report.n_samples == len(x_train)
    assert report.cv_rmse_mean >= 0.0

    # Load from artifact and predict on CSV
    infer_csv = tmp_path / "blind_input.csv"
    synthetic_features_df.to_csv(infer_csv, index=False)

    predictor = BatchPredictor.from_artifact(model_path=model_path)
    preds_df = predictor.predict_csv(input_csv=infer_csv, output_csv=output_csv)

    assert output_csv.exists()
    assert list(preds_df.columns) == [PREDICTION_COLUMN]
    assert len(preds_df) == len(synthetic_features_df)
    assert not preds_df[PREDICTION_COLUMN].isna().any()


def test_predictor_raises_when_artifact_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        BatchPredictor.from_artifact(tmp_path / "missing_model.joblib")
