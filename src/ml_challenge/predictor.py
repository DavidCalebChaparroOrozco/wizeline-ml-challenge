import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from ml_challenge.config import DEFAULT_MODEL_PATH, PREDICTION_COLUMN
from ml_challenge.data_loader import load_inference_data, validate_features_dataframe

logger = logging.getLogger(__name__)


class BatchPredictor:
    """Decoupled batch inference service."""

    def __init__(self, model: BaseEstimator) -> None:
        self._model = model

    @classmethod
    def from_artifact(cls, model_path: Path = DEFAULT_MODEL_PATH) -> "BatchPredictor":
        """Load a serialized model from disk."""
        if not model_path.exists():
            raise FileNotFoundError(
                f"The model artifact was not found in: {model_path}. Run the training first."
            )
        logger.info("Loading model from %s", model_path)
        model: BaseEstimator = joblib.load(model_path)
        return cls(model=model)

    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validates the input features and returns a DataFrame with a single column, 'target_pred'."""
        features_df = validate_features_dataframe(df)
        raw_preds = self._model.predict(features_df)

        if np.isnan(raw_preds).any() or np.isinf(raw_preds).any():
            raise RuntimeError("The model generated invalid predictions (NaN or Inf).")

        return pd.DataFrame({PREDICTION_COLUMN: raw_preds})

    def predict_csv(self, input_csv: Path, output_csv: Path) -> pd.DataFrame:
        """Reads an input CSV, generates predictions, and saves the resulting CSV."""
        features_df = load_inference_data(input_csv)
        predictions_df = self.predict_dataframe(features_df)

        output_csv.parent.mkdir(parents=True, exist_ok=True)
        predictions_df.to_csv(output_csv, index=False)
        logger.info(
            "%d predictions were saved in the column: '%s'.",
            len(predictions_df),
            output_csv,
            PREDICTION_COLUMN,
        )
        return predictions_df
