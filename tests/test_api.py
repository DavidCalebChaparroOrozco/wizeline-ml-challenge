import io
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ml_challenge.api import app, get_predictor
from ml_challenge.config import PREDICTION_COLUMN, TARGET_COLUMN
from ml_challenge.predictor import BatchPredictor
from ml_challenge.trainer import train_and_select_model


@pytest.fixture
def api_client(
    tmp_path: Path,
    synthetic_training_df: pd.DataFrame,
) -> TestClient:
    """Set up a FastAPI client with an isolated, trained model for testing."""
    x_train = synthetic_training_df.drop(columns=[TARGET_COLUMN])
    y_train = synthetic_training_df[TARGET_COLUMN]
    model_path = tmp_path / "api_model.joblib"
    metadata_path = tmp_path / "api_meta.json"

    train_and_select_model(
        x_train=x_train,
        y_train=y_train,
        model_output_path=model_path,
        metadata_output_path=metadata_path,
        n_splits=3,
    )

    test_predictor = BatchPredictor.from_artifact(model_path)
    app.dependency_overrides[get_predictor] = lambda: test_predictor
    # We also clear the cache, just in case
    get_predictor.cache_clear()
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_health_endpoint(api_client: TestClient) -> None:
    response = api_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["output_column"] == PREDICTION_COLUMN


def test_predict_batch_csv_endpoint(
    api_client: TestClient,
    synthetic_features_df: pd.DataFrame,
) -> None:
    csv_buffer = io.StringIO()
    synthetic_features_df.to_csv(csv_buffer, index=False)
    csv_bytes = csv_buffer.getvalue().encode("utf-8")

    response = api_client.post(
        "/predict/batch",
        files={"file": ("blind_test.csv", csv_bytes, "text/csv")},
    )
    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]

    result_df = pd.read_csv(io.StringIO(response.text))
    assert list(result_df.columns) == [PREDICTION_COLUMN]
    assert len(result_df) == len(synthetic_features_df)


def test_predict_batch_rejects_non_csv(api_client: TestClient) -> None:
    response = api_client.post(
        "/predict/batch",
        files={"file": ("data.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 400


def test_predict_json_endpoint(
    api_client: TestClient,
    synthetic_features_df: pd.DataFrame,
) -> None:
    records = synthetic_features_df.head(5).to_dict(orient="records")
    response = api_client.post("/predict/json", json={"records": records})
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 5
    assert len(body["predictions"]) == 5
