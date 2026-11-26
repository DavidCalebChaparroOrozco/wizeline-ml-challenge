import io
import json
import logging
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ml_challenge.config import (
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    PREDICTION_COLUMN,
)
from ml_challenge.data_loader import DataValidationError
from ml_challenge.predictor import BatchPredictor

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Wizeline Multivariate Regression Batch API",
    description="Batch inference service for periodic target prediction.",
    version="0.1.0",
)


class BatchJsonRequest(BaseModel):
    """Input schema for predictions in JSON format."""

    records: list[dict[str, float]] = Field(
        ...,
        min_length=1,
        description="List of records with the keys feature_0 through feature_19.",
    )


class BatchJsonResponse(BaseModel):
    """Output schema for predictions in JSON format."""

    count: int
    predictions: list[float]


@lru_cache(maxsize=1)
def get_predictor() -> BatchPredictor:
    """Load and cache the predictor in memory to avoid I/O on every request."""
    return BatchPredictor.from_artifact(DEFAULT_MODEL_PATH)


@app.get("/health")
def health_check() -> dict[str, object]:
    """Checks the service status and returns metadata for the loaded model."""
    metadata = None
    if DEFAULT_METADATA_PATH.exists():
        metadata = json.loads(DEFAULT_METADATA_PATH.read_text(encoding="utf-8"))

    return {
        "status": "ok",
        "model_loaded": DEFAULT_MODEL_PATH.exists(),
        "expected_features": len(FEATURE_COLUMNS),
        "output_column": PREDICTION_COLUMN,
        "model_metadata": metadata,
    }


@app.post("/predict/batch")
async def predict_batch_csv(file: UploadFile = File(...)) -> StreamingResponse:
    """It receives a CSV with 20 features and returns a CSV with a single column, 'target_pred'."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="The file must have a .csv extension.",
        )

    try:
        raw_bytes = await file.read()
        input_df = pd.read_csv(io.BytesIO(raw_bytes))
        predictor = get_predictor()
        preds_df = predictor.predict_dataframe(input_df)
    except DataValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error during CSV batch inference.")
        raise HTTPException(
            status_code=500, detail="Internal error while processing the file."
        ) from exc

    buffer = io.StringIO()
    preds_df.to_csv(buffer, index=False)
    buffer.seek(0)

    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=predictions.csv"},
    )


@app.post("/predict/json", response_model=BatchJsonResponse)
def predict_batch_json(payload: BatchJsonRequest) -> BatchJsonResponse:
    """It receives a list of JSON records and returns the predictions."""
    try:
        input_df = pd.DataFrame(payload.records)
        predictor = get_predictor()
        preds_df = predictor.predict_dataframe(input_df)
    except DataValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    preds_list = preds_df[PREDICTION_COLUMN].tolist()
    return BatchJsonResponse(count=len(preds_list), predictions=preds_list)
