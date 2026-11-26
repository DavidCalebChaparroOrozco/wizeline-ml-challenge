import logging
from pathlib import Path

import typer

from ml_challenge.config import (
    DEFAULT_BLIND_TEST_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_PREDICTIONS_PATH,
    DEFAULT_TRAIN_PATH,
)
from ml_challenge.data_loader import load_training_data
from ml_challenge.predictor import BatchPredictor
from ml_challenge.trainer import train_and_select_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

app = typer.Typer(
    name="ml-challenge",
    help="CLI for training and batch inference of the multivariate regression model.",
    add_completion=False,
)


@app.command("train")
def train_command(
    train_path: Path = typer.Option(
        DEFAULT_TRAIN_PATH,
        "--train-path",
        "-t",
        help="Path to the training CSV (training_data.csv).",
    ),
    model_path: Path = typer.Option(
        DEFAULT_MODEL_PATH,
        "--model-path",
        "-m",
        help="Path where the trained pipeline (.joblib) will be saved.",
    ),
    metadata_path: Path = typer.Option(
        DEFAULT_METADATA_PATH,
        "--metadata-path",
        help="Path where metrics and metadata (.json) will be saved.",
    ),
    cv_splits: int = typer.Option(
        10,
        "--cv-splits",
        min=3,
        max=20,
        help="Number of folds for cross-validation.",
    ),
) -> None:
    """Train, evaluate, and serialize the best regression model."""
    x_train, y_train = load_training_data(train_path)
    _, report = train_and_select_model(
        x_train=x_train,
        y_train=y_train,
        model_output_path=model_path,
        metadata_output_path=metadata_path,
        n_splits=cv_splits,
    )
    typer.echo(
        f"\nTraining successfully completed.\n"
        f"- Selected model: {report.selected_model}\n"
        f"- CV RMSE: {report.cv_rmse_mean:.4f} (+/- {report.cv_rmse_std:.4f})\n"
        f"- CV MAE:  {report.cv_mae_mean:.4f}\n"
        f"- CV R2:   {report.cv_r2_mean:.4f}\n"
        f"- Artifact: {model_path}"
    )


@app.command("predict")
def predict_command(
    input_path: Path = typer.Option(
        DEFAULT_BLIND_TEST_PATH,
        "--input",
        "-i",
        help="Path to the input CSV containing the 20 features.",
    ),
    output_path: Path = typer.Option(
        DEFAULT_PREDICTIONS_PATH,
        "--output",
        "-o",
        help="Path to the output CSV file containing the single column 'target_pred'.",
    ),
    model_path: Path = typer.Option(
        DEFAULT_MODEL_PATH,
        "--model-path",
        "-m",
        help="Path to the serialized model (.joblib).",
    ),
) -> None:
    """Run batch predictions on a CSV file and export the result."""
    predictor = BatchPredictor.from_artifact(model_path=model_path)
    preds_df = predictor.predict_csv(input_csv=input_path, output_csv=output_path)
    typer.echo(
        f"\nBatch prediction completed: {len(preds_df)} records generated in '{output_path}'."
    )


if __name__ == "__main__":
    app()
