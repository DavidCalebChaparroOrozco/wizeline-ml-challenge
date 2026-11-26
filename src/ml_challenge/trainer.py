import json
import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_challenge.config import (
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelCandidateResult:
    """Cross-validation results for a candidate model."""

    name: str
    cv_rmse_mean: float
    cv_rmse_std: float
    cv_mae_mean: float
    cv_r2_mean: float


@dataclass(frozen=True)
class TrainingReport:
    """Complete report on the model training and selection process."""

    selected_model: str
    best_params: dict[str, Any]
    cv_rmse_mean: float
    cv_rmse_std: float
    cv_mae_mean: float
    cv_r2_mean: float
    train_rmse: float
    train_mae: float
    train_r2: float
    n_samples: int
    n_features: int
    feature_columns: list[str]
    target_column: str
    trained_at_utc: str
    candidates_benchmark: list[dict[str, Any]]


def _build_candidate_pipelines(random_state: int) -> dict[str, BaseEstimator]:
    """Define candidate pipelines for initial comparison via cross-validation."""
    return {
        "ridge": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", Ridge(alpha=1.0)),
            ]
        ),
        "random_forest": Pipeline(
            [
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=300,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                )
            ]
        ),
        "extra_trees": Pipeline(
            [
                (
                    "regressor",
                    ExtraTreesRegressor(
                        n_estimators=300,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                )
            ]
        ),
        "gradient_boosting": Pipeline(
            [
                (
                    "regressor",
                    GradientBoostingRegressor(
                        n_estimators=300,
                        learning_rate=0.05,
                        max_depth=4,
                        subsample=0.8,
                        random_state=random_state,
                    ),
                )
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                (
                    "regressor",
                    HistGradientBoostingRegressor(
                        max_iter=300,
                        learning_rate=0.05,
                        max_leaf_nodes=31,
                        random_state=random_state,
                    ),
                )
            ]
        ),
        "mlp_regressor": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    MLPRegressor(
                        hidden_layer_sizes=(128, 64),
                        max_iter=1000,
                        early_stopping=True,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def _tune_best_model(
    best_name: str,
    base_pipeline: BaseEstimator,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    cv: KFold,
) -> tuple[BaseEstimator, dict[str, Any]]:
    """Refine hyperparameters using GridSearchCV for the winning algorithm."""
    param_grids: dict[str, dict[str, list[Any]]] = {
        "gradient_boosting": {
            "regressor__n_estimators": [100, 300, 500],
            "regressor__learning_rate": [0.03, 0.05, 0.08],
            "regressor__max_depth": [3, 4, 5],
            "regressor__subsample": [0.8, 1.0],
        },
        "hist_gradient_boosting": {
            "regressor__max_iter": [100, 300, 500],
            "regressor__learning_rate": [0.03, 0.05, 0.08],
            "regressor__max_leaf_nodes": [10, 31, 100],
            "regressor__min_samples_leaf": [1, 2, 5],
            "regressor__l2_regularization": [0.0, 1.0],
        },
        "extra_trees": {
            "regressor__n_estimators": [100, 300, 500],
            "regressor__max_depth": [None, 20],
            "regressor__min_samples_split": [2, 5, 10],
        },
        "random_forest": {
            "regressor__n_estimators": [100, 300, 500],
            "regressor__max_depth": [None, 20],
            "regressor__min_samples_split": [2, 5, 10],
        },
        "mlp_regressor": {
            "regressor__hidden_layer_sizes": [(128, 64), (256, 128)],
            "regressor__alpha": [0.0001, 0.01, 0.1],
        },
        "ridge": {
            "regressor__alpha": [0.1, 1.0, 10.0, 100.0],
        },
    }

    grid = param_grids.get(best_name)
    if not grid:
        base_pipeline.fit(x_train, y_train)
        return base_pipeline, {}

    logger.info("Optimizing hyperparameters for '%s'...", best_name)
    search = GridSearchCV(
        estimator=base_pipeline,
        param_grid=grid,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        refit=True,
    )
    search.fit(x_train, y_train)
    logger.info(
        "Best parameters found for '%s': %s (CV RMSE: %.4f)",
        best_name,
        search.best_params_,
        -search.best_score_,
    )
    return search.best_estimator_, search.best_params_


def train_and_select_model(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    model_output_path: Path = DEFAULT_MODEL_PATH,
    metadata_output_path: Path = DEFAULT_METADATA_PATH,
    n_splits: int = 10,
    random_state: int = RANDOM_STATE,
) -> tuple[BaseEstimator, TrainingReport]:
    """Evaluate candidates, select and tune the best model, and save artifacts."""
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    candidates = _build_candidate_pipelines(random_state=random_state)
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }

    results: list[ModelCandidateResult] = []
    for name, pipeline in candidates.items():
        scores = cross_validate(
            pipeline,
            x_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )
        rmse_values = -scores["test_rmse"]
        mae_values = -scores["test_mae"]
        r2_values = scores["test_r2"]

        result = ModelCandidateResult(
            name=name,
            cv_rmse_mean=float(np.mean(rmse_values)),
            cv_rmse_std=float(np.std(rmse_values)),
            cv_mae_mean=float(np.mean(mae_values)),
            cv_r2_mean=float(np.mean(r2_values)),
        )
        results.append(result)
        logger.info(
            "Candidate %-24s | CV RMSE: %.4f (+/- %.4f) | MAE: %.4f | R2: %.4f",
            result.name,
            result.cv_rmse_mean,
            result.cv_rmse_std,
            result.cv_mae_mean,
            result.cv_r2_mean,
        )

    results.sort(key=lambda r: r.cv_rmse_mean)
    winner = results[0]
    logger.info("Initial winning model: %s (RMSE=%.4f)", winner.name, winner.cv_rmse_mean)

    best_pipeline, best_params = _tune_best_model(
        best_name=winner.name,
        base_pipeline=candidates[winner.name],
        x_train=x_train,
        y_train=y_train,
        cv=cv,
    )

    # Final evaluation of the optimized model on the validation set
    final_cv_scores = cross_validate(
        best_pipeline,
        x_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )
    final_rmse = -final_cv_scores["test_rmse"]
    final_mae = -final_cv_scores["test_mae"]
    final_r2 = final_cv_scores["test_r2"]

    # Final adjustment based on 100% of the available data
    best_pipeline.fit(x_train, y_train)
    train_preds = best_pipeline.predict(x_train)

    report = TrainingReport(
        selected_model=winner.name,
        best_params=best_params,
        cv_rmse_mean=float(np.mean(final_rmse)),
        cv_rmse_std=float(np.std(final_rmse)),
        cv_mae_mean=float(np.mean(final_mae)),
        cv_r2_mean=float(np.mean(final_r2)),
        train_rmse=float(root_mean_squared_error(y_train, train_preds)),
        train_mae=float(mean_absolute_error(y_train, train_preds)),
        train_r2=float(r2_score(y_train, train_preds)),
        n_samples=int(len(x_train)),
        n_features=int(x_train.shape[1]),
        feature_columns=FEATURE_COLUMNS,
        target_column=TARGET_COLUMN,
        trained_at_utc=datetime.now(UTC).isoformat(),
        candidates_benchmark=[asdict(r) for r in results],
    )

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_output_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_pipeline, model_output_path)
    metadata_output_path.write_text(
        json.dumps(asdict(report), indent=2),
        encoding="utf-8",
    )
    logger.info("Pipeline saved to %s", model_output_path)
    logger.info("Metadata saved to %s", metadata_output_path)

    return best_pipeline, report
