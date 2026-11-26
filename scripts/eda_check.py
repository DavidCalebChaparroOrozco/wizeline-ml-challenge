import logging

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

from ml_challenge.config import (
    DEFAULT_BLIND_TEST_PATH,
    DEFAULT_TRAIN_PATH,
    RANDOM_STATE,
)
from ml_challenge.data_loader import load_inference_data, load_training_data

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def main() -> None:
    x_train, y_train = load_training_data(DEFAULT_TRAIN_PATH)
    x_blind = load_inference_data(DEFAULT_BLIND_TEST_PATH)

    print("\n--- RESUMEN GENERAL ---")
    print(f"Train shape: {x_train.shape} | Blind test shape: {x_blind.shape}")
    print(
        f"Target -> min: {y_train.min():.4f}, max: {y_train.max():.4f}, "
        f"mean: {y_train.mean():.4f}, std: {y_train.std():.4f}"
    )

    # Top correlaciones absolutas con el target
    corrs = x_train.apply(lambda col: col.corr(y_train)).abs().sort_values(ascending=False)
    print("\n--- TOP 5 CORRELACIONES LINEALES CON TARGET ---")
    print(corrs.head(5).to_string())

    # Benchmark rápido con 5-Fold CV (RMSE)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = {
        "LinearRegression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge(alpha=1.0)": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Lasso(alpha=0.1)": make_pipeline(StandardScaler(), Lasso(alpha=0.1)),
        "Poly2+Ridge": make_pipeline(
            StandardScaler(), PolynomialFeatures(degree=2), Ridge(alpha=10.0)
        ),
        "SVR(rbf)": make_pipeline(StandardScaler(), SVR(C=10.0)),
        "RandomForest": RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
    }

    print("\n--- BENCHMARK 5-FOLD CV (RMSE - menor es mejor | R2 - mayor es mejor) ---")
    for name, model in candidates.items():
        rmse_scores = -cross_val_score(
            model, x_train, y_train, cv=cv, scoring="neg_root_mean_squared_error"
        )
        r2_scores = cross_val_score(model, x_train, y_train, cv=cv, scoring="r2")
        print(
            f"{name:<22} | RMSE: {np.mean(rmse_scores):.4f} (+/- {np.std(rmse_scores):.4f}) "
            f"| R2: {np.mean(r2_scores):.4f}"
        )


if __name__ == "__main__":
    main()
