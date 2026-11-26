# Wizeline AI Engineering Challenge: Multivariate Regression Batch Pipeline

Production-oriented Proof of Concept (PoC) for multivariate regression and periodic batch inference, built with Python 3.11, `uv`, `scikit-learn`, `Typer`, `FastAPI`, and `Docker`.

---

## 1. Project Overview & Architecture

The solution follows **SOLID** principles and strict separation of concerns to decouple data validation, model training, inference logic, and delivery interfaces:

```text
wizeline-ml-challenge/
├── data/                        # Training (800 rows) and blind test (200 rows) datasets
├── models/                      # Serialized model pipeline (.joblib) & metrics report (.json)
├── outputs/                     # Generated batch predictions (predictions.csv)
├── scripts/
│   └── eda_check.py             # Exploratory data analysis & baseline benchmark script
├── src/
│   └── ml_challenge/
│       ├── config.py            # Centralized paths, expected schema, and random seeds
│       ├── data_loader.py       # Defensive CSV loading & schema/type/null/inf validation
│       ├── trainer.py           # 10-Fold CV model selection & GridSearchCV hyperparameter tuning
│       ├── predictor.py         # Decoupled batch inference service (outputs 'target_pred')
│       ├── cli.py               # Typer CLI for scheduled batch jobs (train & predict)
│       └── api.py               # FastAPI REST service (/health, /predict/batch, /predict/json)
├── tests/                       # Automated pytest suite (85%+ coverage)
├── Dockerfile                   # Multi-stage/cached container image using uv
└── pyproject.toml               # Dependencies, Ruff linter/formatter, and pytest configuration
```

### Modeling Summary
* **Validation Strategy:** 10-Fold Cross-Validation (`KFold(n_splits=10, shuffle=True, random_state=42)`) across six candidate model families (`Ridge`, `RandomForest`, `ExtraTrees`, `GradientBoosting`, `HistGradientBoosting`, and `MLPRegressor`).
* **Selected Model:** `GradientBoostingRegressor` (`n_estimators=500`, `learning_rate=0.05`, `max_depth=3`, `subsample=0.8`), which captured the non-linear feature interactions best.
* **Cross-Validation Performance:**
  * **CV RMSE:** `1.9610 (± 0.1628)`
  * **CV MAE:** `1.5826`
  * **CV R²:** `0.8474`

---

## 2. Quick Start

### Prerequisites
* Python `>=3.11` and [`uv`](https://astral.sh) (or Docker).

### Installation
```bash
uv sync
```

### Option A: Run Batch Inference via CLI (Recommended for Scheduled Jobs)
A pre-trained model artifact (`models/model_pipeline.joblib`) is already included so you can run predictions immediately:

```bash
uv run python -m ml_challenge.cli predict \
  --input data/blind_test_data.csv \
  --output outputs/predictions.csv
```

To retrain the model from scratch and update the serialized pipeline:
```bash
uv run python -m ml_challenge.cli train \
  --train-path data/training_data.csv
```

### Option B: Run as a REST API Service (FastAPI)
Start the server:
```bash
uv run uvicorn ml_challenge.api:app --host 0.0.0.0 --port 8000
```

Test health check and batch CSV upload:
```bash
curl http://localhost:8000/health

curl -X POST "http://localhost:8000/predict/batch" \
  -F "file=@data/blind_test_data.csv;type=text/csv" \
  -o outputs/predictions.csv
```

### Option C: Run with Docker
Build and run the containerized service:
```bash
docker build -t wizeline-ml-challenge .
docker run -p 8000:8000 wizeline-ml-challenge
```

Or run a one-off batch prediction job using the container CLI:
```bash
docker run --rm \
  -v "\$(pwd)/data:/app/data" \
  -v "\$(pwd)/outputs:/app/outputs" \
  wizeline-ml-challenge \
  uv run --no-sync python -m ml_challenge.cli predict
```

### Run Automated Tests & Linter
```bash
uv run pytest --cov=ml_challenge
uv run ruff check .
```

---

## 3. Production Evolution & Long-Term Performance Strategy

To transition this PoC into a resilient, enterprise-grade production system and sustain predictive accuracy over time, I propose the following architecture and lifecycle strategy:

### 3.1. Automated Batch Orchestration & Storage
* **Decoupled Storage:** Replace local filesystem paths with object storage (e.g., **AWS S3** or **GCS**) partitioned by execution date (`s3://bucket/inference/dt=YYYY-MM-DD/`).
* **Workflow Orchestration:** Schedule periodic batch jobs using **Apache Airflow**, **Prefect**, or **AWS Step Functions** invoking the containerized CLI, paired with dead-letter queues and alerting (Slack/PagerDuty) on schema validation failures.

### 3.2. Model Registry & CI/CD/CT (Continuous Training)
* **Artifact Governance:** Integrate **MLflow** or **Weights & Biases** to version datasets, hyperparameters, metrics, and model artifacts (`Staging` -> `Production` promotion gates).
* **CI/CD Pipelines:** Automate `ruff` linting, `pytest` execution, Docker image builds, and vulnerability scans on every pull request via GitHub Actions.

### 3.3. Monitoring, Drift Detection & Feedback Loop (Using New Data)
To prevent silent model degradation in production:
1. **Data Drift Monitoring:** Track statistical distribution shifts between the training baseline and incoming batches (using **Evidently AI**, **WhyLogs**, or Kolmogorov-Smirnov / PSI tests across `feature_0..feature_19`).
2. **Ground-Truth Ingestion & Concept Drift:** Store every batch input alongside its predicted `target_pred` and a unique `prediction_id` in a feature/prediction store. As actual `target` outcomes become available downstream, join them back to compute rolling **RMSE/MAE** and detect **Concept Drift**.
3. **Automated Retraining Triggers:** Trigger an automated retraining pipeline whenever:
   * Rolling error exceeds a defined SLA threshold,
   * Significant covariate drift is detected across top predictive features, or
   * A scheduled cadence (e.g., monthly/quarterly) is reached with a minimum volume of newly labeled samples.
4. **Champion/Challenger Validation:** Any newly retrained model (*Challenger*) must outperform the active *Champion* model on a holdout temporal validation set before automatic promotion to production.
