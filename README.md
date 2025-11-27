# AutoML Pipeline - End-to-End MLOps Project

A production-grade MLOps pipeline demonstrating the complete ML lifecycle: feature engineering, orchestrated training, experiment tracking, model deployment, and monitoring.

## 🚀 Features

*   **Feature Engineering**: Robust `sklearn.Pipeline` with `StandardScaler` and `OneHotEncoder` to handle real-world data.
*   **Workflow Orchestration**: **Prefect** flows for automated, resilient training pipelines.
*   **Experiment Tracking**: **MLflow** for logging parameters, metrics, artifacts, and models.
*   **Model Registry**: Automated model registration and promotion to Production stage.
*   **Model Deployment**: Production-ready **FastAPI** server with health checks.
*   **Monitoring**: Request/response logging for drift detection and performance analysis.
*   **CI/CD**: GitHub Actions for automated testing and deployment.
*   **Containerization**: Multi-stage **Docker** builds for optimized production images.
*   **Infrastructure as Code**: Kubernetes deployment manifests included.

## 📂 Project Structure

```text
.
├── .github/workflows/  # CI/CD Pipelines
│   ├── ci.yml          # Continuous Integration
│   └── cd.yml          # Continuous Deployment
├── data/               # Data directory (DVC/lakeFS ready)
├── k8s/                # Kubernetes manifests
├── scripts/            # Utility scripts
│   ├── register_model.py      # Register model to MLflow
│   ├── test_predict.py        # Test prediction endpoint
│   └── analyze_drift.py       # Drift detection analysis
├── src/                # Source code
│   ├── data_loader.py  # Data ingestion with synthetic data
│   ├── train.py        # Modular training functions
│   ├── flow.py         # Prefect workflow orchestration
│   └── server.py       # FastAPI inference server
├── config.py           # Central configuration
├── Dockerfile          # Multi-stage Docker build
├── Makefile            # Command shortcuts
└── requirements.txt    # Python dependencies
```

## 🛠️ Setup & Usage

### Prerequisites
*   Python 3.11+
*   Docker (optional, for containerized deployment)

### 1. Installation
```bash
make install
# or: pip install -r requirements.txt
```

### 2. Training

#### Option A: Run Prefect Flow (Recommended)
The Prefect flow orchestrates the entire training pipeline with automatic retries and task dependencies.

```bash
make flow
# or: python src/flow.py
```

This will:
1. Load synthetic data with categorical features
2. Split into train/test sets
3. Train a `sklearn.Pipeline` (preprocessing + RandomForest)
4. Evaluate and log metrics to MLflow
5. Register the model

#### Option B: Run Training Script Directly
```bash
make train
# or: python -m src.train
```

**View Experiments**: After training, view MLflow UI:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# Visit http://localhost:5000
```

### 3. Model Registration
Register the latest trained model to the MLflow Model Registry and promote it to Production:

```bash
make register
# or: python scripts/register_model.py
```

### 4. Model Serving
Start the FastAPI inference server. It automatically loads the "Production" model from MLflow.

```bash
make serve
# or: uvicorn src.server:app --host 0.0.0.0 --port 8000 --reload
```

**Test the API**:
*   Interactive docs: `http://localhost:8000/docs`
*   Health check: `http://localhost:8000/health`
*   Send prediction: `python scripts/test_predict.py`

### 5. Monitoring & Drift Detection
All predictions are logged to `monitoring_logs.jsonl` with inputs, outputs, and latency.

**View logs in real-time**:
```bash
make monitor
# or: tail -f monitoring_logs.jsonl
```

**Analyze drift**:
```bash
python scripts/analyze_drift.py
```

This compares production data (from logs) to training data and flags features with significant distribution shifts.

### 6. Docker Deployment
Build and run the production container:

```bash
docker build -t automl-server .
docker run -p 8000:8000 \
  -e MLFLOW_TRACKING_URI=sqlite:///mlflow.db \
  automl-server
```

## 🔄 CI/CD Pipelines

### Continuous Integration (`ci.yml`)
Triggers on **Pull Requests** and **pushes to main**.

**Steps**:
1. Install dependencies
2. Run unit tests (`pytest`)
3. Run Prefect flow as smoke test
4. (On main branch) Register model to MLflow

### Continuous Deployment (`cd.yml`)
Triggers on **GitHub Releases**.

**Steps**:
1. Build Docker image
2. Push to GitHub Container Registry (GHCR)
3. Update Kubernetes deployment

## 🧩 Customization Guide

### Swap the Model
1. Edit `src/train.py` → `create_pipeline()`
2. Replace `RandomForestClassifier` with your model (XGBoost, LightGBM, PyTorch, etc.)
3. Update `requirements.txt`
4. Ensure you log with the appropriate MLflow flavor (e.g., `mlflow.pytorch.log_model`)

### Swap the Data
1. Edit `src/data_loader.py` → `load_data()`
2. Replace synthetic data generation with your data source (SQL, S3, CSV, etc.)
3. Update the feature list in `create_pipeline()` to match your schema

### Add More Orchestration
The current Prefect flow is simple. You can extend it to:
*   Add data validation tasks (Great Expectations)
*   Add hyperparameter tuning (Optuna) as a task
*   Add model evaluation gates (only register if accuracy > threshold)
*   Schedule periodic retraining

## 📝 Configuration

Manage settings via `config.py` or **Environment Variables**:

| Variable | Description | Default |
|----------|-------------|---------|
| `MLFLOW_TRACKING_URI` | MLflow server URL | `sqlite:///mlflow.db` |
| `MLFLOW_EXPERIMENT_NAME` | Experiment name | `automl_pipeline` |
| `MODEL_NAME` | Model registry name | `automl_model` |
| `HOST` | Server host | `0.0.0.0` |
| `PORT` | Server port | `8000` |

## 🎯 Interview Talking Points

When presenting this project in interviews, highlight:

1. **Feature Engineering**: "I use `sklearn.Pipeline` to ensure training-serving consistency. The same preprocessing (scaling, encoding) is applied to both training and production data, preventing training-serving skew."

2. **Orchestration**: "I chose Prefect over Airflow for this project because it's more Pythonic and lightweight, but I understand the DAG concepts are transferable. The flow has automatic retries and clear task dependencies."

3. **Monitoring**: "I log all predictions to enable drift detection. In production, I'd send this to a monitoring service like Arize or WhyLabs, but for this demo, I analyze it with a custom script that compares production distributions to training data."

4. **CI/CD**: "The CI pipeline validates that the entire flow runs successfully before merging. On release, the CD pipeline builds a Docker image and deploys to Kubernetes."

5. **Scalability**: "This architecture is designed to scale. The Prefect flow can run on distributed workers, the FastAPI server can be horizontally scaled behind a load balancer, and MLflow can use a remote tracking server and S3 for artifacts."

## 📊 Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.11 |
| ML Framework | Scikit-Learn |
| Orchestration | Prefect |
| Experiment Tracking | MLflow |
| Model Serving | FastAPI |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Deployment | Kubernetes (manifests included) |

## 🧪 Testing

Run tests:
```bash
make test
# or: pytest
```

## 🧹 Cleanup

Remove generated artifacts:
```bash
make clean
```

This removes:
*   Python cache files
*   MLflow runs
*   Monitoring logs
*   Local database

---


