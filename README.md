# ML Project Template

Production-ready ML pipeline template with MLflow tracking, Optuna tuning, FastAPI serving, and Kubernetes deployment.

## Features

- **Multi-model support**: RandomForest, GradientBoosting, LogisticRegression, Ridge (easily extensible)
- **Auto hyperparameter tuning**: Optuna with configurable search spaces
- **Data validation**: Pandera schemas for input validation
- **Data versioning**: DVC integration for dataset tracking
- **Model registry**: MLflow with aliases (champion/challenger pattern)
- **Drift detection**: Statistical tests (KS, Chi-squared) for monitoring
- **Production serving**: FastAPI with health probes
- **Container ready**: Docker + Kubernetes manifests

## Quick Start

```bash
# 1. Clone this repo for a new project
git clone https://github.com/YOUR_USERNAME/ml-template my-ml-project
cd my-ml-project

# 2. Setup environment
cp .env.example .env
# Edit .env with your settings

# 3. Install
make install

# 4. Train
make train

# 5. Register & serve
make register
make serve
```

## Project Structure

```
├── config.py              # Configuration (env-based)
├── src/
│   ├── data_loader.py     # Data loading & validation ← CUSTOMIZE THIS
│   ├── model_factory.py   # Model definitions & search spaces
│   ├── train.py           # Training with Optuna
│   ├── evaluate.py        # Metrics (classification/regression)
│   ├── dvc_utils.py       # Data versioning utilities
│   └── server.py          # FastAPI inference server
├── scripts/
│   ├── register_model.py  # Model registry management
│   └── analyze_drift.py   # Drift detection
├── tests/
├── k8s/                   # Kubernetes manifests
├── Dockerfile
└── Makefile
```

## Configuration

Edit `.env`:

```bash
TASK_TYPE=classification    # or "regression"
TARGET_COLUMN=target        # your target column name
MODEL_NAME=my_model         # MLflow registry name
DATA_PATH=data/train.csv    # path to your data
```

## Customization Guide

### 1. Data Loading (Required)

Edit `src/data_loader.py`:

```python
def load_data(path=None, **kwargs):
    # Load from CSV
    return pd.read_csv(path or settings.DATA_PATH)

def get_schema():
    # Define your data schema
    return pa.DataFrameSchema({
        "age": pa.Column(int, pa.Check.ge(0)),
        "income": pa.Column(float),
        "category": pa.Column(str, pa.Check.isin(["A", "B", "C"])),
        "target": pa.Column(int, pa.Check.isin([0, 1])),
    })
```

### 2. Add Models (Optional)

Edit `src/model_factory.py`:

```python
from xgboost import XGBClassifier

CLASSIFIERS = {
    "random_forest": RandomForestClassifier,
    "xgboost": XGBClassifier,  # Add new model
}

def get_search_space(trial, model_name):
    spaces = {
        "xgboost": {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
        },
    }
```

### 3. Custom Metrics (Optional)

Edit `src/evaluate.py` to add domain-specific metrics.

## Commands

| Command | Description |
|---------|-------------|
| `make install` | Install dependencies |
| `make train` | Train with Optuna tuning |
| `make train-smoke` | Quick test run |
| `make register` | Register best model to MLflow |
| `make serve` | Start FastAPI server |
| `make drift` | Run drift analysis |
| `make test` | Run tests |
| `make docker-build` | Build Docker image |

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/ready` | GET | Readiness probe |
| `/predict` | POST | Make predictions |
| `/model/info` | GET | Model metadata |

### Prediction Example

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"data": [{"feature_0": 1.0, "feature_1": 0.5, "category": "A"}]}'
```

## Data Versioning with DVC

```bash
# Initialize DVC
dvc init
dvc remote add -d storage s3://my-bucket/data

# Track data
dvc add data/train.csv
git add data/train.csv.dvc .gitignore
git commit -m "Add training data v1"
dvc push

# Pull data on another machine
dvc pull
```

## Deployment

### Docker

```bash
make docker-build
docker run -p 8000:8000 -e MODEL_URI=models:/my_model@champion ml-model-server
```

### Kubernetes

```bash
# Update image in k8s/deployment.yaml
kubectl apply -f k8s/
```

## License

MIT
