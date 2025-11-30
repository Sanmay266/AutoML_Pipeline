# AutoML Pipeline

An end-to-end automated machine learning pipeline that handles data validation, model selection, hyperparameter tuning, experiment tracking, model registry, and production deployment.

## Features

- **Automated Model Selection**: Optuna finds the best model (RandomForest, GradientBoosting, LogisticRegression, Ridge) and hyperparameters
- **Data Validation**: Pandera schemas ensure data quality before training
- **Data Versioning**: DVC integration for reproducible experiments
- **Experiment Tracking**: MLflow logs all parameters, metrics, and artifacts
- **Model Registry**: Champion/challenger pattern with automatic promotion
- **Production Serving**: FastAPI with health probes and monitoring
- **Drift Detection**: Statistical tests (KS, Chi-squared) to detect data drift
- **Container Ready**: Docker + Kubernetes deployment with resource limits

## Architecture

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│    Data     │───▶│  Training   │───▶│  Registry   │───▶│   Serving   │
│  Validation │    │  + Optuna   │    │  + MLflow   │    │  + FastAPI  │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
       │                  │                  │                  │
       ▼                  ▼                  ▼                  ▼
   Pandera           Auto-tuning        Champion/          REST API
   Schemas           Best model         Challenger         /predict
```

## Quick Start

```bash
# 1. Clone
git clone https://github.com/Sanmay266/AutoML_Pipeline.git
cd AutoML_Pipeline

# 2. Configure
cp .env.example .env
# Edit .env: set TASK_TYPE, TARGET_COLUMN, DATA_PATH

# 3. Install
make install

# 4. Train (auto-selects best model)
make train

# 5. Register to MLflow
make register

# 6. Serve
make serve
```

## Project Structure

```
├── config.py              # Configuration
├── src/
│   ├── data_loader.py     # Data loading & validation
│   ├── model_factory.py   # Model definitions & search spaces
│   ├── train.py           # AutoML training with Optuna
│   ├── evaluate.py        # Metrics (classification/regression)
│   ├── dvc_utils.py       # Data versioning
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
TARGET_COLUMN=target        # your label column
MODEL_NAME=my_model         # MLflow registry name
DATA_PATH=data/train.csv    # path to your data
OPTUNA_TIMEOUT=300          # tuning time in seconds
OPTUNA_TRIALS=100           # max tuning trials
```

## Usage

### Training

```bash
make train          # Full AutoML (model selection + tuning)
make train-smoke    # Quick test run
```

Output:
```
📊 Loading data...
   Train: 800, Test: 200
🔍 Starting Optuna optimization...
✅ Best model: gradient_boosting
✅ Best params: {'n_estimators': 150, 'learning_rate': 0.08}
📈 Metrics: {'accuracy': 0.87, 'f1': 0.85}
```

### Model Registry

```bash
make register       # Register + promote if better than current champion
make register-force # Force promotion
```

### Serving

```bash
make serve          # Start API server

# Make predictions
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"data": [{"feature_0": 1.0, "feature_1": 0.5, "category": "A"}]}'
```

### Monitoring

```bash
make drift          # Analyze data drift
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/ready` | GET | Readiness probe |
| `/predict` | POST | Make predictions |
| `/model/info` | GET | Model metadata |

## Customization

### Add Your Data

1. Place data in `data/` folder
2. Update `.env` with `DATA_PATH`
3. Edit `src/data_loader.py` → `get_schema()` for your columns

### Add New Models

Edit `src/model_factory.py`:

```python
from xgboost import XGBClassifier

CLASSIFIERS = {
    "random_forest": RandomForestClassifier,
    "xgboost": XGBClassifier,  # Add new model
}
```

## Commands

| Command | Description |
|---------|-------------|
| `make install` | Install dependencies |
| `make train` | Run AutoML training |
| `make train-smoke` | Quick test |
| `make register` | Register model to MLflow |
| `make serve` | Start API server |
| `make drift` | Run drift analysis |
| `make test` | Run tests |
| `make docker-build` | Build Docker image |

## Deployment

### Docker

```bash
make docker-build
docker run -p 8000:8000 ml-model-server
```

### Kubernetes

```bash
kubectl apply -f k8s/
```

## Tech Stack

- **ML**: scikit-learn, Optuna
- **Tracking**: MLflow
- **Data**: Pandas, Pandera, DVC
- **API**: FastAPI, Uvicorn
- **Deployment**: Docker, Kubernetes

## License

MIT
