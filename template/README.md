# ML Project Template

A production-ready ML pipeline template with MLflow tracking, Prefect orchestration, FastAPI serving, and Kubernetes deployment.

## Quick Start

```bash
# 1. Create new project from template
cookiecutter gh:YOUR_USERNAME/ml-template
# OR copy this folder and rename

# 2. Install dependencies
make install

# 3. Configure your project
cp .env.example .env
# Edit .env with your settings

# 4. Train a model
make train

# 5. Register model
make register

# 6. Serve locally
make serve
```

## Project Structure

```
├── config.py              # Centralized configuration
├── src/
│   ├── data_loader.py     # Data loading & validation (CUSTOMIZE THIS)
│   ├── model_factory.py   # Model creation & hyperparameter spaces
│   ├── train.py           # Training logic with Optuna
│   ├── evaluate.py        # Evaluation metrics & artifacts
│   ├── flow.py            # Prefect orchestration
│   └── server.py          # FastAPI inference server
├── scripts/
│   ├── register_model.py  # Model registry management
│   └── analyze_drift.py   # Data drift detection
├── tests/
│   └── test_model.py      # Model tests
├── k8s/                   # Kubernetes manifests
├── Dockerfile
├── Makefile
└── requirements.txt
```

## Customization Guide

### 1. Define Your Data (`src/data_loader.py`)
- Implement `load_data()` to load your dataset
- Define your schema in `get_schema()`
- Adjust `get_feature_columns()` for your features

### 2. Configure Models (`src/model_factory.py`)
- Add/remove models in `MODELS` dict
- Define hyperparameter search spaces in `get_search_space()`

### 3. Set Metrics (`src/evaluate.py`)
- Choose classification or regression metrics
- Add custom metrics as needed

### 4. Environment Variables
See `.env.example` for all configuration options.

## Commands

| Command | Description |
|---------|-------------|
| `make install` | Install dependencies |
| `make train` | Train with Optuna tuning |
| `make train-smoke` | Quick test run |
| `make flow` | Run Prefect flow |
| `make serve` | Start API server |
| `make register` | Register best model |
| `make drift` | Analyze data drift |
| `make test` | Run tests |
| `make lint` | Lint code |
| `make docker-build` | Build Docker image |
