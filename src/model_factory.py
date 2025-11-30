"""
Model factory with configurable algorithms and hyperparameter spaces.
Add or remove models as needed for your use case.
"""
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import optuna
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import settings


# =============================================================================
# Model Registry - Add your models here
# =============================================================================
CLASSIFIERS = {
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
    "logistic_regression": LogisticRegression,
}

REGRESSORS = {
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
    "ridge": Ridge,
}


def get_models() -> dict:
    """Get available models based on task type."""
    return CLASSIFIERS if settings.TASK_TYPE == "classification" else REGRESSORS


# =============================================================================
# Hyperparameter Search Spaces
# =============================================================================
def get_search_space(trial: optuna.Trial, model_name: str) -> dict:
    """
    Define Optuna search space for each model.
    Customize ranges based on your data size and compute budget.
    """
    spaces = {
        "random_forest": {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "random_state": settings.RANDOM_STATE,
        },
        "gradient_boosting": {
            "n_estimators": trial.suggest_int("n_estimators", 50, 200),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "random_state": settings.RANDOM_STATE,
        },
        "logistic_regression": {
            "C": trial.suggest_float("C", 0.001, 10, log=True),
            "max_iter": 1000,
            "random_state": settings.RANDOM_STATE,
        },
        "ridge": {
            "alpha": trial.suggest_float("alpha", 0.001, 10, log=True),
            "random_state": settings.RANDOM_STATE,
        },
    }
    return spaces.get(model_name, {})


# =============================================================================
# Pipeline Creation
# =============================================================================
def create_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Create preprocessing pipeline."""
    transformers = []
    
    if numeric_cols:
        transformers.append(('num', StandardScaler(), numeric_cols))
    
    if categorical_cols:
        transformers.append(('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols))
    
    return ColumnTransformer(transformers=transformers, remainder='passthrough')


def create_pipeline(
    model_name: str,
    params: dict,
    numeric_cols: list[str],
    categorical_cols: list[str]
) -> Pipeline:
    """Create full sklearn pipeline with preprocessing and model."""
    models = get_models()
    
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(models.keys())}")
    
    preprocessor = create_preprocessor(numeric_cols, categorical_cols)
    model = models[model_name](**params)
    
    return Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])


def get_default_params(model_name: str) -> dict:
    """Get sensible default parameters for quick training."""
    defaults = {
        "random_forest": {"n_estimators": 100, "max_depth": 10, "random_state": settings.RANDOM_STATE},
        "gradient_boosting": {"n_estimators": 100, "learning_rate": 0.1, "random_state": settings.RANDOM_STATE},
        "logistic_regression": {"C": 1.0, "max_iter": 1000, "random_state": settings.RANDOM_STATE},
        "ridge": {"alpha": 1.0, "random_state": settings.RANDOM_STATE},
    }
    return defaults.get(model_name, {"random_state": settings.RANDOM_STATE})
