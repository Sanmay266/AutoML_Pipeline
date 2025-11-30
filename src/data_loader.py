"""
Data loading and validation module.
CUSTOMIZE THIS FILE FOR YOUR PROJECT.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification, make_regression
import pandera as pa
from pandera.typing import DataFrame
import subprocess
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import settings


# =============================================================================
# CUSTOMIZE: Define your data schema
# =============================================================================
def get_schema() -> pa.DataFrameSchema:
    """
    Define validation schema for your data.
    Customize this for your specific dataset.
    """
    return pa.DataFrameSchema(
        columns={
            # Numeric features - adjust ranges as needed
            **{f"feature_{i}": pa.Column(float, nullable=False) 
               for i in range(20)},
            # Categorical features
            "category": pa.Column(str, pa.Check.isin(["A", "B", "C"]), nullable=False),
            # Target
            settings.TARGET_COLUMN: pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
        },
        coerce=True,
    )


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """
    Return (numeric_columns, categorical_columns) for preprocessing.
    Customize based on your data.
    """
    target = settings.TARGET_COLUMN
    all_cols = [c for c in df.columns if c != target]
    
    numeric_cols = df[all_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df[all_cols].select_dtypes(include=['object', 'category']).columns.tolist()
    
    return numeric_cols, categorical_cols


# =============================================================================
# CUSTOMIZE: Implement your data loading
# =============================================================================
def load_data(path: str | None = None, use_dvc: bool = True, **kwargs) -> pd.DataFrame:
    """
    Load your dataset. Customize this function.
    
    Options:
    1. Load from CSV/Parquet (with optional DVC pull)
    2. Load from database
    3. Load from cloud storage
    4. Generate synthetic data (for testing)
    
    Args:
        path: Path to data file
        use_dvc: If True, run dvc pull before loading (ensures latest version)
    """
    path = path or settings.DATA_PATH
    
    # Option 1: Load from DVC-tracked file
    if path and use_dvc:
        dvc_file = Path(f"{path}.dvc")
        if dvc_file.exists():
            print(f"📥 Pulling data from DVC: {path}")
            try:
                subprocess.run(["dvc", "pull", path], check=True, capture_output=True)
            except subprocess.CalledProcessError:
                print("⚠️  DVC pull failed, using local file if exists")
    
    # Option 2: Load from file
    if path and Path(path).exists():
        print(f"📂 Loading data from: {path}")
        if path.endswith('.parquet'):
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)
        return validate_data(df)
    
    # Option 3: Generate synthetic data (default for demo)
    print("⚠️  No data path provided, generating synthetic data...")
    return generate_synthetic_data(**kwargs)


def generate_synthetic_data(
    n_samples: int = 1000,
    n_features: int = 20,
    random_state: int | None = None
) -> pd.DataFrame:
    """Generate synthetic data for testing."""
    random_state = random_state or settings.RANDOM_STATE
    
    if settings.TASK_TYPE == "classification":
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=10,
            n_redundant=5,
            random_state=random_state
        )
    else:
        X, y = make_regression(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=10,
            random_state=random_state
        )
    
    feature_names = [f"feature_{i}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_names)
    
    # Add categorical feature
    rng = np.random.RandomState(random_state)
    df['category'] = rng.choice(['A', 'B', 'C'], size=n_samples)
    df[settings.TARGET_COLUMN] = y.astype(int) if settings.TASK_TYPE == "classification" else y
    
    return df


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate data against schema."""
    schema = get_schema()
    try:
        return schema.validate(df)
    except pa.errors.SchemaError as e:
        print(f"❌ Data validation failed: {e}")
        raise


# =============================================================================
# Train/Test Split
# =============================================================================
def get_train_test_split(
    df: pd.DataFrame,
    test_size: float | None = None,
    stratify: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split data into train and test sets."""
    test_size = test_size or settings.TEST_SIZE
    target = settings.TARGET_COLUMN
    
    X = df.drop(target, axis=1)
    y = df[target]
    
    stratify_col = y if (stratify and settings.TASK_TYPE == "classification") else None
    
    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=settings.RANDOM_STATE,
        stratify=stratify_col
    )


# =============================================================================
# DVC Integration Helpers
# =============================================================================
def save_data(df: pd.DataFrame, path: str, track_with_dvc: bool = True, message: str | None = None):
    """
    Save data and optionally track with DVC.
    
    Args:
        df: DataFrame to save
        path: Output path (.csv or .parquet)
        track_with_dvc: Whether to track with DVC
        message: Git commit message for the data version
    """
    # Ensure directory exists
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    
    # Save data
    if path.endswith('.parquet'):
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)
    print(f"💾 Saved data to: {path}")
    
    # Track with DVC
    if track_with_dvc:
        from src.dvc_utils import track_data
        track_data(path, message=message)


def load_data_version(path: str, version_tag: str) -> pd.DataFrame:
    """
    Load a specific version of the data.
    
    Args:
        path: Path to data file
        version_tag: Git tag for the data version
    """
    from src.dvc_utils import checkout_data_version
    
    # Checkout specific version
    checkout_data_version(version_tag)
    
    # Load data
    return load_data(path, use_dvc=False)
