import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

def load_data(n_samples=1000, n_features=20, random_state=42):
    """
    Generates a synthetic classification dataset.
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=10,
        n_redundant=5,
        random_state=random_state
    )
    
    # Convert to DataFrame for realism
    feature_names = [f"feature_{i}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_names)
    
    # Add a categorical column to justify OneHotEncoder
    # Randomly assign 'A', 'B', or 'C'
    rng = np.random.RandomState(random_state)
    df['category'] = rng.choice(['A', 'B', 'C'], size=n_samples)
    
    df['target'] = y
    
    return df

def get_train_test_split(df, test_size=0.2, random_state=42):
    """
    Splits data into train and test sets.
    """
    X = df.drop('target', axis=1)
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    return X_train, X_test, y_train, y_test
