"""Run from the repository root after installing .[pandas]."""

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from brainmodelkit.training.pandas import train_model

X, y = make_classification(n_samples=500, n_features=6, random_state=42)
feature_cols = [f"feature_{i}" for i in range(6)]
data = pd.DataFrame(X, columns=feature_cols).assign(target=y)
df_train, df_test = train_test_split(data, test_size=0.25, random_state=42, stratify=y)
result = train_model(
    # Name for this training or selection run.
    run_name="random_forest_demo",  # Required: str. No default.
    # Binary label column (0/1 in these examples).
    target_col="target",  # Required: str. No default.
    # Unique predictor names in model input order.
    feature_cols=feature_cols,  # Required: sequence[str]. No default.
    # Labeled rows used for fitting.
    df_train=df_train,  # Required: DataFrame. No default.
    # Random test rows for evaluation.
    df_oot=df_test,  # Required: DataFrame. No default.
    # Estimator or supported algorithm.
    model="random_forest",  # Optional: str or estimator. Default='logistic_regression'.
    # Concrete estimator settings using backend-native names. Type: dict.
    model_params={
        "n_estimators": 50,
        "max_depth": 5,
        "random_state": 42,
    },  # Optional. Default=None.
    # Rows with all predictors, label optional.
    df_scoring=df_test.drop(columns="target"),  # Optional: DataFrame. Default=None.
)
print(result.metrics)
print(result.output_dir)
