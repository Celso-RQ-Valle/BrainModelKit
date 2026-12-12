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
    run_name="random_forest_demo",  # Required (str): training run identifier.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=feature_cols,  # Required (list[str]): ordered predictors.
    df_train=df_train,  # Required (DataFrame): training population.
    df_oot=df_test,  # Required (DataFrame): held-out evaluation.
    model="random_forest",  # Optional (str): classifier. Default="logistic_regression".
    model_params={
        "n_estimators": 50,
        "max_depth": 5,
        "random_state": 42,
    },  # Optional (dict): estimator hyperparameters. Default=None.
    # Optional (str): rows with all predictors, label optional. Default=None.
    df_scoring=df_test.drop(columns="target"),
)
print(result.metrics)
print(result.output_dir)
