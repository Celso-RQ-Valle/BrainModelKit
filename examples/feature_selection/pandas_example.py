"""Execute Pandas RFE with a generated binary dataset."""

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from brainmodelkit.feature_selection.pandas import rfe

X, y = make_classification(n_samples=500, n_features=6, random_state=42)
candidate_feature_cols = [f"feat_{i}" for i in range(6)]
data = pd.DataFrame(X, columns=candidate_feature_cols).assign(target=y)
df_train, df_validation = train_test_split(
    data, test_size=0.25, random_state=42, stratify=y
)
selection = rfe(
    # Name for this training or selection run.
    run_name="pandas_random_forest_rfe",  # Required: str. No default.
    # Binary label column (0/1 in these examples).
    target_col="target",  # Required: str. No default.
    # Labeled rows used for fitting.
    df_train=df_train,  # Required: DataFrame. No default.
    # Random validation holdout for selection.
    df_oot=df_validation,  # Required: DataFrame. No default.
    # Unique predictor names in model input order.
    feature_cols=candidate_feature_cols,  # Optional: sequence[str]. Default=None.
    # Estimator or supported algorithm.
    model="random_forest",  # Optional: str or estimator. Default='logistic_regression'.
    # Concrete estimator settings using backend-native names. Type: dict.
    model_params={
        "n_estimators": 50,
        "max_depth": 5,
        "random_state": 42,
    },  # Optional. Default=None.
    # Number of predictors removed per elimination round.
    step=2,  # Optional: int. Default=1.
    n_feat_final=3,  # Optional: number of predictors to retain (int). Default=1.
)
print(selection.selected_features)
print(selection.training_result.metrics)
print(selection.output_dir)
