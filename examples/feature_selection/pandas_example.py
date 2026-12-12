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
    run_name="pandas_random_forest_rfe",  # Required (str): training run identifier.
    target_col="target",  # Required (str): binary target column (0/1).
    df_train=df_train,  # Required (DataFrame): training population.
    df_oot=df_validation,  # Required (DataFrame): development validation rows.
    # Optional (list[str]): candidate predictors. Default=None.
    feature_cols=candidate_feature_cols,
    model="random_forest",  # Optional (str): classifier. Default="logistic_regression".
    model_params={
        "n_estimators": 50,
        "max_depth": 5,
        "random_state": 42,
    },  # Optional (dict): estimator hyperparameters. Default=None.
    step=2,  # Optional (int): predictors removed per round. Default=1.
    n_feat_final=3,  # Optional (int): predictors to retain. Default=1.
)
print(selection.selected_features)
print(selection.training_result.metrics)
print(selection.output_dir)
