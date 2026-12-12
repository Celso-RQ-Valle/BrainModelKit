"""Compose Pandas filters and existing RFE on a reproducible development split."""

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from brainmodelkit.feature_selection.pandas import (
    completeness,
    correlation_filter,
    information_value,
    rfe,
)

x, y = make_classification(n_samples=300, n_features=6, random_state=42)
candidate_feature_cols = [f"feat_{i}" for i in range(6)]
df = pd.DataFrame(x, columns=candidate_feature_cols).assign(target=y)
df_train, df_validation = train_test_split(
    df, test_size=0.25, stratify=y, random_state=42
)

candidate_feature_cols = completeness(
    df=df_train,  # Required (DataFrame): training population.
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    # Optional (float): minimum nonmissing fraction. Default=0.7.
    min_completeness=0.70,
).selected_features
candidate_feature_cols = correlation_filter(
    df=df_train,  # Required (DataFrame): training population.
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    threshold=0.90,  # Optional (float): selection threshold. Default=0.9.
).selected_features
iv = information_value(
    df=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    # Optional (float): minimum information value for retention. Default=None.
    min_iv=0.02,
)
candidate_feature_cols = iv.selected_features
print(iv.feature_table)
if not candidate_feature_cols:
    raise ValueError("No features passed the screening thresholds")
result = rfe(
    run_name="pandas_screened_rfe",  # Required (str): training run identifier.
    target_col="target",  # Required (str): binary target column (0/1).
    df_train=df_train,  # Required (DataFrame): training population.
    df_oot=df_validation,  # Required (DataFrame): development validation rows.
    # Optional (list[str]): candidate predictors. Default=None.
    feature_cols=candidate_feature_cols,
    # Optional (int): final predictor count. Default=1.
    n_feat_final=min(2, len(candidate_feature_cols)),
)
print(result.selected_features)
print(result.training_result.metrics)
