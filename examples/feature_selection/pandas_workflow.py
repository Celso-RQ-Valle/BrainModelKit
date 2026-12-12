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
    df=df_train,  # Required: input rows for this operation (pd.DataFrame). No default.
    # Ordered candidate predictor names. Type: Sequence[str] | None.
    feature_cols=candidate_feature_cols,  # Required for this selector. Default=None.
    # Minimum nonmissing fraction.
    min_completeness=0.70,  # Optional: float. Default=0.7.
).selected_features
candidate_feature_cols = correlation_filter(
    df=df_train,  # Required: input rows for this operation (pd.DataFrame). No default.
    # Ordered candidate predictor names. Type: Sequence[str] | None.
    feature_cols=candidate_feature_cols,  # Required for this selector. Default=None.
    # Selection cutoff for the method-specific statistic.
    threshold=0.90,  # Optional: float. Default=0.9.
).selected_features
iv = information_value(
    df=df_train,  # Required: input rows for this operation (pd.DataFrame). No default.
    # Label column. Type: str.
    target_col="target",  # Required for supervised selection. Signature default=None.
    # Ordered candidate predictor names. Type: Sequence[str] | None.
    feature_cols=candidate_feature_cols,  # Required for this selector. Default=None.
    # Minimum information value for retention.
    min_iv=0.02,  # Optional: float | None. Default=None.
)
candidate_feature_cols = iv.selected_features
print(iv.feature_table)
if not candidate_feature_cols:
    raise ValueError("No features passed the screening thresholds")
result = rfe(
    # Name for this training or selection run.
    run_name="pandas_screened_rfe",  # Required: str. No default.
    # Binary label column (0/1 in these examples).
    target_col="target",  # Required: str. No default.
    # Labeled rows used for fitting.
    df_train=df_train,  # Required: DataFrame. No default.
    # Random validation holdout for selection.
    df_oot=df_validation,  # Required: DataFrame. No default.
    # Ordered candidate names; inferred from feat_ columns when omitted.
    feature_cols=candidate_feature_cols,  # Optional: sequence[str]. Default=None.
    # Final predictor count.
    n_feat_final=min(2, len(candidate_feature_cols)),  # Optional: int. Default=1.
)
print(result.selected_features)
print(result.training_result.metrics)
