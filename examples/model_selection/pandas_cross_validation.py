"""Small Pandas CV example."""

import pandas as pd
from sklearn.datasets import make_classification

from brainmodelkit.model_selection.pandas import cross_validate

X, y = make_classification(n_samples=100, n_features=3, n_redundant=0, random_state=42)
df = pd.DataFrame(X, columns=["x1", "x2", "x3"])
df["target"] = y
result = cross_validate(
    df=df,  # Required: input rows for this operation (pd.DataFrame). No default.
    # Binary label column (0/1 in these examples).
    target_col="target",  # Required: str. No default.
    # Unique predictor names in model input order.
    feature_cols=["x1", "x2", "x3"],  # Required: Sequence[str]. No default.
    # Estimator or supported algorithm.
    model="logistic_regression",  # Required: str or estimator. No default.
)
print(result.fold_metrics)
print(result.summary)
