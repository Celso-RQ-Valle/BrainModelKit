"""Small Pandas CV example."""

import pandas as pd
from sklearn.datasets import make_classification

from brainmodelkit.model_selection.pandas import cross_validate

X, y = make_classification(n_samples=100, n_features=3, n_redundant=0, random_state=42)
df = pd.DataFrame(X, columns=["x1", "x2", "x3"])
df["target"] = y
result = cross_validate(
    df=df,  # Required (DataFrame): input rows.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=["x1", "x2", "x3"],  # Required (list[str]): ordered predictors.
    model="logistic_regression",  # Required (str): classifier.
)
print(result.fold_metrics)
print(result.summary)
