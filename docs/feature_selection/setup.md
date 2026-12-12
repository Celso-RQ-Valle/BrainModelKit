# Shared setup for method examples

For Spark, run the [native Spark example setup](spark.md#example-data).

## pandas setup

The pandas per-method snippets use these names. Run this setup once in a notebook,
then run the snippet for the chosen method. Install `BrainModelKit[pandas]`;
add the `boruta` extra for Pandas Boruta. For a standalone executable example use
[method_example.py](../../examples/feature_selection/method_example.py).

```python
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from brainmodelkit.feature_selection.pandas import feature_importance_selection

x, y = make_classification(
    n_samples=500, n_features=6, n_informative=3, n_redundant=0, random_state=42
)
candidate_feature_cols = [f"feat_{i}" for i in range(6)]
data = pd.DataFrame(x, columns=candidate_feature_cols).assign(target=y)
df_train, df_validation = train_test_split(
    data, stratify=y, random_state=42, test_size=0.25
)
df_train = df_train.assign(reference_date="development")
df = df_train
df_counts = df.copy()
df_counts[candidate_feature_cols] = (df[candidate_feature_cols] > 0).astype(int)
count_feature_cols = candidate_feature_cols
model = feature_importance_selection(
    df_train=df,  # Required: labeled rows used for fitting (pd.DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
).model
fitted_model = model
```

The numeric columns are finite and require no imputation for this synthetic demo.
For real data, fit preprocessing on training rows and respect validation fold
boundaries. `reference_date` here is a display group, not a realistic time split.
The [Spark setup](spark.md#example-data) creates equivalent demonstration variables
directly with Spark expressions.
