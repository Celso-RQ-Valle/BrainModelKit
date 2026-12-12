# Feature Importance: feature_importance_selection

[Method index](../feature_selection.md#api-quick-reference) · [README quickstart](https://github.com/Celso-RQ-Valle/BrainModelKit#feature-selection)

Examples use preprocessed training data unless explicitly labeled held-out.
See the [complete runnable workflows](../../examples/feature_selection/README.md).

## Signatures

### PySpark

```python
def feature_importance_selection(
    df_train,
    target_col=None,
    feature_cols=None,
    *,
    df_oot=None,
    df_scoring=None,
    run_name="feature_selection",
    n_tiles=10,
    model="random_forest",
    model_params=None,
    threshold=None,
    top_k=None,
    random_state=42,
): ...
```

### Pandas

```python
def feature_importance_selection(
    df_train,
    target_col=None,
    feature_cols=None,
    *,
    df_oot=None,
    df_scoring=None,
    run_name="feature_selection",
    model="random_forest",
    model_params=None,
    threshold=None,
    top_k=None,
    random_state=42,
): ...
```

The listings show accepted arguments and defaults. Pass optional controls by
keyword; permutation requires a fitted model first and RFE requires run_name first.

## Parameters

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df_train` | backend DataFrame | Yes | No default | Training DataFrame for the selected backend. Fit selection on development/training rows only. | `df_train` |
| `target_col` | str or None | Yes for this selector | `None` | Target column name; exclude it from feature_cols. Required for supervised methods. Spark requires both 0 and 1; Pandas class support is described below. | `'target'` |
| `feature_cols` | Sequence[str] or None | Yes for this selector | `None` | Explicit nonempty ordered list of unique existing feature names. RFE alone can infer names starting feat_. Selection outputs preserve this order. | `["income", "age"]` |
| `df_oot` | backend DataFrame or None | No | `None` | Optional labeled validation frame for final evaluation. | `df_validation` |
| `df_scoring` | backend DataFrame or None | No | `None` | Optional unlabeled frame to score with the final selected-feature classifier; requires OOT evaluation. RFE scores it only at the final fit. | `df_scoring` |
| `run_name` | str | No | `'feature_selection'` | Label used for final training outputs or RFE iteration reports. | `'final'` |
| `model` | str or estimator | No | `'random_forest'` | Named or compatible native estimator; permutation requires an already fitted model. Model restrictions and return schemas are explained below. | `'logistic_regression'` |
| `model_params` | dict or None | No | `None` | Optional dictionary of native estimator parameters: Spark camelCase, pandas snake_case. Custom estimators are copied/cloned. | `{"max_iter": 100} (pandas)` |
| `threshold` | float or None | No | `None` | Inclusive score cutoff; None disables it. For correlation, reject at absolute correlation >= threshold in [0,1]. | `None` |
| `top_k` | int or None | No | `None` | Optional positive integer rank limit no larger than candidate count. Intersects other gates; ties favor input order. | `None` |
| `random_state` | int | No | `42` | Seed for supported random estimators/resampling. Spark partition/order changes may still change results. | `42` |
| `n_tiles` (Spark only) | int | No | `10` | Spark training/RFE metric approximation resolution; integer >=2. | `10` |

## Returns and errors

Returns `SelectionResult`. Read `selected_features`, `rejected_features`, and
`feature_table`; method-specific fields are explained below. An empty selection
is valid and must be handled before fitting another model.

Invalid columns, duplicate names, empty inputs, incompatible targets, nonfinite
numeric inputs, or out-of-range controls raise validation errors. Quality methods
and IV have their documented missing-value exceptions. Optional model dependencies
raise installation errors when unavailable. Backend estimator errors, such as
invalid model parameters or inadequate CV class counts, are propagated.


## Example setup

Use the [Spark setup](spark.md#example-data) or the [pandas setup](setup.md). From the repository root, run `python examples/feature_selection/method_example.py --backend spark --method feature_importance_selection`. Use `--backend pandas` for the pandas example.

## How it works

**Supervised; native Spark and pandas.** `feature_importance_selection` fits a
fresh estimator and ranks its native tree importance or absolute linear
coefficient. The signed binary coefficient remains in `importance`; coefficient
arrays are also in `coefficients`. For Pandas multiclass models, the coefficient
L2 norm across classes determines importance and all signed coefficients remain
in diagnostics. Training/RFE's importance record convention is reused.

**Spark** | [Example data](spark.md#example-data)

```python
from brainmodelkit.feature_selection.pyspark import feature_importance_selection

result = feature_importance_selection(
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    df_oot=None,  # Optional: held-out labeled evaluation rows (DataFrame | None). Default=None.
    df_scoring=None,  # Optional: rows with all predictors, label optional (DataFrame | None). Default=None.
    run_name="feature_selection",  # Optional: name for this training or selection run (str). Default='feature_selection'.
    n_tiles=10,  # Optional: number of ordered score groups (int). Default=10.
    model="decision_tree",  # Optional: estimator or supported algorithm (str or estimator). Default='random_forest'.
    model_params=None,  # Optional: concrete estimator settings using backend-native names (dict | None). Default=None.
    threshold=None,  # Optional: selection cutoff for the method-specific statistic (float | None). Default=None.
    top_k=1,  # Optional: maximum number of highest-ranked predictors (int | None). Default=None.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
)
print(result.selected_features)
```

**pandas** | [Example data](setup.md)

```python
from brainmodelkit.feature_selection.pandas import feature_importance_selection

result = feature_importance_selection(
    df_train=df,  # Required: labeled rows used for fitting (pd.DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    df_oot=None,  # Optional: held-out labeled evaluation rows (pd.DataFrame | None). Default=None.
    df_scoring=None,  # Optional: rows with all predictors, label optional (pd.DataFrame | None). Default=None.
    run_name="feature_selection",  # Optional: name for this training or selection run (str). Default='feature_selection'.
    model="random_forest",  # Optional: estimator or supported algorithm (str or estimator). Default='random_forest'.
    model_params={
        "n_estimators": 100
    },  # Optional: concrete estimator settings using backend-native names (dict | None). Default=None.
    threshold=None,  # Optional: selection cutoff for the method-specific statistic (float | None). Default=None.
    top_k=5,  # Optional: maximum number of highest-ranked predictors (int | None). Default=None.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
)
```

Supported names are `logistic_regression`, `decision_tree`, `random_forest`,
`gradient_boosting`, and `lightgbm`, plus compatible estimator instances.
Spark estimators are copied and pandas estimators are cloned. Use native parameter
names in `model_params` (e.g. Spark `numTrees`). Named stochastic estimators use
`random_state=42`/Spark seed by default; custom estimator randomness remains the
caller's responsibility. Pandas LightGBM needs its optional extra. Spark LightGBM
requires SynapseML and matching JVM packages configured outside BrainModelKit.

Outputs include `feature`, `importance`, `ranking`, and `selected`, plus `model`.
With no `df_oot`, no OOT scoring is performed. When `df_oot` is supplied, selected
features are refitted for final evaluation; see [evaluation outputs](../feature_selection.md#evaluation-outputs).
Without OOT evaluation Spark returns a native classifier expecting an assembled
`features` vector; after OOT evaluation `model` is the final raw-column training
pipeline and `selection_model` retains the original native selector model.
Models must expose one finite native importance per feature; arbitrary pipelines
without a compatible importance attribute are not implicitly unwrapped.

Use this when importance should reflect a model family. Tree impurity importance
can favor high-cardinality features, and correlated predictors can share or mask
importance. Coefficient magnitudes depend on scaling. An importance is not a
causal effect and does not guarantee held-out benefit. Use permutation or temporal
evaluation where those limitations matter.

## Computational cost and practical limits

Typical relative cost: **moderate to high**, with overlapping tiers across methods.
This is an implementation-based estimate, not a benchmark or a universal ranking.
Spark: one native model fit. Pandas: one estimator fit.
Rows, feature count, cardinality, iterations, folds, and the chosen estimator can
change which method dominates. Use this method for capture model-specific signal when justified;
do not run every selector as a fixed pipeline.

See the [backend comparison](../selection-costs.md) for an ordered shortlist
and [input contracts](../feature_selection.md) before comparing scores.
