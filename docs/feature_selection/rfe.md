# RFE: rfe

[Method index](../feature_selection.md#api-quick-reference) · [README quickstart](https://github.com/Celso-RQ-Valle/BrainModelKit#feature-selection)

Examples use preprocessed training data unless explicitly labeled held-out.
See the [complete runnable workflows](../../examples/feature_selection/README.md).

## Signatures

### PySpark

```python
def rfe(
    run_name,
    target_col,
    df_train,
    df_oot,
    feature_cols=None,
    model="logistic_regression",
    *,
    step=1,
    n_feat_final=1,
    model_params=None,
    output_dir="feature_selection_runs",
    df_scoring=None,
    mlflow_logging=False,
    signature=False,
    save_model_to=None,
    n_tiles=10,
): ...
```

### Pandas

```python
def rfe(
    run_name,
    target_col,
    df_train,
    df_oot,
    feature_cols=None,
    model="logistic_regression",
    *,
    step=1,
    n_feat_final=1,
    model_params=None,
    output_dir="feature_selection_runs",
    df_scoring=None,
    mlflow_logging=False,
    signature=False,
    save_model_to=None,
): ...
```

The listings show accepted arguments and defaults. Pass optional controls by
keyword; permutation requires a fitted model first and RFE requires run_name first.

## Parameters

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `run_name` | str | Yes | No default | Label used for final training outputs or RFE iteration reports. | `'final'` |
| `target_col` | str | Yes | No default | Target column name; exclude it from feature_cols. Required for supervised methods. Spark requires both 0 and 1; Pandas class support is described below. | `'target'` |
| `df_train` | DataFrame | Yes | No default | Training DataFrame for the selected backend. Fit selection on development/training rows only. | `df_train` |
| `df_oot` | DataFrame | Yes | No default | Required labeled validation frame used to report metrics for each fitted subset. | `df_validation` |
| `feature_cols` | Sequence[str] | No | `None` | Explicit nonempty ordered list of unique existing feature names. RFE alone can infer names starting feat_. Selection outputs preserve this order. | `["income", "age"]` |
| `model` | str or estimator | No | `'logistic_regression'` | Named or compatible native estimator; permutation requires an already fitted model. Model restrictions and return schemas are explained below. | `'logistic_regression'` |
| `step` | int | No | `1` | Positive integer number of weakest features removed per RFE/RFECV step; final removal is clipped to the minimum. | `1` |
| `n_feat_final` | int | No | `1` | RFE's required final count, integer between 1 and initial feature count. OOT metrics do not optimize this count. | `1` |
| `model_params` | dict[str, object] | No | `None` | Optional dictionary of native estimator parameters: Spark camelCase, pandas snake_case. Custom estimators are copied/cloned. | `{"max_iter": 100} (pandas)` |
| `output_dir` | str or Path | No | `'feature_selection_runs'` | Root of RFE's unique run directory, with per-fit reports and history.json/selected_features.json. RFE has filesystem side effects. | `'training_runs'` |
| `df_scoring` | DataFrame | No | `None` | Optional unlabeled frame to score with the final selected-feature classifier; requires OOT evaluation. RFE scores it only at the final fit. | `df_scoring` |
| `save_model_to` | str | No | `None` | Optional model destination for each fit: `folder`, `mlflow`, or `none`. With `none`, RFE still writes `history.json` and `selected_features.json` and returns the final model in memory. Use this mode for selection on machines without a configured Spark model writer. Omitting the option preserves the historical destination. | `'none'` |
| `mlflow_logging` | bool | No | `False` | Historical RFE persistence toggle; True sends model persistence to MLflow, False uses local folders. Requires configured optional MLflow when enabled. | `False` |
| `signature` | bool | No | `False` | Whether to request an MLflow model signature for RFE persistence; requires the optional dependency. | `False` |
| `n_tiles` (Spark only) | int | No | `10` | Spark training/RFE metric approximation resolution; integer >=2. | `10` |

## Returns and errors

Returns `RFEResult`, containing `selected_features`, `rejected_features`, the final
`training_result`, per-iteration `history`, and a unique `output_dir`.

Invalid columns, duplicate names, empty inputs, incompatible targets, nonfinite
numeric inputs, or out-of-range controls raise validation errors. Quality methods
and IV have their documented missing-value exceptions. Optional model dependencies
raise installation errors when unavailable. Backend estimator errors, such as
invalid model parameters or inadequate CV class counts, are propagated.


## Example setup

Use the [Spark setup](spark.md#example-data) or the [pandas setup](setup.md). From the repository root, run `python examples/feature_selection/method_example.py --backend spark --method rfe`. Use `--backend pandas` for the pandas example.

## How it works

**Supervised; native Spark and pandas.** The original RFE API and implementation
remain available at both backend import paths. RFE is the recursive elimination
mechanism: fit, calculate native importance, remove the weakest features, refit,
and repeat until `n_feat_final` remain. The final subset is fitted and evaluated.

**Spark** | [Example data](spark.md#example-data)

```python
from brainmodelkit.feature_selection.pyspark import rfe

result = rfe(
    run_name="example",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_validation,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    feature_cols=candidate_feature_cols,  # Optional: unique predictor names in model input order (sequence[str]). Default=None.
    model="logistic_regression",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    step=1,  # Optional: number of predictors removed per elimination round (int). Default=1.
    n_feat_final=1,  # Optional: number of predictors to retain (int). Default=1.
    model_params=None,  # Optional: concrete estimator settings using backend-native names (dict). Default=None.
    output_dir="feature_selection_runs",  # Optional: parent directory for saved run artifacts (str). Default='feature_selection_runs'.
    df_scoring=None,  # Optional: rows with all predictors, label optional (DataFrame). Default=None.
    mlflow_logging=False,  # Optional: legacy MLflow logging switch (bool). Default=False.
    signature=False,  # Optional: infer an MLflow model signature (bool). Default=False.
    n_tiles=10,  # Optional: number of ordered score groups (int). Default=10.
)
print(result.selected_features)
```

**pandas** | [Example data](setup.md)

```python
from brainmodelkit.feature_selection.pandas import rfe

result = rfe(
    run_name="credit_rfe",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_validation,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    feature_cols=candidate_feature_cols,  # Optional: unique predictor names in model input order (sequence[str]). Default=None.
    model="random_forest",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    step=2,  # Optional: number of predictors removed per elimination round (int). Default=1.
    n_feat_final=3,  # Optional: number of predictors to retain (int). Default=1.
    model_params={
        "n_estimators": 50,
        "random_state": 42,
    },  # Optional: concrete estimator settings using backend-native names (dict). Default=None.
    output_dir="feature_selection_runs",  # Optional: parent directory for saved run artifacts (str). Default='feature_selection_runs'.
    df_scoring=None,  # Optional: rows with all predictors, label optional (DataFrame). Default=None.
    mlflow_logging=False,  # Optional: legacy MLflow logging switch (bool). Default=False.
    signature=False,  # Optional: infer an MLflow model signature (bool). Default=False.
)
print(result.history)
print(result.training_result.metrics)
```

Existing parameters include `run_name`, `target_col`, `df_train`, `df_oot`,
`feature_cols`, `model`, `model_params`, `step`, `n_feat_final`, `output_dir`,
`df_scoring`, `mlflow_logging`, and `signature`; Spark also has `n_tiles`.
Omitting features selects `feat_` columns. `step` and final count are positive
integers. The final count cannot exceed the initial count; equal counts fit once.
The existing supported model names remain unchanged; decision trees can be passed
as compatible estimator instances. Custom models need one finite importance per
input feature. RFE ranks absolute coefficients or native tree importance, removes
earlier input columns first on equal importance, and preserves retained order.

`RFEResult` still exposes `selected_features`, `training_result`, `history`, and
`output_dir`. History retains feature subsets, removed features, OOT KS/AUC/Gini,
report paths, and run IDs. Every iteration writes a training run under the unique
RFE directory; `history.json` and `selected_features.json` remain available.
Only the final model is retained and only the final fit scores `df_scoring`.
MLflow logging remains opt-in through the existing flag. Spark keeps frames
distributed; callers manage their own caches and Spark metrics use `n_tiles`.

RFE does not use OOT metrics to choose a subset or stop early. Users may
intentionally inspect a path such as `100 features → OOT KS`,
`90 → OOT KS`, `80 → OOT KS`, `70 → OOT KS`, and choose a stable region based on
external temporal behavior. That is a distinct selection procedure from RFECV;
repeated OOT inspection also consumes validation information. Reserve a final
untouched test period. RFE is useful when refitting reveals conditional importance,
but can be costly and inherits the model's importance biases and scaling issues.

## Computational cost and practical limits

Typical relative cost: **high**, with overlapping tiers across methods.
This is an implementation-based estimate, not a benchmark or a universal ranking.
Spark: distributed fits per step; reports. Pandas: fits per elimination step; reports.
Rows, feature count, cardinality, iterations, folds, and the chosen estimator can
change which method dominates. Use this method for conditional importance when justified;
do not run every selector as a fixed pipeline.

See the [backend comparison](../selection-costs.md) for an ordered shortlist
and [input contracts](../feature_selection.md) before comparing scores.
