# L1 Selection: l1_selection

[Method index](../feature_selection.md#api-quick-reference) · [README quickstart](https://github.com/Celso-RQ-Valle/BrainModelKit#feature-selection)

Examples use preprocessed training data unless explicitly labeled held-out.
See the [complete runnable workflows](../../examples/feature_selection/README.md).

## Signatures

### PySpark

```python
def l1_selection(
    df_train,
    target_col=None,
    feature_cols=None,
    *,
    df_oot=None,
    df_scoring=None,
    run_name="feature_selection",
    n_tiles=10,
    reg_param=0.1,
    coefficient_tolerance=1e-08,
    max_iter=100,
): ...
```

### Pandas

```python
def l1_selection(
    df_train,
    target_col=None,
    feature_cols=None,
    *,
    df_oot=None,
    df_scoring=None,
    run_name="feature_selection",
    C=1.0,
    coefficient_tolerance=1e-08,
    random_state=42,
    max_iter=1000,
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
| `C` (pandas only) | float | No | `1.0` | Pandas positive inverse L1 regularization strength. Smaller C means stronger regularization. | `1.0` |
| `coefficient_tolerance` | float | No | `1e-08` | Nonnegative strict absolute coefficient cutoff; coefficients at or below it are rejected. | `1e-08` |
| `random_state` (pandas only) | int | No | `42` | Seed for supported random estimators/resampling. Spark partition/order changes may still change results. | `42` |
| `max_iter` | int | No | `1000` (pandas), `100` (Spark) | Positive optimization or Boruta fit budget, depending on method. Inspect convergence or tentative decisions before interpreting output. | `1000` |
| `n_tiles` (Spark only) | int | No | `10` | Spark training/RFE metric approximation resolution; integer >=2. | `10` |
| `reg_param` (Spark only) | float | No | `0.1` | Spark nonnegative L1 regularization strength. Larger values mean stronger regularization; not numerically equivalent to 1/C. | `0.1` |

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

Use the [Spark setup](spark.md#example-data) or the [pandas setup](setup.md). From the repository root, run `python examples/feature_selection/method_example.py --backend spark --method l1_selection`. Use `--backend pandas` for the pandas example.

## How it works

**Supervised binary classification; native Spark and pandas.** L1 logistic
regression penalizes `sum(abs(coefficient))`, encouraging exact zeros. Selection
requires `abs(coefficient) > coefficient_tolerance` (default `1e-8`).

**Spark** | [Example data](spark.md#example-data)

```python
from brainmodelkit.feature_selection.pyspark import l1_selection

result = l1_selection(
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    df_oot=None,  # Optional: held-out labeled evaluation rows (DataFrame | None). Default=None.
    df_scoring=None,  # Optional: rows with all predictors, label optional (DataFrame | None). Default=None.
    run_name="feature_selection",  # Optional: name for this training or selection run (str). Default='feature_selection'.
    n_tiles=10,  # Optional: number of ordered score groups (int). Default=10.
    reg_param=0.1,  # Optional: l1 regularization strength (float). Default=0.1.
    coefficient_tolerance=1e-08,  # Optional: strict cutoff on absolute fitted coefficient (float). Default=1e-08.
    max_iter=100,  # Optional: optimizer iteration limit (int). Default=100.
)
print(result.selected_features)
```

**pandas** | [Example data](setup.md)

```python
from brainmodelkit.feature_selection.pandas import l1_selection

result = l1_selection(
    df_train=df,  # Required: labeled rows used for fitting (pd.DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    df_oot=None,  # Optional: held-out labeled evaluation rows (pd.DataFrame | None). Default=None.
    df_scoring=None,  # Optional: rows with all predictors, label optional (pd.DataFrame | None). Default=None.
    run_name="feature_selection",  # Optional: name for this training or selection run (str). Default='feature_selection'.
    C=1.0,  # Optional: positive inverse regularization strength (float). Default=1.0.
    coefficient_tolerance=1e-08,  # Optional: strict cutoff on absolute fitted coefficient (float). Default=1e-08.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
    max_iter=1000,  # Optional: optimizer iteration limit (int). Default=1000.
)
```

Spark uses native logistic regression with `elasticNetParam=1`, `reg_param=0.1`,
and `max_iter=100`. Pandas uses L1/liblinear with `C > 0`, an inverse regularization strength, and `max_iter=1000`. Spark's regularization parameter is **not**
an alias for sklearn C. Diagnostics are the same as feature importance.

Scale predictors and inspect convergence before interpreting coefficients. Spark
ML standardizes internally by default, while liblinear does not; reported
coefficients still depend on input units. L1 is useful for compact linear models,
but it may arbitrarily retain one of several correlated predictors and can miss
nonlinear interactions. Strong regularization can validly select no features.

## Computational cost and practical limits

Typical relative cost: **moderate to high**, with overlapping tiers across methods.
This is an implementation-based estimate, not a benchmark or a universal ranking.
Spark: distributed logistic iterations. Pandas: iterative penalized logistic fit.
Rows, feature count, cardinality, iterations, folds, and the chosen estimator can
change which method dominates. Use this method for compact linear models when justified;
do not run every selector as a fixed pipeline.

See the [backend comparison](../selection-costs.md) for an ordered shortlist
and [input contracts](../feature_selection.md) before comparing scores.
