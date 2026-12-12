# Mutual Information: mutual_information

[Method index](../feature_selection.md#api-quick-reference) · [README quickstart](https://github.com/Celso-RQ-Valle/BrainModelKit#feature-selection)

Examples use preprocessed training data unless explicitly labeled held-out.
See the [complete runnable workflows](../../examples/feature_selection/README.md).

**Spark implementation:** read the [Spark algorithm and execution contract](spark.md#mutual_information).
The explanations below describe shared concepts and the Pandas behavior. Consult
the signatures for backend-specific arguments; they are not interchangeable.

## Signatures

### PySpark

```python
def mutual_information(
    df,
    target_col=None,
    feature_cols=None,
    *,
    threshold=None,
    top_k=None,
    discrete_features=False,
    n_bins=10,
    relative_error=0.001,
    max_categories=1000,
): ...
```

### Pandas

```python
def mutual_information(
    df,
    target_col=None,
    feature_cols=None,
    *,
    threshold=None,
    top_k=None,
    random_state=42,
    discrete_features=False,
    n_neighbors=3,
): ...
```

The listings show accepted arguments and defaults. Pass optional controls by
keyword; permutation requires a fitted model first and RFE requires run_name first.

## Parameters

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df` | backend DataFrame | Yes | No default | Training DataFrame for the selected backend. Fit selection on development/training rows only. | `df_train` |
| `target_col` | str or None | Yes for this selector | `None` | Target column name; exclude it from feature_cols. Required for supervised methods. Spark requires both 0 and 1; Pandas class support is described below. | `'target'` |
| `feature_cols` | Sequence[str] or None | Yes for this selector | `None` | Explicit nonempty ordered list of unique existing feature names. RFE alone can infer names starting feat_. Selection outputs preserve this order. | `["income", "age"]` |
| `threshold` | float or None | No | `None` | Inclusive score cutoff; None disables it. For correlation, reject at absolute correlation >= threshold in [0,1]. | `None` |
| `top_k` | int or None | No | `None` | Optional positive integer rank limit no larger than candidate count. Intersects other gates; ties favor input order. | `None` |
| `random_state` (pandas only) | int | No | `42` | Seed for supported random estimators/resampling. Spark partition/order changes may still change results. | `42` |
| `discrete_features` | bool or Sequence[bool] | No | `False` | Boolean or per-feature Boolean mask. Marks numeric encoded levels as discrete; continuous estimation differs across backends. | `False` |
| `n_neighbors` (pandas only) | int | No | `3` | Pandas continuous MI estimator neighborhood size, integer >=1; affects bias/variance. | `3` |
| `n_bins` (Spark only) | int | No | `10` | Number of requested numeric bins, integer >=2. Duplicate boundaries can reduce effective bins. | `10` |
| `relative_error` (Spark only) | float | No | `0.001` | Spark approximate quantile rank error in [0,1]; 0 requests exact quantiles at higher cost. | `0.001` |
| `max_categories` (Spark only) | int | No | `1000` | Spark discrete cardinality guard, integer >=2. Encode/bin high-cardinality data explicitly. | `1000` |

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

Use the [Spark setup](spark.md#example-data) or the [pandas setup](setup.md). From the repository root, run `python examples/feature_selection/method_example.py --backend spark --method mutual_information`. Use `--backend pandas` for the pandas example.

## How it works

### Spark usage

See [the complete Spark setup and mutual_information example](spark.md#mutual_information) for the
distributed algorithm, parameters, result fields, limits, and interpretation.

[Example data](spark.md#example-data)

```python
from brainmodelkit.feature_selection.pyspark import mutual_information

result = mutual_information(
    df=df_train,  # Required: input rows for this operation (DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for selection: ordered candidate names (sequence[str]). Signature default=None.
    threshold=None,  # Optional: selection cutoff for the method-specific statistic (float or None). Default=None.
    top_k=1,  # Optional: maximum number of highest-ranked predictors (int). Default=None.
    discrete_features=False,  # Optional: discrete status for all predictors or one flag per predictor (bool). Default=False.
    n_bins=10,  # Optional: n bins (int). Default=10.
    relative_error=0.001,  # Optional: allowed rank error for Spark approximate quantiles (float). Default=0.001.
    max_categories=1000,  # Optional: upper bound on levels per categorical predictor (int). Default=1000.
)
print(result.selected_features)
```

### pandas usage

[Example data](setup.md)

**Supervised classification; Pandas behavior.** MI measures departure from independence:
`I(X; Y) = sum p(x,y) log(p(x,y)/(p(x)p(y)))`, with the analogous integral for
continuous variables. Scores are in nats. Zero estimated MI means no detected
univariate dependence, not proof of independence.

```python
from brainmodelkit.feature_selection.pandas import mutual_information

result = mutual_information(
    df=df,  # Required: input rows for this operation (pd.DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    threshold=None,  # Optional: selection cutoff for the method-specific statistic (float | None). Default=None.
    top_k=5,  # Optional: maximum number of highest-ranked predictors (int | None). Default=None.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
    discrete_features=False,  # Optional: discrete status for all predictors or one flag per predictor (bool | Sequence[bool]). Default=False.
    n_neighbors=3,  # Optional: neighbors used for continuous MI estimation (int). Default=3.
)
```

The implementation uses sklearn's estimator. `discrete_features=False` assumes
continuous features; pass `True` or a per-feature Boolean mask for encoded
discrete values. `n_neighbors=3` controls continuous estimation. A fixed seed
controls the noise used to break repeated-value ties. Outputs are `feature`,
`mutual_information`, `ranking`, and `selected`; `threshold=None` and `top_k=None`
mean report/select all defined estimates.

Useful for nonlinear univariate screening. It needs adequate sample sizes and
can be noisy for sparse categories; arbitrary ordinal encoding of nominal
categories as continuous values is inappropriate. It does not account for
redundancy or interactions. Spark implements binned MI; read the [Spark estimator contract](spark.md#mutual_information). See [sklearn MI](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_classif.html).

## Computational cost and practical limits

Typical relative cost: **moderate**, with overlapping tiers across methods.
This is an implementation-based estimate, not a benchmark or a universal ranking.
Spark: quantile binning and joint-count shuffles. Pandas: nearest-neighbor estimation for continuous data.
Rows, feature count, cardinality, iterations, folds, and the chosen estimator can
change which method dominates. Use this method for nonlinear screening when justified;
do not run every selector as a fixed pipeline.

Spark collects bin edges and bounded feature/category summaries, not source rows.
Its binned empirical estimate is not pandas nearest-neighbor MI.

See the [backend comparison](../selection-costs.md) for an ordered shortlist
and [input contracts](../feature_selection.md) before comparing scores.
