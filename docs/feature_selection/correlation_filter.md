# Correlation: correlation_filter

[Method index](../feature_selection.md#api-quick-reference) · [README quickstart](https://github.com/Celso-RQ-Valle/BrainModelKit#feature-selection)

Examples use preprocessed training data unless explicitly labeled held-out.
See the [complete runnable workflows](../../examples/feature_selection/README.md).

## Signatures

### PySpark

```python
def correlation_filter(
    df,
    feature_cols=None,
    *,
    threshold=0.9,
    method="pearson",
    max_features=256,
): ...
```

### Pandas

```python
def correlation_filter(df, feature_cols=None, *, threshold=0.9, method="pearson"): ...
```

The listings show accepted arguments and defaults. Pass optional controls by
keyword; permutation requires a fitted model first and RFE requires run_name first.

## Parameters

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df` | backend DataFrame | Yes | No default | Training DataFrame for the selected backend. Fit selection on development/training rows only. | `df_train` |
| `feature_cols` | Sequence[str] or None | Yes for this selector | `None` | Explicit nonempty ordered list of unique existing feature names. RFE alone can infer names starting feat_. Selection outputs preserve this order. | `["income", "age"]` |
| `threshold` | float | No | `0.9` | Inclusive score cutoff; None disables it. For correlation, reject at absolute correlation >= threshold in [0,1]. | `0.9` |
| `method` | str | No | `'pearson'` | Algorithm variant: correlation accepts pearson/spearman; stability accepts feature_importance/l1. | `'pearson'` |
| `max_features` (Spark only) | int | No | `256` | Spark correlation's positive feature-count budget for the dense driver-side correlation matrix. | `256` |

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

Use the [Spark setup](spark.md#example-data) or the [pandas setup](setup.md). From the repository root, run `python examples/feature_selection/method_example.py --backend spark --method correlation_filter`. Use `--backend pandas` for the pandas example.

## How it works

**Unsupervised; native Spark and pandas.** Pearson correlation is normalized
covariance; Spearman correlation is Pearson correlation of ranks and captures
monotonic rather than only linear relationships. `method` accepts `"pearson"`
or `"spearman"`; both use absolute correlation for filtering.

**Spark** | [Example data](spark.md#example-data)

```python
from brainmodelkit.feature_selection.pyspark import correlation_filter

result = correlation_filter(
    df=df_train,  # Required: input rows for this operation (DataFrame). No default.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    threshold=0.9,  # Optional: selection cutoff for the method-specific statistic (float). Default=0.9.
    method="pearson",  # Optional: method (str). Default='pearson'.
    max_features=256,  # Optional: maximum candidate count allowed for the correlation matrix (int). Default=256.
)
print(result.selected_features)
```

**pandas** | [Example data](setup.md)

```python
from brainmodelkit.feature_selection.pandas import correlation_filter

result = correlation_filter(
    df=df,  # Required: input rows for this operation (pd.DataFrame). No default.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    threshold=0.9,  # Optional: selection cutoff for the method-specific statistic (float). Default=0.9.
    method="spearman",  # Optional: method (str). Default='pearson'.
)
print(result.correlation_pairs)
```

The rule is deterministic: traverse features in input order and reject a feature
if its absolute correlation is at least the threshold with any **previously
retained** feature. Earlier retained features win. A rejected feature cannot
subsequently reject another feature. All high-correlation pairs are reported,
including pairs involving rejected features. Diagnostics include `rejected_by`.
Constant-feature correlations are undefined and do not trigger rejection; apply
variance filtering first. No target is used in deciding which representative wins.

Use this to reduce redundancy and coefficient instability, not to measure target
association. It misses non-monotonic dependencies and can discard variables that
are useful jointly. At least two complete finite numeric rows are required.
Spark uses native `Correlation.corr`; its matrix needs O(p²) driver memory.
`max_features=256` prevents an unexpectedly large matrix; prefilter or explicitly
raise that budget. Spearman requires distributed ranking and is more expensive.
See the [Spark correlation API](https://spark.apache.org/docs/3.5.7/api/python/reference/api/pyspark.ml.stat.Correlation.html).

## Computational cost and practical limits

Typical relative cost: **moderate to high**, with overlapping tiers across methods.
This is an implementation-based estimate, not a benchmark or a universal ranking.
Spark: distributed correlation (ranking for Spearman); O(p^2) driver memory. Pandas: feature-pair matrix; Spearman ranks.
Rows, feature count, cardinality, iterations, folds, and the chosen estimator can
change which method dominates. Use this method for after quality checks when justified;
do not run every selector as a fixed pipeline.

Spark collects a feature-sized correlation matrix; `max_features=256` is a
guard, not a promise that a larger matrix fits driver memory.

See the [backend comparison](../selection-costs.md) for an ordered shortlist
and [input contracts](../feature_selection.md) before comparing scores.
