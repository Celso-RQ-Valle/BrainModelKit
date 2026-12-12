# Information Value: information_value

[Method index](../feature_selection.md#api-quick-reference) · [README quickstart](https://github.com/Celso-RQ-Valle/BrainModelKit#feature-selection)

Examples use preprocessed training data unless explicitly labeled held-out.
See the [complete runnable workflows](../../examples/feature_selection/README.md).

## Signatures

### PySpark

```python
def information_value(
    df,
    target_col=None,
    feature_cols=None,
    *,
    n_bins=10,
    min_iv=None,
    smoothing=0.5,
    binning="quantile",
    relative_error=0.001,
): ...
```

### Pandas

```python
def information_value(
    df,
    target_col=None,
    feature_cols=None,
    *,
    n_bins=10,
    min_iv=None,
    smoothing=0.5,
    binning="quantile",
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
| `n_bins` | int | No | `10` | Number of requested numeric bins, integer >=2. Duplicate boundaries can reduce effective bins. | `10` |
| `min_iv` | float or None | No | `None` | Optional inclusive IV cutoff; None reports/selects all defined IV values. | `None` |
| `smoothing` | float | No | `0.5` | Strictly positive additive per-observed-bin count smoothing for both classes. | `0.5` |
| `binning` | str | No | `'quantile'` | Numeric IV binning: quantile or uniform. Categorical values use their observed levels. | `'quantile'` |
| `relative_error` (Spark only) | float | No | `0.001` | Spark approximate quantile rank error in [0,1]; 0 requests exact quantiles at higher cost. | `0.001` |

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

Use the [Spark setup](spark.md#example-data) or the [pandas setup](setup.md). From the repository root, run `python examples/feature_selection/method_example.py --backend spark --method information_value`. Use `--backend pandas` for the pandas example.

## How it works

**Supervised binary classification; native Spark and pandas.** IV compares the
event and non-event distributions across a feature's bins. Event means target 1.
For observed bin b, additive smoothing alpha gives:

```text
de[b] = (events[b] + alpha) / (total_events + alpha * observed_bin_count)
dn[b] = (non_events[b] + alpha) / (total_non_events + alpha * observed_bin_count)
WoE[b] = log(de[b] / dn[b])
IV = sum((de[b] - dn[b]) * WoE[b])
```

**Spark** | [Example data](spark.md#example-data)

```python
from brainmodelkit.feature_selection.pyspark import information_value

result = information_value(
    df=df_train,  # Required: input rows for this operation (DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    n_bins=10,  # Optional: n bins (int). Default=10.
    min_iv=0.02,  # Optional: minimum information value for retention (float | None). Default=None.
    smoothing=0.5,  # Optional: positive pseudocount per bin (float). Default=0.5.
    binning="quantile",  # Optional: binning (str). Default='quantile'.
    relative_error=0.001,  # Optional: allowed rank error for Spark approximate quantiles (float). Default=0.001.
)
print(result.selected_features)
```

**pandas** | [Example data](setup.md)

```python
from brainmodelkit.feature_selection.pandas import information_value

result = information_value(
    df=df,  # Required: input rows for this operation (pd.DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    n_bins=10,  # Optional: n bins (int). Default=10.
    min_iv=0.02,  # Optional: minimum information value for retention (float | None). Default=None.
    smoothing=0.5,  # Optional: positive pseudocount per bin (float). Default=0.5.
    binning="quantile",  # Optional: binning (str). Default='quantile'.
)
print(result.bin_details)
```

Numeric variables use `binning="quantile"` (default) or `"uniform"` equal-width
bins. `n_bins >= 2`; duplicate boundaries can reduce effective bins. Categorical
variables use observed categories directly. Missing values have a separate bin,
not a reserved string that could collide with a real category. Both classes must
exist globally. `smoothing > 0` prevents infinite WoE for bins with only one class;
empty bins are excluded. An all-missing or constant feature has zero IV.

`feature_table` contains `feature`, `iv`, `ranking`, and `selected`. `min_iv=None`
reports/selects every defined IV; otherwise the cutoff is inclusive. `bin_details`
contains event/non-event counts, both smoothed distributions, `woe`,
`iv_component`, `bin`, and `is_missing`. Pandas also provides category labels.
Pandas assigns values equal to a cut point to the lower bin. A repeated minimum can separate the lowest observed value from the rest. If every interior quantile equals the maximum, the next lower observed value separates the top group. Constants and entirely missing columns have one observed bin.

Numeric cut points are in `metadata["bin_edges"]`.

Both backends put equality at a cut point in the lower bin.
Spark uses approximate quantiles (`relative_error=0.001`) and native SQL bin comparisons
with upper-inclusive intervals; Pandas uses exact sample quantiles. Their bins
and IV can differ at ties or approximate boundaries. Use the diagnostics rather
than assuming bitwise backend equality. Spark collects only bin edges and a few
scalar totals; all categorical counts and WoE rows stay distributed.

IV is useful for transparent binary univariate screening and bin-level risk
diagnostics. High IV can reveal leakage, rare-category overfit, or excessive
binning, not necessarily a good feature. Compare on development data and use
independent validation. This selector does not return a reusable WoE transformer;
do not independently re-bin OOT data and treat it as a fitted transformation.
It is unsuitable for multiclass targets without a separately designed extension.

## Computational cost and practical limits

Typical relative cost: **moderate**, with overlapping tiers across methods.
This is an implementation-based estimate, not a benchmark or a universal ranking.
Spark: quantiles and grouped bin counts. Pandas: binning and class counts.
Rows, feature count, cardinality, iterations, folds, and the chosen estimator can
change which method dominates. Use this method for inspect woe bins when justified;
do not run every selector as a fixed pipeline.

See the [backend comparison](../selection-costs.md) for an ordered shortlist
and [input contracts](../feature_selection.md) before comparing scores.
