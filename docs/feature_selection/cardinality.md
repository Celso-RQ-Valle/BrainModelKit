# Cardinality: cardinality

[Method index](../feature_selection.md#api-quick-reference) · [README quickstart](https://github.com/Celso-RQ-Valle/BrainModelKit#feature-selection)

Examples use preprocessed training data unless explicitly labeled held-out.
See the [complete runnable workflows](../../examples/feature_selection/README.md).

## Signatures

### PySpark

```python
def cardinality(
    df,
    feature_cols=None,
    *,
    min_unique=2,
    max_unique=None,
    max_unique_ratio=None,
): ...
```

### Pandas

```python
def cardinality(
    df,
    feature_cols=None,
    *,
    min_unique=2,
    max_unique=None,
    max_unique_ratio=None,
): ...
```

The listings show accepted arguments and defaults. Pass optional controls by
keyword; permutation requires a fitted model first and RFE requires run_name first.

## Parameters

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df` | backend DataFrame | Yes | No default | Training DataFrame for the selected backend. Fit selection on development/training rows only. | `df_train` |
| `feature_cols` | Sequence[str] or None | Yes for this selector | `None` | Explicit nonempty ordered list of unique existing feature names. RFE alone can infer names starting feat_. Selection outputs preserve this order. | `["income", "age"]` |
| `min_unique` | int | No | `2` | Inclusive minimum exact non-missing distinct count (integer >=0). | `2` |
| `max_unique` | int or None | No | `None` | Optional inclusive maximum distinct count; must be at least min_unique. | `None` |
| `max_unique_ratio` | float or None | No | `None` | Optional inclusive unique_count/total_rows bound in [0,1]. Missing rows remain in the denominator. | `None` |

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

Use the [Spark setup](spark.md#example-data) or the [pandas setup](setup.md). From the repository root, run `python examples/feature_selection/method_example.py --backend spark --method cardinality`. Use `--backend pandas` for the pandas example.

## How it works

**Unsupervised; native Spark and pandas.** Cardinality counts distinct non-missing
values. `unique_ratio = unique_count / total_rows`, including missing rows in the
denominator. Defaults are `min_unique=2`, `max_unique=None`, and
`max_unique_ratio=None`; specified bounds are inclusive.

**Spark** | [Example data](spark.md#example-data)

```python
from brainmodelkit.feature_selection.pyspark import cardinality

result = cardinality(
    df=df_train,  # Required: input rows for this operation (DataFrame). No default.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    min_unique=2,  # Optional: inclusive lower bound on distinct nonmissing values (int). Default=2.
    max_unique=None,  # Optional: inclusive upper bound on distinct nonmissing values (int | None). Default=None.
    max_unique_ratio=None,  # Optional: maximum distinct count divided by total rows (float | None). Default=None.
)
print(result.selected_features)
```

**pandas** | [Example data](setup.md)

```python
from brainmodelkit.feature_selection.pandas import cardinality

result = cardinality(
    df=df,  # Required: input rows for this operation (pd.DataFrame). No default.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    min_unique=2,  # Optional: inclusive lower bound on distinct nonmissing values (int). Default=2.
    max_unique=100,  # Optional: inclusive upper bound on distinct nonmissing values (int | None). Default=None.
    max_unique_ratio=0.5,  # Optional: maximum distinct count divided by total rows (float | None). Default=None.
)
```

Outputs are `feature`, `unique_count`, `unique_ratio`, and `selected`. Use it to
identify constants, identifier-like fields, or costly categorical encodings.
Do not automatically discard continuous numeric features because their unique
ratio is high. Counts are exact, not approximate; Spark distinct aggregation can
require substantial shuffle work. Consider the dataset's sample size and use
completeness separately rather than treating the ratio as coverage.

## Computational cost and practical limits

Typical relative cost: **low to moderate**, with overlapping tiers across methods.
This is an implementation-based estimate, not a benchmark or a universal ranking.
Spark: exact distinct counts and shuffles. Pandas: exact per-column distinct sets.
Rows, feature count, cardinality, iterations, folds, and the chosen estimator can
change which method dominates. Use this method for before encoding when justified;
do not run every selector as a fixed pipeline.

See the [backend comparison](../selection-costs.md) for an ordered shortlist
and [input contracts](../feature_selection.md) before comparing scores.
