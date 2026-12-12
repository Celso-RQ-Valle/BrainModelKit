# ANOVA / F-test: anova

[Method index](../feature_selection.md#api-quick-reference) · [README quickstart](https://github.com/Celso-RQ-Valle/BrainModelKit#feature-selection)

Examples use preprocessed training data unless explicitly labeled held-out.
See the [complete runnable workflows](../../examples/feature_selection/README.md).

**Spark implementation:** read the [Spark algorithm and execution contract](spark.md#anova).
The explanations below describe shared concepts and the Pandas behavior. Consult
the signatures for backend-specific arguments; they are not interchangeable.

## Signatures

### PySpark

```python
def anova(
    df,
    target_col=None,
    feature_cols=None,
    *,
    max_p_value=0.05,
    top_k=None,
): ...
```

### Pandas

```python
def anova(
    df,
    target_col=None,
    feature_cols=None,
    *,
    max_p_value=0.05,
    top_k=None,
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
| `max_p_value` | float or None | No | `0.05` | Inclusive unadjusted p-value cutoff in [0,1], or None to disable. Undefined tests are rejected. | `0.05` |
| `top_k` | int or None | No | `None` | Optional positive integer rank limit no larger than candidate count. Intersects other gates; ties favor input order. | `None` |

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

Use the [Spark setup](spark.md#example-data) or the [pandas setup](setup.md). From the repository root, run `python examples/feature_selection/method_example.py --backend spark --method anova`. Use `--backend pandas` for the pandas example.

## How it works

### Spark usage

See [the complete Spark setup and anova example](spark.md#anova) for the
distributed algorithm, parameters, result fields, limits, and interpretation.

[Example data](spark.md#example-data)

```python
from brainmodelkit.feature_selection.pyspark import anova

result = anova(
    df=df_train,  # Required: input rows for this operation (DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for selection: ordered candidate names (sequence[str]). Signature default=None.
    max_p_value=0.05,  # Optional: inclusive p-value cutoff (float). Default=0.05.
    top_k=None,  # Optional: maximum number of highest-ranked predictors (int or None). Default=None.
)
print(result.selected_features)
```

### pandas usage

[Example data](setup.md)

**Supervised classification; Pandas behavior (`anova`).** One-way ANOVA compares
between-class and within-class variation: `F = MS_between / MS_within`. It tests
whether class means differ, not arbitrary dependence. The classical p-value
assumes independent observations, approximately normal within-class errors, and
comparable class variances.

```python
from brainmodelkit.feature_selection.pandas import anova

result = anova(
    df=df,  # Required: input rows for this operation (pd.DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    max_p_value=0.05,  # Optional: inclusive p-value cutoff (float | None). Default=0.05.
    top_k=None,  # Optional: maximum number of highest-ranked predictors (int | None). Default=None.
)
```

This wraps sklearn `f_classif`. Outputs are `feature`, `f_statistic`, `p_value`,
`ranking`, and `selected`; `top_k` and `max_p_value` work as for Chi-Square.
There must be more observations than classes. Undefined scores are rejected;
a perfect class separation can legitimately produce an infinite F-statistic
with a zero p-value. Useful for inexpensive numerical screening. Avoid relying
on its p-values under severe heteroskedasticity or dependent observations, and
do not expect it to find symmetric/nonlinear relationships with equal means.
Spark computes distributed class statistics; read the [Spark ANOVA contract](spark.md#anova).

## Computational cost and practical limits

Typical relative cost: **low to moderate**, with overlapping tiers across methods.
This is an implementation-based estimate, not a benchmark or a universal ranking.
Spark: two class summaries per feature. Pandas: class-wise sums and variances.
Rows, feature count, cardinality, iterations, folds, and the chosen estimator can
change which method dominates. Use this method for numeric screening when justified;
do not run every selector as a fixed pipeline.

See the [backend comparison](../selection-costs.md) for an ordered shortlist
and [input contracts](../feature_selection.md) before comparing scores.
