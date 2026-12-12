# Stability Selection (Bootstrap)

This method measures selection frequency across resamples. For distribution shift between two populations, see [Stability Selection (VDI / Feature PSI)](distribution_stability.md).

[Method index](../feature_selection.md#api-quick-reference) · [README quickstart](https://github.com/Celso-RQ-Valle/BrainModelKit#feature-selection)

Examples use preprocessed training data unless explicitly labeled held-out.
See the [complete runnable workflows](../../examples/feature_selection/README.md).

**Spark implementation:** read the [Spark algorithm and execution contract](spark.md#stability_selection).
The explanations below describe shared concepts and the Pandas behavior. Consult
the signatures for backend-specific arguments; they are not interchangeable.

## Signatures

### PySpark

```python
def stability_selection(
    df,
    target_col=None,
    feature_cols=None,
    *,
    method="feature_importance",
    n_iterations=20,
    sample_fraction=0.8,
    min_frequency=0.8,
    random_state=42,
    group_by=None,
    selector_kwargs=None,
    max_groups=100,
): ...
```

### Pandas

```python
def stability_selection(
    df_train,
    target_col=None,
    feature_cols=None,
    *,
    df_oot=None,
    df_scoring=None,
    run_name="feature_selection",
    method="feature_importance",
    n_iterations=20,
    sample_fraction=0.8,
    min_frequency=0.8,
    random_state=42,
    group_by=None,
    selector_kwargs=None,
): ...
```

The listings show accepted arguments and defaults. Pass optional controls by
keyword; permutation requires a fitted model first and RFE requires run_name first.

## Parameters

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df` (Spark only) | DataFrame | Yes | No default | Training DataFrame for the selected backend. Fit selection on development/training rows only. | `df_train` |
| `df_train` (pandas only) | pd.DataFrame | Yes | No default | Training DataFrame for the selected backend. Fit selection on development/training rows only. | `df_train` |
| `target_col` | str or None | Yes for this selector | `None` | Target column name; exclude it from feature_cols. Required for supervised methods. Spark requires both 0 and 1; Pandas class support is described below. | `'target'` |
| `feature_cols` | Sequence[str] or None | Yes for this selector | `None` | Explicit nonempty ordered list of unique existing feature names. RFE alone can infer names starting feat_. Selection outputs preserve this order. | `["income", "age"]` |
| `df_oot` (pandas only) | pd.DataFrame or None | No | `None` | Optional labeled validation frame for final evaluation in pandas. | `df_validation` |
| `df_scoring` (pandas only) | pd.DataFrame or None | No | `None` | Optional unlabeled frame to score with the final selected-feature classifier; requires OOT evaluation. RFE scores it only at the final fit. | `df_scoring` |
| `run_name` (pandas only) | str | No | `'feature_selection'` | Label used for final training outputs or RFE iteration reports. | `'final'` |
| `method` | str | No | `'feature_importance'` | Algorithm variant: correlation accepts pearson/spearman; stability accepts feature_importance/l1. | `'feature_importance'` |
| `n_iterations` | int | No | `20` | Positive number of stability resamples/fits per observed group. | `20` |
| `sample_fraction` | float | No | `0.8` | Sampling fraction in (0,1]. Spark uses Poisson multiplicities with this mean. Pandas uses a class-stratified fixed-size bootstrap. | `0.8` |
| `min_frequency` | float | No | `0.8` | Inclusive stability selection frequency threshold in [0,1]. | `0.8` |
| `random_state` | int | No | `42` | Seed for supported random estimators/resampling. Spark partition/order changes may still change results. | `42` |
| `group_by` | str or Sequence[str] or None | No | `None` | List of grouping columns, including for one column. Use None for the whole frame. Observed null groups are retained. | `['segment']` |
| `selector_kwargs` | dict or None | No | `None` | Base stability selector configuration; specify top_k or threshold for importance. Outer resampling controls must not be placed here. | `{'top_k': 1}` |
| `max_groups` (Spark only) | int | No | `100` | Positive Spark limit on collected distinct group keys before stability fitting. | `100` |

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

Use the [Spark setup](spark.md#example-data) or the [pandas setup](setup.md). From the repository root, run `python examples/feature_selection/method_example.py --backend spark --method stability_selection`. Use `--backend pandas` for the pandas example.

## How it works

### Spark usage

See [the complete Spark setup and stability_selection example](spark.md#stability_selection) for the
distributed algorithm, parameters, result fields, limits, and interpretation.

[Example data](spark.md#example-data)

```python
from brainmodelkit.feature_selection.pyspark import stability_selection

result = stability_selection(
    df=df_train,  # Required: input rows for this operation (DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for selection: ordered candidate names (sequence[str]). Signature default=None.
    method="feature_importance",  # Optional: method (str). Default='feature_importance'.
    n_iterations=20,  # Optional: bootstrap iterations per group (int). Default=20.
    sample_fraction=0.8,  # Optional: fraction of rows sampled per fit (float). Default=0.8.
    min_frequency=0.8,  # Optional: minimum fraction of fits selecting the predictor (float). Default=0.8.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
    group_by=[
        "fold"
    ],  # Optional: grouping column name or ordered list of keys (list). Default=None.
    selector_kwargs={
        "top_k": 1
    },  # Optional: parameter dictionary passed to the base selector (dict). Default=None.
    max_groups=100,  # Optional: cap on distinct groups considered (int). Default=100.
)
print(result.selected_features)
```

### pandas usage

[Example data](setup.md)

**Supervised robustness diagnostic; Pandas behavior.** Repeated stratified bootstrap
samples run a base selector. `selection_frequency = selection_count / n_fits`;
selection requires frequency at least `min_frequency` (default 0.80). This utility
does not claim the formal error bounds of specialized stability-selection methods.

```python
from brainmodelkit.feature_selection.pandas import stability_selection

result = stability_selection(
    df_train=df,  # Required: labeled rows used for fitting (pd.DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    df_oot=None,  # Optional: held-out labeled evaluation rows (pd.DataFrame | None). Default=None.
    df_scoring=None,  # Optional: rows with all predictors, label optional (pd.DataFrame | None). Default=None.
    run_name="feature_selection",  # Optional: name for this training or selection run (str). Default='feature_selection'.
    method="feature_importance",  # Optional: method (str). Default='feature_importance'.
    n_iterations=20,  # Optional: bootstrap iterations per group (int). Default=20.
    sample_fraction=0.8,  # Optional: fraction of rows sampled per fit (float). Default=0.8.
    min_frequency=0.8,  # Optional: minimum fraction of fits selecting the predictor (float). Default=0.8.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
    group_by=[
        "reference_date"
    ],  # Optional: grouping column name or ordered list of keys (str | Sequence[str] | None). Default=None.
    selector_kwargs={
        "model": "random_forest",
        "top_k": 3,
    },  # Optional: parameter dictionary passed to the base selector (dict | None). Default=None.
)
```

`method` is `"feature_importance"` or `"l1"`. Each class is sampled with
replacement using `ceil(class_size * sample_fraction)` rows (at least one).
`sample_fraction` is in (0, 1]. With no `selector_kwargs`, importance selects
the top half (at least one) of features. Otherwise give an explicit `top_k` or
`threshold`; selecting all scores in every fit would produce meaningless frequencies.
For L1, pass `C` and tolerance through `selector_kwargs`. Pass the resampling seed
to this function; configure custom estimator seeds explicitly if needed.

Use `group_by=["reference_date"]` or a list of several group names to run `n_iterations`
within each observed group. Every group must contain the required classes. Groups
have equal weight in overall frequencies regardless of row count; inspect `history`
for group-specific selections. This is within-group resampling, not chronological
train/test validation or cross-group holdout. Missing group keys are retained.

Outputs include `selection_count`, `selection_frequency`, `mean_importance`,
`std_importance`, and `selected` per feature. Means/stds use absolute importance
across all fits, including fits that did not select the feature. History records
the group, iteration, and selected features. Use this to diagnose unstable choices;
correlated interchangeable features may each have low frequency despite strong
joint signal. Runtime scales with iteration and group count, and comparing
coefficients across periods requires consistent scaling.

## Computational cost and practical limits

Typical relative cost: **high to very high**, with overlapping tiers across methods.
This is an implementation-based estimate, not a benchmark or a universal ranking.
Spark: model fits on Poisson resamples, per group when grouped. Pandas: model fits on class-stratified bootstrap samples, per group when grouped.
Rows, feature count, cardinality, iterations, folds, and the chosen estimator can
change which method dominates. Use this method for check robustness when justified;
do not run every selector as a fixed pipeline.

Spark collects at most the configured group-key budget (`max_groups=100` by
default). Poisson sampling differs from pandas stratified fixed-size bootstraps.

See the [backend comparison](../selection-costs.md) for an ordered shortlist
and [input contracts](../feature_selection.md) before comparing scores.
