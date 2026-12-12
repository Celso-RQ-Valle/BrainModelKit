# Sequential Feature Selection: sequential_selection

[Method index](../feature_selection.md#api-quick-reference) · [README quickstart](https://github.com/Celso-RQ-Valle/BrainModelKit#feature-selection)

Examples use preprocessed training data unless explicitly labeled held-out.
See the [complete runnable workflows](../../examples/feature_selection/README.md).

**Spark implementation:** read the [Spark algorithm and execution contract](spark.md#sequential_selection).
The explanations below describe shared concepts and the Pandas behavior. Consult
the signatures for backend-specific arguments; they are not interchangeable.

## Signatures

### PySpark

```python
def sequential_selection(
    df,
    target_col=None,
    feature_cols=None,
    *,
    model="logistic_regression",
    model_params=None,
    direction="forward",
    n_features_to_select=1,
    scoring="roc_auc",
    cv=5,
    fold_col=None,
    random_state=42,
): ...
```

### Pandas

```python
def sequential_selection(
    df_train,
    target_col=None,
    feature_cols=None,
    *,
    df_oot=None,
    df_scoring=None,
    run_name="feature_selection",
    model="logistic_regression",
    model_params=None,
    direction="forward",
    n_features_to_select=1,
    scoring="roc_auc",
    cv=5,
    n_jobs=None,
    random_state=42,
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
| `model` | str or estimator | No | `'logistic_regression'` | Named or compatible native estimator; permutation requires an already fitted model. Model restrictions and return schemas are explained below. | `'logistic_regression'` |
| `model_params` | dict or None | No | `None` | Optional dictionary of native estimator parameters: Spark camelCase, pandas snake_case. Custom estimators are copied/cloned. | `{"max_iter": 100} (pandas)` |
| `direction` | str | No | `'forward'` | Sequential direction: forward adds one feature each round; backward removes one. | `'maximize'` |
| `n_features_to_select` | int | No | `1` | Sequential selection's desired positive feature count, strictly smaller than initial count. | `1` |
| `scoring` | Any | No | `'roc_auc'` | Spark accepts `roc_auc` (the existing tiled ROC AUC) and `average_precision` (Spark `areaUnderPR`). Spark integrates the PR curve using trapezoids. Pandas uses sklearn scoring names, scorer objects, or callables with signature `(estimator, X, y)`. Its `average_precision` weights precision by recall increments. | `'roc_auc'` |
| `cv` | Any | No | `5` | Spark takes an integer >=2. Pandas accepts an integer for shuffled stratified CV, a splitter, or an iterable of positional (training, validation) indices. Explicit splits are materialized once and reused. Binary ranking metrics require both classes on each side of every fold. | `3` |
| `n_jobs` (pandas only) | int or None | No | `None` | Pandas parallelizes fold fits with joblib. `1` is serial, negative values use joblib CPU-count semantics, and `None` uses the joblib default. Zero is invalid. Parallel fold workers set estimator `n_jobs` parameters to one. | `None` |
| `random_state` | int | No | `42` | Seed for supported random estimators/resampling. Spark partition/order changes may still change results. | `42` |
| `fold_col` (Spark only) | str | No | `None` | Spark-only numeric column with every ID from 0 through cv-1 represented. Integral floats and decimals are accepted. Fractions, numeric strings, nulls and nonfinite values are rejected. Exclude it from features and target. Other folds train each model; not expanding-window CV. | `'fold'` |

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

Use the [Spark setup](spark.md#example-data) or the [pandas setup](setup.md). From the repository root, run `python examples/feature_selection/method_example.py --backend spark --method sequential_selection`. Use `--backend pandas` for the pandas example.

## How it works

### Spark usage

See [the complete Spark setup and sequential_selection example](spark.md#sequential_selection) for the
distributed algorithm, parameters, result fields, limits, and interpretation.

[Example data](spark.md#example-data)

```python
from brainmodelkit.feature_selection.pyspark import sequential_selection

result = sequential_selection(
    df=df_train,  # Required: input rows for this operation (DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for selection: ordered candidate names (sequence[str]). Signature default=None.
    model="logistic_regression",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    model_params=None,  # Optional: concrete estimator settings using backend-native names (dict). Default=None.
    direction="forward",  # Optional: direction (str). Default='forward'.
    n_features_to_select=1,  # Optional: requested subset size (int). Default=1.
    scoring="roc_auc",  # Optional: scoring (str). Default='roc_auc'.
    cv=3,  # Optional: number of validation folds (int). Default=5.
    fold_col="fold",  # Optional: existing Spark integer fold assignment from zero through cv minus one (str). Default=None.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
)
print(result.selected_features)
```

### pandas usage

[Example data](setup.md)

**Supervised; Pandas behavior.** Forward selection adds the candidate with the best
cross-validated score to the current subset. Backward selection removes the
candidate whose removal gives the best score. Unlike RFE, it does not require
native importance attributes.

```python
from brainmodelkit.feature_selection.pandas import sequential_selection

result = sequential_selection(
    df_train=df,  # Required: labeled rows used for fitting (pd.DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    df_oot=None,  # Optional: held-out labeled evaluation rows (pd.DataFrame | None). Default=None.
    df_scoring=None,  # Optional: rows with all predictors, label optional (pd.DataFrame | None). Default=None.
    run_name="feature_selection",  # Optional: name for this training or selection run (str). Default='feature_selection'.
    model="logistic_regression",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    model_params=None,  # Optional: concrete estimator settings using backend-native names (dict | None). Default=None.
    direction="forward",  # Optional: direction (str). Default='forward'.
    n_features_to_select=3,  # Optional: requested subset size (int). Default=1.
    scoring="roc_auc",  # Optional: scoring (Any). Default='roc_auc'.
    cv=5,  # Optional: number of validation folds (Any). Default=5.
    n_jobs=None,  # Optional: parallel sklearn workers (int | None). Default=None.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
)
```

At each step, cross-validate each candidate addition or removal and keep the
subset with the highest mean score under the requested scorer. After reaching the requested count, fit the
estimator on all training rows using the selected columns. The result includes
the selected features and the fitted model.

Useful when performance matters more than a native importance proxy, especially
with a modest feature count. It can require many more fits than RFE and greedy
search need not find the globally best subset. Apply the same leakage and CV split
cautions as RFECV. See [sklearn sequential selection](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SequentialFeatureSelector.html).

## Computational cost and practical limits

Typical relative cost: **very high**, with overlapping tiers across methods.
This is an implementation-based estimate, not a benchmark or a universal ranking.
Spark: distributed CV fits for candidate subsets, then a final fit. Pandas: local CV fits for candidate subsets, then a final fit.
Rows, feature count, cardinality, iterations, folds, and the chosen estimator can
change which method dominates. Use this method for small candidate pools when justified;
do not run every selector as a fixed pipeline.

See the [backend comparison](../selection-costs.md) for an ordered shortlist
and [input contracts](../feature_selection.md) before comparing scores.
