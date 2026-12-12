# Permutation Importance: permutation_importance_selection

[Method index](../feature_selection.md#api-quick-reference) · [README quickstart](https://github.com/Celso-RQ-Valle/BrainModelKit#feature-selection)

Examples use preprocessed training data unless explicitly labeled held-out.
See the [complete runnable workflows](../../examples/feature_selection/README.md).

**Spark implementation:** read the [Spark algorithm and execution contract](spark.md#permutation_importance_selection).
The explanations below describe shared concepts and the Pandas behavior. Consult
the signatures for backend-specific arguments; they are not interchangeable.

## Signatures

### PySpark

```python
def permutation_importance_selection(
    model,
    df,
    target_col,
    feature_cols,
    *,
    scoring="roc_auc",
    n_repeats=5,
    random_state=42,
    threshold=None,
    top_k=None,
): ...
```

### Pandas

```python
def permutation_importance_selection(
    model,
    df,
    target_col,
    feature_cols,
    *,
    scoring="roc_auc",
    n_repeats=5,
    random_state=42,
    threshold=None,
    top_k=None,
    n_jobs=None,
): ...
```

The listings show accepted arguments and defaults. Pass optional controls by
keyword; permutation requires a fitted model first and RFE requires run_name first.

## Parameters

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `model` | fitted estimator | Yes | No default | Named or compatible native estimator; permutation requires an already fitted model. Model restrictions and return schemas are explained below. | `fitted_model` |
| `df` | backend DataFrame | Yes | No default | Held-out development DataFrame used to measure permutation importance. | `df_validation` |
| `target_col` | str | Yes | No default | Target column name; exclude it from feature_cols. Required for supervised methods. Spark requires both 0 and 1; Pandas class support is described below. | `'target'` |
| `feature_cols` | Sequence[str] | Yes | No default | Explicit nonempty ordered list of unique existing feature names. RFE alone can infer names starting feat_. Selection outputs preserve this order. | `["income", "age"]` |
| `scoring` | str | No | `'roc_auc'` | Spark accepts roc_auc or average_precision (Spark PR area). Pandas accepts a sklearn scorer. | `'roc_auc'` |
| `n_repeats` | int | No | `5` | Positive permutation repetitions per feature; diagnostics report their mean and population standard deviation. | `5` |
| `random_state` | int | No | `42` | Seed for supported random estimators/resampling. Spark partition/order changes may still change results. | `42` |
| `threshold` | float or None | No | `None` | Inclusive score cutoff; None disables it. For correlation, reject at absolute correlation >= threshold in [0,1]. | `None` |
| `top_k` | int or None | No | `None` | Optional positive integer rank limit no larger than candidate count. Intersects other gates; ties favor input order. | `None` |
| `n_jobs` (pandas only) | int or None | No | `None` | Pandas sklearn parallel-job control; None uses the library default. Not accepted by Spark. | `None` |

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

Use the [Spark setup](spark.md#example-data) or the [pandas setup](setup.md). From the repository root, run `python examples/feature_selection/method_example.py --backend spark --method permutation_importance_selection`. Use `--backend pandas` for the pandas example.

## How it works

### Spark usage

See [the complete Spark setup and permutation_importance_selection example](spark.md#permutation_importance_selection) for the
distributed algorithm, parameters, result fields, limits, and interpretation.

[Example data](spark.md#example-data)

```python
from brainmodelkit.feature_selection.pyspark import (
    feature_importance_selection,
    permutation_importance_selection,
)

model = feature_importance_selection(
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    model="decision_tree",  # Optional: estimator or supported algorithm (str or estimator). Default='random_forest'.
).model
result = permutation_importance_selection(
    model=model,  # Required: fitted estimator expecting the supplied predictor order. No default.
    df=df_validation,  # Required: input rows for this operation (DataFrame). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=candidate_feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    scoring="roc_auc",  # Optional: scoring (str). Default='roc_auc'.
    n_repeats=5,  # Optional: permutations per predictor (int). Default=5.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
    threshold=None,  # Optional: selection cutoff for the method-specific statistic (float or None). Default=None.
    top_k=1,  # Optional: maximum number of highest-ranked predictors (int). Default=None.
)
print(result.selected_features)
```

### pandas usage

[Example data](setup.md)

**Supervised evaluation; Pandas behavior.** For an already fitted model, permute one
feature repeatedly and measure the decrease in a chosen score. Larger decreases
indicate stronger model reliance. This function does not refit the model.

```python
from brainmodelkit.feature_selection.pandas import permutation_importance_selection

result = permutation_importance_selection(
    model=fitted_model,  # Required: fitted estimator expecting the supplied predictor order. No default.
    df=df_validation,  # Required: input rows for this operation (pd.DataFrame). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=candidate_feature_cols,  # Required: unique predictor names in model input order (Sequence[str]). No default.
    scoring="roc_auc",  # Optional: scoring (str). Default='roc_auc'.
    n_repeats=5,  # Optional: permutations per predictor (int). Default=5.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
    threshold=None,  # Optional: selection cutoff for the method-specific statistic (float | None). Default=None.
    top_k=5,  # Optional: maximum number of highest-ranked predictors (int | None). Default=None.
    n_jobs=None,  # Optional: parallel sklearn workers (int | None). Default=None.
)
```

Outputs are `feature`, `importance_mean`, `importance_std`, `ranking`, and
`selected`. `threshold` applies to the signed mean decrease, not its magnitude;
negative values can indicate noise. `n_jobs` controls sklearn parallel evaluation.
Use genuinely held-out data and preserve the fitted model's feature order.
If using that set to choose features, it becomes a selection set, not final test
data. Correlated features can substitute for one another and depress individual
importance. Repeats increase runtime; the standard deviation measures permutation
variation, not a confidence interval over new datasets. Spark supports native permutation; read the [Spark contract](spark.md#permutation_importance_selection).

## Computational cost and practical limits

Typical relative cost: **high**, with overlapping tiers across methods.
This is an implementation-based estimate, not a benchmark or a universal ranking.
Spark: repeated sorting, joins, and predictions per feature. Pandas: shuffle one local column and rescore per feature and repeat.
Rows, feature count, cardinality, iterations, folds, and the chosen estimator can
change which method dominates. Use this method for validate model reliance when justified;
do not run every selector as a fixed pipeline.

Spark uses RDD indexing and needs classic Spark Python workers; Spark Connect
is unsupported. Sorting, joins, and executor caches can dominate model work.

See the [backend comparison](../selection-costs.md) for an ordered shortlist
and [input contracts](../feature_selection.md) before comparing scores.
