# Cross-validation

[Documentation home](README.md) ? [Backend journeys](../README.md)

BrainModelKit cross-validation evaluates models using development data only.
It fits a fresh estimator for every fold, scores validation rows, and returns
fold-level and aggregate metrics. It does not persist models, create MLflow
runs, mutate the input frame, or use an OOT frame.

```python
from brainmodelkit.model_selection.pyspark import cross_validate
# For pandas: from brainmodelkit.model_selection.pandas import cross_validate

result = cross_validate(
    df_train,
    "target",
    features,
    "logistic_regression",
    cv=5,
    strategy="stratified",
    random_state=42,
)
print(result.fold_metrics)
print(result.summary)
```

Use `strategy="kfold"` for ordinary shuffled folds, `strategy="stratified"`
for binary classification, `group_col`/`strategy="group"` when observations
from one entity must stay together, and `date_col`/`strategy="time_series"`
for pandas expanding-window splits. **Spark time ordering is different:** it
forms contiguous date blocks, then trains each fold on every other block,
including later blocks. It is not forward-only forecasting validation. Use
explicit chronological train/validation calls for that task. Spark additionally accepts
`fold_col`, containing integer IDs from `0` through `cv - 1`, so externally
created folds can be consumed without regeneration. Numeric IDs must be exactly integral. Spark checks both target classes in every training and validation subset before fitting. Spark CV also accepts `metrics=("average_precision",)` for the native `areaUnderPR` metric.

CV is a model-development estimate, not a final fit and not external testing.
Keep `df_oot` separate: select features and parameters using `df_train`, fit
the final model on all of `df_train`, and evaluate that model once on `df_oot`.
Preprocessing that learns state (imputation, encoding, scaling, or selection)
must be inside a fold-fitted pipeline; preprocessing the complete frame first
can leak validation information.

`rfecv` and `sequential_selection` have their own backend-specific search/fold
implementations; do not infer identical split behavior from the centralized CV
API. Their search remains responsible for elimination or greedy decisions. The result can also be passed directly to future
hyperparameter optimization loops, one parameter candidate at a time.

See [connected CV and optimization alternatives](journey-validation.md) for
fixed-feature examples, fold-fitted preprocessing, and optimizer limitations.
