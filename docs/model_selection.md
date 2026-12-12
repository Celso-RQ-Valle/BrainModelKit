# Cross-validation

[Documentation home](README.md) ? [Backend journeys](../README.md)

BrainModelKit cross-validation evaluates models using development data only.
It fits a fresh estimator for every fold, scores validation rows, and returns
fold-level and aggregate metrics. It does not persist models, create MLflow
runs, mutate the input frame, or use an OOT frame.

Use the labeled training frame from the [Spark data preparation example](modeling-journeys.md#spark-build-features). Each numeric predictor must be finite. For stratified CV, include enough examples of each target class for every fold.

```python
from brainmodelkit.model_selection.pyspark import cross_validate
# For pandas: from brainmodelkit.model_selection.pandas import cross_validate

feature_cols = ["feature_01", "feature_02"]  # Ordered list[str] of predictors.
result = cross_validate(
    df=df_train,  # Required: input rows for this operation (Spark DataFrame). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (Sequence[str]). No default.
    model="logistic_regression",  # Required: estimator or supported algorithm (str or estimator). No default.
    cv=5,  # Optional: number of validation folds (int). Default=5.
    strategy="stratified",  # Optional: strategy (str). Default='stratified'.
    random_state=42,  # Optional: reproducibility seed (int | None). Default=42.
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
