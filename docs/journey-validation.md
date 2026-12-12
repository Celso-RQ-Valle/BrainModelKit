# Validation and optimization without consuming final OOT

[Documentation home](README.md) ? [CV contract](model_selection.md) ? [Optimization reference](optimization.md)

The main [runnable journeys](../examples/journey/README.md) use explicit April
training, May validation, and June OOT with two manual configurations. They keep
selection on April and compare only on May. That temporal holdout is the default
story; the following are **alternative development branches**, starting after data
preparation/building, not after making choices using the final OOT metrics.

CV refits a model on each development fold. Hyperparameter optimization repeats
that process for parameter candidates and chooses a configuration. Selection
itself is fitting: CV on a subset selected with all fold labels is not an unbiased
assessment of the selector + model pipeline. The examples below deliberately use
**two predetermined features**, not the main workflow's learned `selected_features`.
Fixed zero filling was chosen in advance and estimates no statistics.

## Spark API alternatives

Continue only the Spark data preparation/building cells, which define `df_train`,
`df_validation`, and `df_oot`. Do not run the final evaluation first.

```python
from brainmodelkit.model_selection.pyspark import cross_validate

# python -m pip install "brainmodelkit[pyspark,optimization]"
# python -m pip install "brainmodelkit[pyspark,optimization] @ git+https://github.com/Celso-RQ-Valle/BrainModelKit.git@main"
from brainmodelkit.optimization.pyspark import optimize
from brainmodelkit.training.pyspark import train_model

feature_cols = ["revenue_current", "balance_current"]
cv_result = cross_validate(
    df=df_train,  # Required: input rows for this operation (DataFrame). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (Sequence[str]). No default.
    model="logistic_regression",  # Required: estimator or supported algorithm (str or estimator). No default.
    model_params={
        "maxIter": 10
    },  # Optional: concrete estimator settings using backend-native names (dict | None). Default=None.
    cv=2,  # Optional: number of validation folds (int). Default=5.
    metrics=[
        "auc"
    ],  # Optional: names of metrics to compute for each fold (Sequence[str]). Default=('ks', 'auc', 'gini').
)
print(cv_result.fold_metrics)
print(cv_result.summary)

tuning = optimize(
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_validation,  # Required: validation rows used to compare trials (DataFrame). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (Sequence[str]). No default.
    model="logistic_regression",  # Required: estimator or supported algorithm (str or estimator). No default.
    search_space={
        "regParam": [0.01, 0.1]
    },  # Required: estimator parameter names mapped to search specifications (dict[str, Any]). No default.
    objective_metric="auc_cv",  # Optional: objective metric (str). Default='ks'.
    n_trials=2,  # Optional: number of optimization trials (int). Default=50.
    cv=2,  # Optional: number of validation folds (int). Default=5.
    metrics=[
        "auc"
    ],  # Optional: names of metrics to compute for each fold (Sequence[str]). Default=('ks', 'auc', 'gini').
)
print(tuning.best_params, tuning.best_value)
print(tuning.trials)
# Freeze configuration; only now refit on development and evaluate final OOT.
df_development = df_train.unionByName(df_validation)
result = train_model(
    run_name="tuned_final",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_development,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    model="logistic_regression",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    model_params=tuning.best_params,  # Optional: concrete estimator settings using backend-native names (dict). Default=None.
    save_model_to="none",  # Optional: artifact destination (folder, mlflow or none) (Literal['folder', 'mlflow', 'none']). Default="folder".
)
```

Stratified CV here estimates performance on exchangeable development accounts;
it is not temporal validation. With temporal dependence, use explicit forward
splits and fit transforms/selection on each training slice. Spark centralized
`date_col`/`strategy="time_series"` creates ordered blocks but uses all other
blocks to train. `fold_col` likewise means complementary folds, not forward-only
training. A Spark estimator must expose the feature/label/probability parameters
expected by the factory; the API does not accept an arbitrary preprocessing callback.

## pandas API alternatives

Continue only the pandas data preparation/building cells. This branch also fixes
its feature recipe before CV and does not reuse globally selected features.

```python
import pandas as pd
from brainmodelkit.model_selection.pandas import cross_validate

# python -m pip install "brainmodelkit[pandas,optimization]"
# python -m pip install "brainmodelkit[pandas,optimization] @ git+https://github.com/Celso-RQ-Valle/BrainModelKit.git@main"
from brainmodelkit.optimization.pandas import optimize
from brainmodelkit.training.pandas import train_model

feature_cols = ["revenue_current", "balance_current"]
cv_result = cross_validate(
    df=df_train,  # Required: input rows for this operation (pd.DataFrame). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (Sequence[str]). No default.
    model="logistic_regression",  # Required: estimator or supported algorithm (str or estimator). No default.
    model_params={
        "max_iter": 1000
    },  # Optional: concrete estimator settings using backend-native names (dict | None). Default=None.
    cv=2,  # Optional: number of validation folds (int). Default=5.
    metrics=[
        "auc"
    ],  # Optional: names of metrics to compute for each fold (Sequence[str]). Default=('ks', 'auc', 'gini').
)
print(cv_result.fold_metrics)
print(cv_result.summary)

tuning = optimize(
    df_train=df_train,  # Required: labeled rows used for fitting (pd.DataFrame). No default.
    df_oot=df_validation,  # Required: validation rows used to compare trials (pd.DataFrame). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (Sequence[str]). No default.
    model="logistic_regression",  # Required: estimator or supported algorithm (str or estimator). No default.
    search_space={
        "C": [0.1, 1.0]
    },  # Required: estimator parameter names mapped to search specifications (dict[str, Any]). No default.
    objective_metric="auc_cv",  # Optional: objective metric (str). Default='ks'.
    n_trials=2,  # Optional: number of optimization trials (int). Default=50.
    cv=2,  # Optional: number of validation folds (int). Default=5.
    metrics=[
        "auc"
    ],  # Optional: names of metrics to compute for each fold (Sequence[str]). Default=('ks', 'auc', 'gini').
)
print(tuning.best_params, tuning.best_value)
print(tuning.trials)
df_development = pd.concat([df_train, df_validation], ignore_index=True)
result = train_model(
    run_name="tuned_final",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_development,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    model="logistic_regression",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    model_params=tuning.best_params,  # Optional: concrete estimator settings using backend-native names (dict). Default=None.
    save_model_to="none",  # Optional: artifact destination (folder, mlflow or none) (Literal['folder', 'mlflow', 'none']). Default="folder".
)
```

For learned preprocessing and supervised selection, use a cloneable pipeline
fitted anew inside each fold. **Standalone alternative**, using the same prepared
training frame but not the preceding global selection:

```python
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    SelectKBest(f_classif, k=1),
    LogisticRegression(max_iter=1000),
)
cv_result = cross_validate(
    df=df_train,  # Required: input rows for this operation (pd.DataFrame). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (Sequence[str]). No default.
    model=pipeline,  # Required: estimator or supported algorithm (str or estimator). No default.
    cv=2,  # Optional: number of validation folds (int). Default=5.
    metrics=[
        "auc"
    ],  # Optional: names of metrics to compute for each fold (Sequence[str]). Default=('ks', 'auc', 'gini').
)
```

This demonstrates sklearn fold-fitted selection, not an automatic BrainModelKit
selector pipeline. For BrainModelKit selectors requiring DataFrames, use explicit
fold iteration: fit preprocessing on fold-training rows, transform both slices,
select on transformed training only, train, score validation, and aggregate.
Pandas `date_col` uses expanding `TimeSeriesSplit`; design entity/time boundaries
and target maturation gaps before splitting.

## Configuration and result contracts

`cross_validate` returns `CrossValidationResult`: fold metrics, metric mean/std
summary, optional train metrics and fitted models. Pandas tables are DataFrames;
Spark fold records and summaries are Python lists of dictionaries. The detailed
CV guide explains `strategy`, `group_col`, `date_col`, `fold_col` (Spark), metrics,
and optional models. No model persistence occurs.

`optimize` returns a study, `best_params`, `best_value`, `trials`, `best_model`,
selected trial number, and optional feasibility result. `best_model` is refitted
on `df_train`, not train + validation; the explicit final call above defines that
refit policy. `df_oot=df_validation` supplies development diagnostics to trials.
The default objective is `ks_cv`. These examples explicitly choose `auc_cv`.
Keep final OOT separate even
if its metrics would be diagnostic. If an objective/constraint names `*_oot`,
that frame is actively used for tuning and must be treated as validation.

Optimization currently uses stratified CV and exposes no strategy/group/date/fold
or arbitrary fold-preprocessing callback arguments. It is not a substitute for
custom temporal search. A pandas estimator pipeline can still encapsulate learned
transforms. Read [search spaces, metric aliases, constraints and feasibility](optimization.md)
before using advanced objectives. Spark's `lgbm_backend` is a top-level execution
choice, never a tunable estimator parameter. `save_as` belongs to optimization;
`save_model_to` belongs to training. They are not interchangeable keywords.
