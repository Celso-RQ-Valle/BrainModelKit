# Modeling journeys

Choose [PySpark](#spark-guide) or [pandas](#pandas-guide). Run the sections for your backend in order. Each workflow uses separate chronological training, validation, and final evaluation populations.

## Spark guide

### Spark install and diagnose

```bash
python -m pip install "brainmodelkit[pyspark]"
```

Python **3.10+** is the packaging minimum. Spark also needs compatible Java and a configured Spark runtime (PySpark >=3.5); consult the tested matrix rather than treating the packaging minimum as universal compatibility.
For unreleased checkout examples, use `python -m pip install -e ".[pyspark]"`.

```python
import brainmodelkit as bmk

report = bmk.doctor(
    backend="pyspark",  # Optional: environment to inspect: pandas or pyspark (str). Default=None.
    model="logistic_regression",  # Optional: algorithm name to diagnose (str). Requires backend. Default=None.
    save_model_to="none",  # Optional: artifact destination (folder, mlflow or none) (str). Default=None.
)
```

`READY` means inspected prerequisites are present; it does not certify an actual
fit, native library execution, credentials, or artifact writes. `PARTIAL` identifies
checks that could not be completed. See [Doctor and setup](setup.md#environment-doctor)
and the [tested compatibility matrix](release-readiness.md).
Keep managed Spark versions; see [managed installs and SynapseML setup](setup.md#installation). LightGBM execution choices are explained under training below.

### Spark prepare data

**Continuing the main workflow.** Use the project's `simulate_credit_data` and
`simulate_bureau_history` APIs. The credit simulator supplies the binary default
label, company-size segments, and 20 numeric inputs. Its noisy class-conditional
signal is for demonstrations, not a production labeling recipe or benchmark.
Bureau histories are simulated independently of the credit label.

```python
from datetime import date

from pyspark.sql import SparkSession, functions as F
from brainmodelkit.pyspark import simulate_credit_data, simulate_bureau_history

spark = SparkSession.builder.appName("BrainModelKitJourney").getOrCreate()
credit, credit_feature_cols = simulate_credit_data(
    spark_session=spark,  # Optional: existing Spark session. Omission obtains or creates a local session (SparkSession | None). Default=None.
    row_count=1200,  # Optional: number of synthetic credit records (int). Default=10000.
    feature_count=20,  # Optional: number of numeric predictors to generate (int). Default=20.
    max_days=90,  # Optional: maximum reference-date offset in days (int). Default=30.
    seed=42,  # Optional: seed for the randomized operation (int). Default=42.
)
# The simulator dates are relative to today. Rebase them for fixed tutorial splits.
first_date = credit.agg(F.min("reference_date")).first()[0]
df_spine = (
    credit.withColumn(
        "reference_date",
        F.date_add(
            F.lit(date(2026, 4, 1)), F.datediff("reference_date", F.lit(first_date))
        ),
    )
    .withColumnRenamed("company_id", "account_id")
    .withColumnRenamed("default_flag", "target")
    .withColumnRenamed("company_size", "segment")
)
df_base = simulate_bureau_history(
    df_customers=df_spine.select(
        "account_id"
    ),  # Required: customers (DataFrame). No default.
    entity_cols="account_id",  # Required: entity key or ordered composite key (str | Sequence[str]). No default.
    initial_date="2025-10-01",  # Required: inclusive beginning of the simulated history (str | date). No default.
    final_date="2026-06-30",  # Required: inclusive end of the simulated history (str | date). No default.
    seed=42,  # Optional: seed for the randomized operation (int). Default=42.
)

# Optional: export this small credit sample for the pandas guide (requires pandas).
df_spine.toPandas().to_csv("simulated_credit.csv", index=False)
```

| Frame | Required here | Role |
| --- | --- | --- |
| `df_base` | `account_id`, `observation_date`, numeric `bureau_score` | Simulated historical source; no duplicate entity/date pairs. |
| `df_spine` | `account_id`, `reference_date`, binary `target`, `segment`, `feature_01` through `feature_20` | Simulated credit records; target 1 is default. Segment is company size and is used only for diagnostics. |

April is development training, May is validation, and June is final OOT.
These are chronological partitions of simulated dates, not evidence of real
out-of-time performance. With real data, use labels whose outcomes are observable
for each training period and inputs available by the reference date.
See the [credit simulation](standalone-examples.md#spark-credit-simulation)
and [history simulation](standalone-examples.md#spark-history-simulation) options.

### Spark features

#### Spark build features

Building creates explanatory variables; selection later chooses which enter a
model. Every reference row uses matching entity keys and its own reference date.

```python
from brainmodelkit.pyspark import build_features

enriched = build_features(
    df_base=df_base,  # Required: dated measurement history (DataFrame). No default.
    df_spine=df_spine,  # Required: entities and reference dates to enrich (DataFrame). No default.
    key_cols=[
        "account_id"
    ],  # Required: entity identifier column names (str | Sequence[str]). No default.
    value_cols=[
        "bureau_score"
    ],  # Required: numeric measurement names, including any requested computed columns (str | Sequence[str]). No default.
    reference_date_col="reference_date",  # Optional: reference date column on the spine (str). Default='dt_ref'.
    windows=[
        1,
        3,
        6,
    ],  # Optional: positive lookback lengths in the configured period unit (Sequence[int]). Default=(3, 6, 9).
    lags=[
        1,
        2,
        3,
    ],  # Optional: positive offsets at which to look up earlier observations (Sequence[int]). Default=(1, 2, 8).
    period_unit="months",  # Optional: unit used to interpret windows and lags (str). Default='months'.
    aggregations=[
        "mean",
        "median",
        "min",
        "max",
        "std",
        "sum",
        "count",
    ],  # Optional: window summaries: mean, median, max, min, std, sum or count (Sequence[str]). Default=('mean', 'median', 'max', 'min', 'std', 'sum', 'count').
)
history_feature_cols = [c for c in enriched.columns if c not in df_spine.columns]
candidate_feature_cols = credit_feature_cols + history_feature_cols
```

For explicit row-level arithmetic, use `create_cols` with nested operation
dictionaries; see the [runnable composite-key example](../examples/temporal/custom_columns.py)
and [parameter reference](temporal.md#custom-row-level-arithmetic).
Defaults `create_cols=None, nullable=True` preserve temporal values. Set
`nullable=False` to zero-fill existing numerical observations before calculations,
without creating absent periods. Generated feature names now use single
underscores; update downstream feature lists (see [migration](temporal.md#migration)).

Enable comparisons with each variable's own history using the same inputs:

```python
feature_options = dict(
    key_cols=["account_id"],
    reference_date_col="reference_date",
    windows=[1, 3, 6],
    lags=[1, 2, 3],
    period_unit="months",
    aggregations=["mean", "median", "min", "max", "std", "sum", "count"],
)
enriched = build_features(
    df_base=df_base,  # Required: dated measurement history (pd.DataFrame). No default.
    df_spine=df_spine,  # Required: entities and reference dates to enrich (pd.DataFrame). No default.
    value_cols=[
        "bureau_score"
    ],  # Required: numeric measurement names, including any requested computed columns (str | Sequence[str]). No default.
    relative_historico=True,  # Optional: include derived differences, ratios and other relationship features (bool). Default=False.
    **feature_options,
)
history_feature_cols = [c for c in enriched.columns if c not in df_spine.columns]
candidate_feature_cols = credit_feature_cols + history_feature_cols
```

For a utilization example, derive reproducible illustrative balances and changing
limits from the simulated history, then define a custom ratio expression.
Set `relative_historico=False` for
ratio-series temporal features alone.

```python
df_base = df_base.withColumn(
    "used_balance", F.col("bureau_score") * F.lit(0.2)
).withColumn("credit_limit", F.lit(100.0) + F.month("observation_date") * F.lit(20.0))
enriched = build_features(
    df_base=df_base,  # Required: dated measurement history (pd.DataFrame). No default.
    df_spine=df_spine,  # Required: entities and reference dates to enrich (pd.DataFrame). No default.
    value_cols=[
        "used_balance",
        "credit_limit",
        "used_balance_over_credit_limit",
    ],  # Required: numeric measurement names, including any requested computed columns (str | Sequence[str]). No default.
    create_cols={
        "used_balance_over_credit_limit": {
            "op": "divide",
            "args": [{"col": "used_balance"}, {"col": "credit_limit"}],
        }
    },  # Optional: create cols (dict | None). Default=None.
    relative_historico=True,  # Optional: include derived differences, ratios and other relationship features (bool). Default=False.
    **feature_options,
)
history_feature_cols = [c for c in enriched.columns if c not in df_spine.columns]
candidate_feature_cols = credit_feature_cols + history_feature_cols
```

Each call replaces `enriched`; continue below with the version you want to model.
The last call includes original features, per-observation ratios, and historical
comparisons for each selected series. Used-balance/limit is utilization;
cross-column relationships require explicit expressions.
See [relationships and naming](temporal.md#optional-relationship-families)
for formulas, ratio scales, and missing-value rules.

`date_col` defaults to `observation_date`. Windows are **(reference - k periods,
reference]**; lags use the latest non-null value at or before reference - k periods.
Units are days, seven-day weeks, or calendar months (clipped at month end).
Supported aggregations are mean, exact median, min, max, sample std, **sum**, and
count. Each source gets current/lag values, `_date_diff_days` latency relative
to the spine reference date, and `current_minus_mean` for every window.
No generated lookup dates are returned. The spine's columns and duplicate rows remain.

Missing lookups/statistics are null; empty windows have count zero, including a
null sum. This recipe uses fixed zero filling as an explicit demonstration policy;
it learns no statistics from validation or OOT. In production, fit any learned
imputer/encoder on training data only and inside folds for CV. Keys, dates, target,
segment, status, and industry section never enter `candidate_feature_cols`.
The inputs combine the simulator's numeric credit columns with all enabled temporal features.

```python
enriched = enriched.fillna(0, subset=candidate_feature_cols)
df_train = enriched.filter("reference_date < '2026-05-01'")
df_validation = enriched.filter(
    "reference_date >= '2026-05-01' AND reference_date < '2026-06-01'"
)
df_oot = enriched.filter("reference_date >= '2026-06-01'")
```

Spark joins can expand sharply with many reference dates per entity; unlimited-staleness lookups retain all earlier history. Validation adds scans/shuffles; exact median needs group memory.
The [full feature catalog](temporal.md#temporal-semantics) covers naming,
all aggregations, optional relationships, staleness, boundaries, and validation.

<a id="build-feature-parameters"></a>
The same parameters apply to both backends:

| Parameter | Default | Effect |
| --- | --- | --- |
| `key_cols` | Required | Entity key column(s). |
| `value_cols` | Required | Numeric historical series to enrich. |
| `date_col` | `"observation_date"` | Observation date in `df_base`. |
| `reference_date_col` | `"dt_ref"` | Reference date in `df_spine`. |
| `period_unit` | `"months"` | Calendar months, weeks, or days. |
| `windows` | `(3, 6, 9)` | Rolling-window lengths. |
| `lags` | `(1, 2, 8)` | As-of lookup offsets. |
| `aggregations` | `("mean", "median", "max", "min", "std", "sum", "count")` | Requested window statistics. |
| `max_staleness_days` | `None` | Optional maximum age relative to each lookup cutoff. |
| `relative_historico` | `False` | Compare current values with requested lags and enabled level statistics. |
| `create_cols` | `None` | Named arithmetic expressions; include each name in `value_cols`. |
| `nullable` | `True` | Preserve missing observations; `False` zero-fills numeric observations. |

Current/lag values, observation ages, requested window statistics, and
`current_minus_mean` are automatic. Own-history comparisons require
`relative_historico=True`; cross-column ratios require `create_cols`.

**Migration:** `ref_col` has been removed on both backends. Calls such as
`ref_col="credit_limit"` must use an explicit divide expression as above and
include its name in `value_cols`. Percentage-point differences are no longer
automatically generated. See [migration](temporal.md#migration).

Validate provider returns before generating features with
[external dataframe validation](../README.md#external-dataframe-validation).

#### Spark feature selection

See [feature selection examples](feature_selection/examples.md) for all 17 selectors in PySpark and pandas, with links to how each method works. For Stability Selection (VDI / Feature PSI), pass development validation data as `df_oot` and reserve the final holdout for evaluation.

Fit selectors on development training rows only, then carry their ordered output
into training. This minimal filter removes constants; it is not supervised ranking.

```python
from brainmodelkit.feature_selection.pyspark import variance_filter

selection = variance_filter(
    df=df_train,  # Required: input rows for this operation (DataFrame). No default.
    feature_cols=candidate_feature_cols,  # Optional: unique predictor names in model input order (Sequence[str] | None). Default=None.
)
selected_feature_cols = selection.selected_features
if not selected_feature_cols:
    raise ValueError("No features survived; inspect selection.feature_table")
```

Start with unusable inputs, examine redundancy/univariate signal when appropriate,
then consider model-based and expensive iterative methods. Do not run every method
by default.

Cost tiers are qualitative estimates. Runtime depends on row count, feature count,
cardinality, model choice, iterations, repeats, CV folds, and execution resources.
Here p is the number of input features. A full feature-pair matrix uses O(p^2)
memory, which can limit a Spark driver independently of runtime.

| Method | Purpose | Relative cost | Main cost driver | When to use | Guide |
| --- | --- | --- | --- | --- | --- |
| `completeness` | Availability | Low | Non-null aggregates; grouped shuffles | Missing-input screening | [Details](feature_selection/completeness.md) |
| `variance_filter` | Remove constants | Low | Native var_pop aggregates | Before fitting | [Details](feature_selection/variance_filter.md) |
| `cardinality` | Distinct values | Low to moderate | Exact distinct counts and shuffles | Before encoding | [Details](feature_selection/cardinality.md) |
| `anova` | Class-mean signal | Low to moderate | Two class summaries per feature | Numeric screening | [Details](feature_selection/anova.md) |
| `chi_square` | Count/category association | Low to moderate | Categorical contingency tables | Integer category codes | [Details](feature_selection/chi_square.md) |
| `information_value` | Binary distribution separation | Moderate | Quantiles and grouped bin counts | Inspect WoE bins | [Details](feature_selection/information_value.md) |
| Stability Selection (VDI / Feature PSI) (`distribution_stability`) | Population shift per feature | Moderate | Reference quantiles, two bin-count distributions, optional group counts | Screen unlabeled development populations | [Method](feature_selection/distribution_stability.md) |
| `mutual_information` | Nonlinear univariate signal | Moderate | Quantile binning and joint-count shuffles | Nonlinear screening | [Details](feature_selection/mutual_information.md) |
| `correlation_filter` | Reduce redundancy | Moderate to high | Distributed correlation (ranking for Spearman); O(p^2) driver memory | After quality checks | [Details](feature_selection/correlation_filter.md) |
| `l1_selection` | Sparse linear subset | Moderate to high | Distributed logistic iterations | Compact linear models | [Details](feature_selection/l1_selection.md) |
| `feature_importance_selection` | Model-based ranking | Moderate to high | One native model fit | Capture model-specific signal | [Details](feature_selection/feature_importance_selection.md) |
| `permutation_importance_selection` | Held-out reliance | High | Repeated sorting, joins, and predictions per feature | Validate model reliance | [Details](feature_selection/permutation_importance_selection.md) |
| `rfe` | Recursive elimination | High | Distributed fits per step; reports | Conditional importance | [Details](feature_selection/rfe.md) |
| Stability Selection (Bootstrap) (`stability_selection`) | Selection repeatability | High to very high | Model fits on Poisson resamples, per group when grouped | Check robustness | [Details](feature_selection/stability_selection.md) |
| `rfecv` | Choose subset size | Very high | Full-data elimination, CV fits per subset, then elimination again to the chosen size | Budgeted subset search | [Details](feature_selection/rfecv.md) |
| `sequential_selection` | Greedy subset search | Very high | Distributed CV fits for candidate subsets, then a final fit | Small candidate pools | [Details](feature_selection/sequential_selection.md) |
| `boruta` | All-relevant selection | Very high | Shadow sorts/joins + repeated forests | All-relevant hypothesis testing | [Details](feature_selection/boruta.md) |

Spark collects bounded statistics and model summaries, including a feature-pair correlation matrix and bounded stability group keys. Permutation and Boruta require classic Spark Python workers, not Spark Connect; distribution is not a guarantee of lower cost.
See [cost evidence and backend differences](selection-costs.md) and
[selection contracts](feature_selection.md) for target requirements and diagnostics.

<a id="spark-validate-and-optimize"></a>

### Spark optimize hyperparameters

#### Example 1. Traditional hyperparameter optimization

Use the prepared PySpark DataFrames `df_train` (training) and `df_validation` (development validation). Both need numeric `feature_01` and `feature_02` columns and both classes of the binary `target`.

Use the April training and May validation frames from the [Spark preparation](#spark-prepare-data) and feature steps. Install `brainmodelkit[pyspark,optimization]`.

Maximize validation AUC with logistic regression. Pass development validation as `df_oot` and keep the separate final OOT untouched. Choose `objective_metric="auc_cv"` to select by mean held-out CV AUC instead. Use `direction="minimize"` when smaller values are preferable.

```python
from brainmodelkit.optimization.pyspark import optimize

feature_cols = ["feature_01", "feature_02"]
search_space = {"regParam": [0.01, 1.0]}  # Spark ML regularization strength.
tuning = optimize(
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_validation,  # Required: validation rows used to compare trials (DataFrame). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (Sequence[str]). No default.
    model="logistic_regression",  # Required: estimator or supported algorithm (str or estimator). No default.
    search_space=search_space,  # Required: estimator parameter names mapped to search specifications (dict[str, Any]). No default.
    objective_metric="auc_oot",  # Optional: objective metric (str). Default='ks'.
    direction="maximize",  # Optional: maximize or minimize the objective (str). Default='maximize'.
    n_trials=20,  # Optional: number of optimization trials (int). Default=50.
    cv=3,  # Optional: number of validation folds (int). Default=5.
    save_trials_path="optimization_trials.csv",  # Optional: save trials path (str | None). Default=None.
)
best_params = tuning.best_params
row = tuning.selected_record
print(best_params, row["objective_metric"], row["objective_value"])
# print(tuning.trials)  # Optional trial table.
```

[Parameters and defaults](optimization.md#parameters) | [Accepted metrics](optimization.md#metrics-selection-and-migration) | [Models and hyperparameters](optimization.md#estimator-compatibility) | [Search spaces](optimization.md#search-spaces) | [Constrained examples](optimization.md#optional-constraint)

#### Example 2. Feasibility-first constrained optimization

Use the prepared PySpark DataFrames `df_train` (training) and `df_validation` (development validation). Both need numeric `feature_01` and `feature_02` columns and both classes of the binary `target`.

Require an absolute training-validation KS gap of at most five percentage points, then maximize validation KS among feasible candidates. Infeasible candidates rank by smallest violation. If all miss, the optimizer warns and returns the closest completed candidate, breaking ties by objective and then earliest trial. Sampling can still explore infeasible candidates, and individual trials can perform worse.

```python
from brainmodelkit.optimization.pyspark import optimize

feature_cols = ["feature_01", "feature_02"]
search_space = {"regParam": [0.01, 1.0]}  # Spark ML regularization strength.
constrained = optimize(
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_validation,  # Required: validation rows used to compare trials (DataFrame). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (Sequence[str]). No default.
    model="logistic_regression",  # Required: estimator or supported algorithm (str or estimator). No default.
    search_space=search_space,  # Required: estimator parameter names mapped to search specifications (dict[str, Any]). No default.
    objective_metric="ks_oot",  # Optional: objective metric (str). Default='ks'.
    direction="maximize",  # Optional: maximize or minimize the objective (str). Default='maximize'.
    target_metric="abs_shift_ks_train_oot",  # Optional: metric constrained during trial selection (str | None). Default=None.
    target_limit=0.05,  # Optional: constraint threshold in decimal units (float | None). Default=None.
    target_operator="<=",  # Optional: inclusive constraint comparison (<= or >=) (str | None). Default=None.
    n_trials=20,  # Optional: number of optimization trials (int). Default=50.
    cv=3,  # Optional: number of validation folds (int). Default=5.
)
row = constrained.selected_record
if constrained.constraint_satisfied:
    print("Target met")
else:
    print("Warning: target missed. Showing the least-violating fallback.")
print(
    row["constraint_metric"],
    row["constraint_operator"],
    row["constraint_limit"],
    "observed",
    row["constraint_observed"],
    "violation",
    row["constraint_violation"],
)
print(row["objective_metric"], row["objective_value"], constrained.best_params)
print(constrained.best_model)
```

For the inverse configuration, use `target_metric="ks_oot"`, `target_operator=">="` and `target_limit=0.50`. Set `objective_metric="abs_shift_ks_train_oot"` and `direction="minimize"` to select the smallest gap among candidates meeting the validation KS floor.

[Parameters and defaults](optimization.md#parameters) | [Accepted metrics](optimization.md#metrics-selection-and-migration) | [Models and hyperparameters](optimization.md#estimator-compatibility) | [Search spaces](optimization.md#search-spaces)

The optimizer also computes stratified CV diagnostics on April; these are not
forward temporal validation. These two features are fixed before looking at any fold. Learned preprocessing and supervised selection must be fitted
inside folds for unbiased CV; the optimizer has no fold callbacks.
See [validation alternatives](journey-validation.md#spark-api-alternatives).

### Spark train

Run [Spark data preparation](#spark-prepare-data) and [feature construction](#spark-build-features) through the April, May and June split. This defines df_train, df_validation and df_oot. Each must contain the numeric predictors below and a non-null integer `target` encoded as 0 or 1. Include both classes in training and evaluation for defined KS and AUC. Handle missing predictor values before fitting logistic regression. Reserve the June frame for final evaluation. Choose one of the following training paths.

#### Manually specified hyperparameters

This path requires only the prepared data and the training module. Omit `model_params` or pass `None` to use the classifier's settings without overrides.

```python
from brainmodelkit.training.pyspark import train_model

feature_cols = ["feature_01", "feature_02"]  # list[str], in prediction order.
model_params = {  # dict[str, object] of concrete estimator settings.
    "regParam": 0.01,  # Nonnegative regularization strength.
    "maxIter": 100,  # Maximum optimizer iterations.
    "elasticNetParam": 0.0,  # Pure L2 penalty; 1.0 selects pure L1.
}
df_development = df_train.unionByName(df_validation)
result = train_model(
    run_name="final",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_development,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    model="logistic_regression",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    model_params=model_params,  # Optional: concrete estimator settings using backend-native names (dict). Default=None.
    save_model_to="none",  # Optional: artifact destination (folder, mlflow or none) (Literal['folder', 'mlflow', 'none']). Default="folder".
)
print(result.metrics)
result.oot_predictions.select("target", "score").show(5)
```

#### Hyperparameters selected by optimization

Run the traditional `optimize()` example above on April training and May validation first. Its `OptimizationResult`, named `tuning`, holds `best_params` as a `dict[str, Any]` mapping estimator parameter names to the selected values. Optimization evaluates the supplied predictors and does not select columns. Refit on April and May together after fixing the configuration.

```python
from brainmodelkit.training.pyspark import train_model

feature_cols = ["feature_01", "feature_02"]  # Same ordered list used in optimize().
model_params = tuning.best_params.copy()
# Optional manual override before fitting: model_params["regParam"] = 0.02
df_development = df_train.unionByName(df_validation)
result = train_model(
    run_name="final",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_development,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    model="logistic_regression",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    model_params=model_params,  # Optional: concrete estimator settings using backend-native names (dict). Default=None.
    save_model_to="none",  # Optional: artifact destination (folder, mlflow or none) (Literal['folder', 'mlflow', 'none']). Default="folder".
)
print(result.metrics)
result.oot_predictions.select("target", "score").show(5)
```

`TrainingResult` contains the fitted model, metrics, feature importance,
`oot_predictions`, optional `scoring_predictions`, and persistence metadata.
Use the [full training contract](training.md#training-parameter-reference)
for all parameters and [output fields](training.md#training-outputs).

| Model | Public identifier | Dependency/backend | Key notes | Example settings in `model_params` |
| --- | --- | --- | --- | --- |
| Logistic regression | `logistic_regression` | Spark ML | Linear probability classifier | `{"regParam": 0.1, "maxIter": 20}` |
| Decision tree | `decision_tree` | Spark ML | Single tree | `{"maxDepth": 4}` |
| Random forest | `random_forest` | Spark ML | Tree ensemble | `{"numTrees": 20, "maxDepth": 5}` |
| Gradient boosting | `gradient_boosting` | Spark ML GBT | Binary boosted trees | `{"maxIter": 20}` |
| LightGBM | `lightgbm` / `lgbm` | SparkLightGBM or SynapseML | Backend choice below | `{"num_iterations": 20}` for default backend |
| Custom estimator | Estimator object | Compatible Spark ML stage | Must expose required probability/feature/label parameters | Native `setParams` names |

Pass `lgbm_backend="default"` or `"synapseml"` directly to `train_model`,
`cross_validate`, or `optimize`, **not** inside `model_params`. Default SparkLightGBM
uses native names (`num_iterations`, `learning_rate`); SynapseML uses camelCase
(`numIterations`, `learningRate`) and matching JVM artifacts.
Default local SparkLightGBM can collect training rows into driver NumPy arrays;
`num_workers>1` enables distributed native training with executor/barrier constraints.
See [LightGBM training examples](training.md#choosing-the-lightgbm-backend)
and [runtime requirements](optimization.md#spark-lightgbm).

### Spark evaluate metrics

Use the frozen model's June OOT predictions for the diagnostics below.

```python
df_predictions = result.oot_predictions
```

Targets are binary 0/1. AUC/Gini expect higher scores for class 1; ranking scores
need not be calibrated probabilities. The model's `score` is a probability.
KS measures separation magnitude, not calibration or direction. Scalars are in
decimal units; Gini is `2 * AUC - 1`. Undefined metrics are NaN for single-class
or empty valid pairs (Spark grouped output may have no row for absent groups).

| Metric or utility | What it answers | Interpretation | Usage/example |
| --- | --- | --- | --- |
| `ks_ntile` | How separated are class distributions? | 0 to 1; larger means more separation; tile approximation. | [Spark KS](evaluation.md#spark-kolmogorov-smirnov-ks) |
| `auc_gini` | How well are positives ranked? | AUC 0.5 is chance ranking, 1 is perfect; Gini 0 and 1 respectively. | [AUC/Gini](evaluation.md#spark-roc-auc-and-gini) |
| `roc_auc_gini` | Same AUC/Gini calculation | Public alias of `auc_gini`, same signature/shape. | [Alias example](evaluation.md#public-alias-and-scalar-utility) |
| `curve_roc` | Tradeoff across thresholds | DataFrame of curve points; plot separately. | [ROC example](evaluation.md#spark-plot-a-roc-curve) |
| `risk_table` | Event rate across ordered score tiles | DataFrame of occupied tiles, ranges, volumes, and event rates. | [Risk table](evaluation.md#spark-risk-sorting-table) |

```python
from brainmodelkit.metrics.pyspark import auc_gini, ks_ntile

ks_ntile(
    df=df_predictions,  # Required: scored input rows (DataFrame | None). Default=None.
    group_columns="segment",  # Optional: columns defining reporting groups (str | Sequence[str] | None). Default=None.
    n_tiles=10,  # Optional: number of ordered score groups (int). Default=10.
).show()
auc_gini(
    df=df_predictions,  # Required: scored input rows (DataFrame). Signature default=None.
    n_tiles=10,  # Optional: number of ordered score groups (int). Default=10.
).show()
```

Spark's KS/AUC/ROC are tile approximations; `n_tiles`, ties, and partition ordering can change results. Grouped `auc_gini` collects distinct group keys and evaluates groups separately. For many groups prefer the native cube API below. Only ROC points need collecting for plotting.
See [metric input and undefined-case details](evaluation.md).

### Spark analyze segments

Overall performance can hide weaker segments. Start with a few meaningful,
adequately populated dimensions from `df_predictions`.

```python
from brainmodelkit.cube_analysis.pyspark import calculate_metrics, calculate_ntile

cube = calculate_metrics(
    df=df_predictions,  # Required: input rows for this operation (DataFrame). No default.
    group_columns=[
        "segment"
    ],  # Optional: columns defining reporting groups (str | Sequence[str] | None). Default=None.
)
tile_cube = calculate_ntile(
    df=df_predictions,  # Required: input rows for this operation (DataFrame). No default.
    group_columns=[
        "segment"
    ],  # Optional: columns defining reporting groups (str | Sequence[str] | None). Default=None.
    n_tiles=4,  # Optional: number of ordered score groups (int). Default=10.
)
cube.show()
tile_cube.show()
```

Metric rows contain `segment`, `KS`, `AUC`, `Gini`, `score`; `score` here is the
**source score column name**. `General` denotes the overall rollup. With more
dimensions, omitted dimensions also contain `General`; actual missing keys remain
missing. All `2 ** dimensions` grouping subsets are retained. Metric cubes expand rows
across scores and subsets before grouped aggregation; memory and work grow with
that product, so choose dimensions deliberately.
Risk cubes additionally report volumes/events per occupied tile; use these to
judge support. Small groups are noisy, single-class metrics are undefined, and
there is no automatic minimum-volume suppression. Real keys named `General` collide
visually with rollups. [Cube interpretation](evaluation.md#interpreting-segment-results)
includes an illustrative result and full output conventions.

### Spark calibration and score alignment

Starting from `df_predictions = result.oot_predictions`, apply illustrative fixed
calibration coefficients, then map the calibrated default probability to a
business score from 300 to 850. A lower default probability earns more points.

```python
from brainmodelkit.calibration.pyspark import LogisticCalibrator
from brainmodelkit.scoring.pyspark import ScoreAligner

calibrator = LogisticCalibrator(
    intercept=-0.2,  # Optional: intercept of the logistic calibration equation (float | None). Default=None.
    slope=1.1,  # Optional: multiplier applied to the transformed input in the calibration equation (float | None). Default=None.
)
aligner = ScoreAligner(
    score_min=300,  # Optional: lower endpoint of score scale (float). Default=0.0.
    score_max=850,  # Optional: upper endpoint of score scale (float). Default=1000.0.
)
calibrated = calibrator.transform(
    df=df_predictions,  # Required: input rows for this operation (DataFrame). No default.
    input_col="score",  # Optional: input score or probability column (str). Default='score'.
)
scored = aligner.transform(
    df=calibrated,  # Required: input rows for this operation (DataFrame). No default.
    input_col="calibrated_probability",  # Optional: input score or probability column (str). Default='score'.
)
scored.select("score", "calibrated_probability", "business_score").show(5)
```

To learn the coefficients, fit the calibrator on a separate labeled partition
held out from model training and tuning. The [runnable Spark example](../examples/probability_workflow_pyspark.py)
shows the split and compares calibration before and after fitting.

### Spark explain predictions

Use `ModelExplainer` to see how each selected feature contributes to an individual
account's unrounded business score. Pass the calibrator and aligner from the
preceding step and use training rows as the reference for the explanation.

```python
from brainmodelkit.explainability.pyspark import ModelExplainer

explainer = ModelExplainer(
    model=result,  # Required: fitted predictor, TrainingResult or ArtifactSpec. No default.
    df_reference=df_train.select(
        *feature_cols
    ),  # Required: representative reference rows with ordered input features (DataFrame). No default.
    feature_cols=feature_cols,  # Optional: unique predictor names in model input order (list[str] | None). Default=None.
    execution="local",  # Optional: spark explanation mode: distributed or bounded local evaluation (str). Default='distributed'.
    max_rows=3,  # Optional: maximum number of rows permitted for the bounded operation (int). Default=1000.
    key_cols=[
        "account_id",
        "reference_date",
    ],  # Required: identifier columns used for joining or grouping (list[str]). No default.
    calibrator=calibrator,  # Optional: optional fitted or manually specified LogisticCalibrator (LogisticCalibrator). Default=None.
    score_aligner=aligner,  # Optional: optional ScoreAligner defining the fixed display scale (ScoreAligner). Default=None.
    target="business_score",  # Optional: target (str). Default='raw'.
    method="permutation",  # Optional: method (str). Default='optimized'.
    max_background=20,  # Optional: maximum number of sampled reference rows (int). Default=100.
    max_evals=2 * len(feature_cols)
    + 1,  # Optional: evaluation budget for each explanation (int). Default=501.
)
explanation = explainer.explain(
    df=scored.limit(
        3
    ),  # Required: input rows for this operation (DataFrame). No default.
)
print(explanation.to_frame())
```

See the [explainability reference](probability-workflow.md) for optional
dependencies, supported models, and execution limits.

### Spark save, load, and score

The walkthrough used `save_model_to="none"`. To persist the frozen final recipe,
run that final fit with folder persistence enabled (or use `--save-dir` in the
[separate fixture-based runnable example](../examples/journey/README.md)). This does not choose new settings.

```python
saved_result = train_model(
    run_name="saved_final",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_development,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    model="logistic_regression",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    model_params=model_params,  # Optional: concrete estimator settings using backend-native names (dict). Default=None.
    save_model_to="folder",  # Optional: artifact destination (folder, mlflow or none) (Literal['folder', 'mlflow', 'none']). Default="folder".
    model_format="spark",  # Optional: folder serialization format (str | None). Default=None.
    output_dir="training_runs",  # Optional: parent directory for saved run artifacts (str). Default='training_runs'.
)
print(saved_result.output_dir, saved_result.model_uri)

from brainmodelkit.persistence import load_model
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array

loaded = load_model(
    path=saved_result.model_uri,  # Required: artifact or configuration location (str or Path). No default.
    format="spark",  # Optional: explicit serialization format. Use the format written by the saving operation (str). Default='pickle'.
    model_class=PipelineModel,  # Optional: native loader class (type). Default=None.
)
df_scoring = df_oot.drop("target")  # Schema demonstration; replace with future rows.
scored = loaded.transform(df_scoring).withColumn(
    "score", vector_to_array("probability")[1]
)
scored.select("account_id", "score").show()
```

Folder mode writes the model plus metadata, metrics, and feature-importance reports
in a unique run directory. Preserve the feature recipe, preprocessing policy, types,
and order; the persisted estimator does not reconstruct history or build features.
Spark pipelines contain feature assembly and accept raw named columns. Folder writes require a working Hadoop filesystem; see [Windows setup](setup.md#spark-on-windows).
MLflow uses its own model flavors; `none` writes no artifacts. Native LightGBM,
ONNX, and Spark loaders do not return the same object type or prediction interface.
See [persistence formats and loaders](training.md#model-formats),
[MLflow](training.md#mlflow), and [legacy migration](training.md#migration-and-compatibility).

After the Spark folder fit above, load the saved pipeline and explain one
observation locally. Install `brainmodelkit[pyspark,explainability]` on the
driver and workers for distributed mode. Run the standalone equivalent with
`python examples/probability_workflow_pyspark.py --execution local --save-model`
on a Spark installation with a working folder writer. Omit `--save-model` for
an in-memory fit.

```python
from pyspark.ml import PipelineModel
from brainmodelkit.persistence import ArtifactSpec
from brainmodelkit.pyspark import ModelExplainer, PredictionPipeline

artifact = ArtifactSpec(
    path=saved_result.model_uri,  # Required: artifact location (str | Path). No default.
    format="spark",  # Required: artifact serialization format (str). No default.
    model_class=PipelineModel,  # Optional: native loader class for the stored model (type | None). Default=None.
)
workflow = PredictionPipeline(
    model=artifact,  # Required: fitted predictor, TrainingResult or ArtifactSpec. No default.
    feature_cols=feature_cols,  # Optional: unique predictor names in model input order (list[str] | None). Default=None.
)
diagnostic = ModelExplainer(
    model=workflow,  # Required: fitted predictor, TrainingResult or ArtifactSpec. No default.
    df_reference=df_train,  # Required: representative reference rows with ordered input features (DataFrame). No default.
    feature_cols=feature_cols,  # Optional: unique predictor names in model input order (list[str] | None). Default=None.
    key_cols=[
        "account_id",
        "reference_date",
    ],  # Required: identifier columns used for joining or grouping (list[str]). No default.
    target="raw",  # Optional: target (str). Default='raw'.
    execution="local",  # Optional: spark explanation mode: distributed or bounded local evaluation (str). Default='distributed'.
    max_rows=1,  # Optional: maximum number of rows permitted for the bounded operation (int). Default=1000.
)
print(
    diagnostic.explain(
        df=df_oot.limit(
            1
        ),  # Required: input rows for this operation (DataFrame). No default.
    ).to_frame()
)
```

## pandas guide

### pandas install and diagnose

```bash
python -m pip install "brainmodelkit[pandas]"
```

Python **3.10+** is the packaging minimum. The pandas extra includes pandas >=2.0, NumPy, scikit-learn, and native LightGBM.
For unreleased checkout examples, use `python -m pip install -e ".[pandas]"`.

```python
import brainmodelkit as bmk

report = bmk.doctor(
    backend="pandas",  # Optional: environment to inspect: pandas or pyspark (str). Default=None.
    model="logistic_regression",  # Optional: algorithm name to diagnose (str). Requires backend. Default=None.
    save_model_to="none",  # Optional: artifact destination (folder, mlflow or none) (str). Default=None.
)
```

`READY` means inspected prerequisites are present; it does not certify an actual
fit, native library execution, credentials, or artifact writes. `PARTIAL` identifies
checks that could not be completed. See [Doctor and setup](setup.md#environment-doctor)
and the [tested compatibility matrix](release-readiness.md).
Add optional extras only for the capabilities you use, such as `optimization`, `mlflow`, `persistence`, or `boruta`; see [installation options](setup.md#installation).

### pandas prepare data

**Continuing the main workflow.** Load `simulated_credit.csv` exported in
[Spark prepare data](#spark-prepare-data), then generate bureau histories with the
pandas simulator. `simulate_credit_data` is currently Spark-only: generating the
CSV requires the Spark setup above; running this guide with an existing export
requires only the pandas backend. Both guides use the same credit rows, labels,
segments, numeric inputs, and April/May/June date splits.

```python
import pandas as pd
from brainmodelkit.pandas import simulate_bureau_history

df_spine = pd.read_csv(
    "simulated_credit.csv",
    dtype={"account_id": "string"},
    parse_dates=["reference_date"],
)
credit_feature_cols = [f"feature_{i:02d}" for i in range(1, 21)]
df_base = simulate_bureau_history(
    df_customers=df_spine[
        ["account_id"]
    ],  # Required: customers (pd.DataFrame). No default.
    entity_cols="account_id",  # Required: entity key or ordered composite key (str | Sequence[str]). No default.
    initial_date="2025-10-01",  # Required: inclusive beginning of the simulated history (str | date). No default.
    final_date="2026-06-30",  # Required: inclusive end of the simulated history (str | date). No default.
    seed=42,  # Optional: seed for the randomized operation (int). Default=42.
)
```

| Frame | Required here | Role |
| --- | --- | --- |
| `df_base` | `account_id`, `observation_date`, numeric `bureau_score` | Simulated historical source; no duplicate entity/date pairs. |
| `df_spine` | `account_id`, `reference_date`, binary `target`, `segment`, `feature_01` through `feature_20` | Simulated credit records; target 1 is default. Segment is company size and is used only for diagnostics. |

April is development training, May is validation, and June is final OOT.
The credit inputs have simulated class-conditional signal; bureau histories are
independent of the label. These chronological partitions are a workflow demo,
not a performance benchmark. With real data, use labels observable for each
training period and values available by the reference date.
See [history simulation options](standalone-examples.md#pandas-history-simulation).

### pandas features

#### pandas build features

Building creates explanatory variables; selection later chooses which enter a
model. Every reference row uses matching entity keys and its own reference date.

```python
from brainmodelkit.pandas import build_features

enriched = build_features(
    df_base=df_base,  # Required: dated measurement history (pd.DataFrame). No default.
    df_spine=df_spine,  # Required: entities and reference dates to enrich (pd.DataFrame). No default.
    key_cols=[
        "account_id"
    ],  # Required: entity identifier column names (str | Sequence[str]). No default.
    value_cols=[
        "bureau_score"
    ],  # Required: numeric measurement names, including any requested computed columns (str | Sequence[str]). No default.
    reference_date_col="reference_date",  # Optional: reference date column on the spine (str). Default='dt_ref'.
    windows=[
        1,
        3,
        6,
    ],  # Optional: positive lookback lengths in the configured period unit (Sequence[int]). Default=(3, 6, 9).
    lags=[
        1,
        2,
        3,
    ],  # Optional: positive offsets at which to look up earlier observations (Sequence[int]). Default=(1, 2, 8).
    period_unit="months",  # Optional: unit used to interpret windows and lags (str). Default='months'.
    aggregations=[
        "mean",
        "median",
        "min",
        "max",
        "std",
        "sum",
        "count",
    ],  # Optional: window summaries: mean, median, max, min, std, sum or count (Sequence[str]). Default=('mean', 'median', 'max', 'min', 'std', 'sum', 'count').
)
history_feature_cols = [c for c in enriched.columns if c not in df_spine.columns]
candidate_feature_cols = credit_feature_cols + history_feature_cols
```

For explicit row-level arithmetic, use `create_cols` with nested operation
dictionaries; see the [runnable composite-key example](../examples/temporal/custom_columns.py)
and [parameter reference](temporal.md#custom-row-level-arithmetic).
Defaults `create_cols=None, nullable=True` preserve temporal values. Set
`nullable=False` to zero-fill existing numerical observations before calculations,
without creating absent periods. Generated feature names now use single
underscores; update downstream feature lists (see [migration](temporal.md#migration)).

Enable comparisons with each variable's own history using the same inputs:

```python
feature_options = dict(
    key_cols=["account_id"],
    reference_date_col="reference_date",
    windows=[1, 3, 6],
    lags=[1, 2, 3],
    period_unit="months",
    aggregations=["mean", "median", "min", "max", "std", "sum", "count"],
)
enriched = build_features(
    df_base=df_base,  # Required: dated measurement history (pd.DataFrame). No default.
    df_spine=df_spine,  # Required: entities and reference dates to enrich (pd.DataFrame). No default.
    value_cols=[
        "bureau_score"
    ],  # Required: numeric measurement names, including any requested computed columns (str | Sequence[str]). No default.
    relative_historico=True,  # Optional: include derived differences, ratios and other relationship features (bool). Default=False.
    **feature_options,
)
history_feature_cols = [c for c in enriched.columns if c not in df_spine.columns]
candidate_feature_cols = credit_feature_cols + history_feature_cols
```

Define explicit ratios and enable historical comparisons on balances and limits
from the simulated history. For ratios alone, set `relative_historico=False`.

```python
df_base = df_base.assign(
    used_balance=df_base["bureau_score"] * 0.2,
    credit_limit=100.0 + pd.to_datetime(df_base["observation_date"]).dt.month * 20.0,
)
enriched = build_features(
    df_base=df_base,  # Required: dated measurement history (pd.DataFrame). No default.
    df_spine=df_spine,  # Required: entities and reference dates to enrich (pd.DataFrame). No default.
    value_cols=[
        "used_balance",
        "credit_limit",
        "used_balance_over_credit_limit",
    ],  # Required: numeric measurement names, including any requested computed columns (str | Sequence[str]). No default.
    create_cols={
        "used_balance_over_credit_limit": {
            "op": "divide",
            "args": [{"col": "used_balance"}, {"col": "credit_limit"}],
        }
    },  # Optional: create cols (dict | None). Default=None.
    relative_historico=True,  # Optional: include derived differences, ratios and other relationship features (bool). Default=False.
    **feature_options,
)
history_feature_cols = [c for c in enriched.columns if c not in df_spine.columns]
candidate_feature_cols = credit_feature_cols + history_feature_cols
```

Continue with the last `enriched` result, or choose either earlier variant.
Both backends share the [parameter defaults](#build-feature-parameters),
[formulas, naming, temporal rules, and null handling](temporal.md#optional-relationship-families).

Missing lookups/statistics are null; empty windows have count zero, including a
null sum. This recipe uses fixed zero filling as an explicit demonstration policy;
it learns no statistics from validation or OOT. In production, fit any learned
imputer/encoder on training data only and inside folds for CV. Keys, dates, target,
segment, status, and industry section never enter `candidate_feature_cols`.
The inputs combine the simulator's numeric credit columns with all enabled temporal features.

```python
enriched[candidate_feature_cols] = enriched[candidate_feature_cols].fillna(0)
ref = pd.to_datetime(enriched.reference_date)
df_train = enriched.loc[ref < "2026-05-01"].copy()
df_validation = enriched.loc[(ref >= "2026-05-01") & (ref < "2026-06-01")].copy()
df_oot = enriched.loc[ref >= "2026-06-01"].copy()
```

Pandas sorts history once, uses binary-search boundaries, and caches distinct entity/reference results. Window reductions and memory still grow with requested features and history.
The [full feature catalog](temporal.md#temporal-semantics) covers naming,
all aggregations, optional relationships, staleness, boundaries, and validation.

Run the [complete relationship example](../examples/temporal/feature_relationships.py)
against the simulated credit export:

```bash
python examples/temporal/feature_relationships.py simulated_credit.csv
```

#### pandas feature selection

See [feature selection examples](feature_selection/examples.md) for all 17 selectors in pandas and PySpark, with links to how each method works. For Stability Selection (VDI / Feature PSI), pass development validation data as `df_oot` and reserve the final holdout for evaluation.

Fit selectors on development training rows only, then carry their ordered output
into training. This minimal filter removes constants; it is not supervised ranking.

```python
from brainmodelkit.feature_selection.pandas import variance_filter

selection = variance_filter(
    df=df_train,  # Required: input rows for this operation (pd.DataFrame). No default.
    feature_cols=candidate_feature_cols,  # Optional: unique predictor names in model input order (Sequence[str] | None). Default=None.
)
selected_feature_cols = selection.selected_features
if not selected_feature_cols:
    raise ValueError("No features survived; inspect selection.feature_table")
```

Start with unusable inputs, examine redundancy/univariate signal when appropriate,
then consider model-based and expensive iterative methods. Do not run every method
by default.

Cost tiers are qualitative estimates. Runtime depends on row count, feature count,
cardinality, model choice, iterations, repeats, CV folds, and execution resources.
Here p is the number of input features. A full feature-pair matrix uses O(p^2)
memory, which can limit a Spark driver independently of runtime.

| Method | Purpose | Relative cost | Main cost driver | When to use | Guide |
| --- | --- | --- | --- | --- | --- |
| `completeness` | Availability | Low | Non-null scans; optional grouped aggregates | Missing-input screening | [Details](feature_selection/completeness.md) |
| `variance_filter` | Remove constants | Low | Column moments | Before fitting | [Details](feature_selection/variance_filter.md) |
| `cardinality` | Distinct values | Low to moderate | Exact per-column distinct sets | Before encoding | [Details](feature_selection/cardinality.md) |
| `anova` | Class-mean signal | Low to moderate | Class-wise sums and variances | Numeric screening | [Details](feature_selection/anova.md) |
| `chi_square` | Count/category association | Low to moderate | Count-by-class summaries | Nonnegative counts or indicators | [Details](feature_selection/chi_square.md) |
| `information_value` | Binary distribution separation | Moderate | Binning and class counts | Inspect WoE bins | [Details](feature_selection/information_value.md) |
| Stability Selection (VDI / Feature PSI) (`distribution_stability`) | Population shift per feature | Moderate | Reference quantiles, two bin-count distributions, optional group counts | Screen unlabeled development populations | [Method](feature_selection/distribution_stability.md) |
| `mutual_information` | Nonlinear univariate signal | Moderate | Nearest-neighbor estimation for continuous data | Nonlinear screening | [Details](feature_selection/mutual_information.md) |
| `correlation_filter` | Reduce redundancy | Moderate to high | Local O(p^2) correlation matrix; ranking for Spearman | After quality checks | [Details](feature_selection/correlation_filter.md) |
| `l1_selection` | Sparse linear subset | Moderate to high | Iterative penalized logistic fit | Compact linear models | [Details](feature_selection/l1_selection.md) |
| `feature_importance_selection` | Model-based ranking | Moderate to high | One estimator fit | Capture model-specific signal | [Details](feature_selection/feature_importance_selection.md) |
| `permutation_importance_selection` | Held-out reliance | High | Shuffle one local column and rescore per feature and repeat | Validate model reliance | [Details](feature_selection/permutation_importance_selection.md) |
| `rfe` | Recursive elimination | High | Fits per elimination step; reports | Conditional importance | [Details](feature_selection/rfe.md) |
| Stability Selection (Bootstrap) (`stability_selection`) | Selection repeatability | High to very high | Model fits on class-stratified bootstrap samples, per group when grouped | Check robustness | [Details](feature_selection/stability_selection.md) |
| `rfecv` | Choose subset size | Very high | Full-data elimination, CV fits per subset, then one refit on the chosen subset | Budgeted subset search | [Details](feature_selection/rfecv.md) |
| `sequential_selection` | Greedy subset search | Very high | Local CV fits for candidate subsets, then a final fit | Small candidate pools | [Details](feature_selection/sequential_selection.md) |
| `boruta` | All-relevant selection | Very high | Forests on real + shadow columns | All-relevant hypothesis testing | [Details](feature_selection/boruta.md) |

Pandas works in memory. MI uses sklearn estimation; chi-square expects integer counts/indicators; L1 uses `C`. These differ from Spark binning, categorical tests, and `reg_param`.
See [cost evidence and backend differences](selection-costs.md) and
[selection contracts](feature_selection.md) for target requirements and diagnostics.

<a id="pandas-validate-and-optimize"></a>

### pandas optimize hyperparameters

#### Example 1. Traditional hyperparameter optimization

Use the prepared pandas DataFrames `df_train` (training) and `df_validation` (development validation). Both need numeric `feature_01` and `feature_02` columns and both classes of the binary `target`.

Use the April training and May validation frames from the [pandas preparation](#pandas-prepare-data) and feature steps. Install `brainmodelkit[pandas,optimization]`.

Maximize validation AUC with logistic regression. Pass development validation as `df_oot` and keep the separate final OOT untouched. Choose `objective_metric="auc_cv"` to select by mean held-out CV AUC instead. Use `direction="minimize"` when smaller values are preferable.

```python
from brainmodelkit.optimization.pandas import optimize

feature_cols = ["feature_01", "feature_02"]
search_space = {"C": [0.1, 10.0]}  # sklearn inverse regularization strength.
tuning = optimize(
    df_train=df_train,  # Required: labeled rows used for fitting (pd.DataFrame). No default.
    df_oot=df_validation,  # Required: validation rows used to compare trials (pd.DataFrame). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (Sequence[str]). No default.
    model="logistic_regression",  # Required: estimator or supported algorithm (str or estimator). No default.
    search_space=search_space,  # Required: estimator parameter names mapped to search specifications (dict[str, Any]). No default.
    objective_metric="auc_oot",  # Optional: objective metric (str). Default='ks'.
    direction="maximize",  # Optional: maximize or minimize the objective (str). Default='maximize'.
    n_trials=20,  # Optional: number of optimization trials (int). Default=50.
    cv=3,  # Optional: number of validation folds (int). Default=5.
    save_trials_path="optimization_trials.csv",  # Optional: save trials path (str | None). Default=None.
)
best_params = tuning.best_params
row = tuning.selected_record
print(best_params, row["objective_metric"], row["objective_value"])
# print(tuning.trials)  # Optional trial table.
```

[Parameters and defaults](optimization.md#parameters) | [Accepted metrics](optimization.md#metrics-selection-and-migration) | [Models and hyperparameters](optimization.md#estimator-compatibility) | [Search spaces](optimization.md#search-spaces) | [Constrained examples](optimization.md#optional-constraint)

#### Example 2. Feasibility-first constrained optimization

Use the prepared pandas DataFrames `df_train` (training) and `df_validation` (development validation). Both need numeric `feature_01` and `feature_02` columns and both classes of the binary `target`.

Require an absolute training-validation KS gap of at most five percentage points, then maximize validation KS among feasible candidates. Infeasible candidates rank by smallest violation. If all miss, the optimizer warns and returns the closest completed candidate, breaking ties by objective and then earliest trial. Sampling can still explore infeasible candidates, and individual trials can perform worse.

```python
from brainmodelkit.optimization.pandas import optimize

feature_cols = ["feature_01", "feature_02"]
search_space = {"C": [0.1, 10.0]}  # sklearn inverse regularization strength.
constrained = optimize(
    df_train=df_train,  # Required: labeled rows used for fitting (pd.DataFrame). No default.
    df_oot=df_validation,  # Required: validation rows used to compare trials (pd.DataFrame). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (Sequence[str]). No default.
    model="logistic_regression",  # Required: estimator or supported algorithm (str or estimator). No default.
    search_space=search_space,  # Required: estimator parameter names mapped to search specifications (dict[str, Any]). No default.
    objective_metric="ks_oot",  # Optional: objective metric (str). Default='ks'.
    direction="maximize",  # Optional: maximize or minimize the objective (str). Default='maximize'.
    target_metric="abs_shift_ks_train_oot",  # Optional: metric constrained during trial selection (str | None). Default=None.
    target_limit=0.05,  # Optional: constraint threshold in decimal units (float | None). Default=None.
    target_operator="<=",  # Optional: inclusive constraint comparison (<= or >=) (str | None). Default=None.
    n_trials=20,  # Optional: number of optimization trials (int). Default=50.
    cv=3,  # Optional: number of validation folds (int). Default=5.
)
row = constrained.selected_record
if constrained.constraint_satisfied:
    print("Target met")
else:
    print("Warning: target missed. Showing the least-violating fallback.")
print(
    row["constraint_metric"],
    row["constraint_operator"],
    row["constraint_limit"],
    "observed",
    row["constraint_observed"],
    "violation",
    row["constraint_violation"],
)
print(row["objective_metric"], row["objective_value"], constrained.best_params)
print(constrained.best_model)
```

For the inverse configuration, use `target_metric="ks_oot"`, `target_operator=">="` and `target_limit=0.50`. Set `objective_metric="abs_shift_ks_train_oot"` and `direction="minimize"` to select the smallest gap among candidates meeting the validation KS floor.

[Parameters and defaults](optimization.md#parameters) | [Accepted metrics](optimization.md#metrics-selection-and-migration) | [Models and hyperparameters](optimization.md#estimator-compatibility) | [Search spaces](optimization.md#search-spaces)

The optimizer also computes stratified CV diagnostics on April; these are not
forward temporal validation. These two features are fixed before looking at any fold. Learned preprocessing and supervised selection must be fitted
inside folds for unbiased CV; the optimizer has no fold callbacks.
See [validation alternatives](journey-validation.md#pandas-api-alternatives).

### pandas train

Run [pandas data preparation](#pandas-prepare-data) and [feature construction](#pandas-build-features) through the April, May and June split. This defines df_train, df_validation and df_oot. Each must contain the numeric predictors below and a non-null integer `target` encoded as 0 or 1. Include both classes in training and evaluation for defined KS and AUC. Handle missing predictor values before fitting logistic regression. Reserve the June frame for final evaluation. Choose one of the following training paths.

#### Manually specified hyperparameters

This path requires only the prepared data and the training module. Omit `model_params` or pass `None` to use the classifier's settings without overrides.

```python
from brainmodelkit.training.pandas import train_model

feature_cols = ["feature_01", "feature_02"]  # list[str], in prediction order.
model_params = {  # dict[str, object] of concrete estimator settings.
    "C": 1.0,  # Positive inverse regularization strength.
    "max_iter": 100,  # Maximum solver iterations.
}
df_development = pd.concat([df_train, df_validation], ignore_index=True)
result = train_model(
    run_name="final",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_development,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    model="logistic_regression",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    model_params=model_params,  # Optional: concrete estimator settings using backend-native names (dict). Default=None.
    save_model_to="none",  # Optional: artifact destination (folder, mlflow or none) (Literal['folder', 'mlflow', 'none']). Default="folder".
)
print(result.metrics)
print(result.oot_predictions[["target", "score"]].head())
```

#### Hyperparameters selected by optimization

Run the traditional `optimize()` example above on April training and May validation first. Its `OptimizationResult`, named `tuning`, holds `best_params` as a `dict[str, Any]` mapping estimator parameter names to the selected values. Optimization evaluates the supplied predictors and does not select columns. Refit on April and May together after fixing the configuration.

```python
from brainmodelkit.training.pandas import train_model

feature_cols = ["feature_01", "feature_02"]  # Same ordered list used in optimize().
model_params = tuning.best_params.copy()
# Optional manual override before fitting: model_params["C"] = 2.0
df_development = pd.concat([df_train, df_validation], ignore_index=True)
result = train_model(
    run_name="final",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_development,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    model="logistic_regression",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    model_params=model_params,  # Optional: concrete estimator settings using backend-native names (dict). Default=None.
    save_model_to="none",  # Optional: artifact destination (folder, mlflow or none) (Literal['folder', 'mlflow', 'none']). Default="folder".
)
print(result.metrics)
print(result.oot_predictions[["target", "score"]].head())
```

`TrainingResult` contains the fitted model, metrics, feature importance,
`oot_predictions`, optional `scoring_predictions`, and persistence metadata.
Use the [full training contract](training.md#training-parameter-reference)
for all parameters and [output fields](training.md#training-outputs).

| Model | Public identifier | Dependency/backend | Key notes | Example settings in `model_params` |
| --- | --- | --- | --- | --- |
| Logistic regression | `logistic_regression` | scikit-learn | Linear probability classifier | `{"C": 1.0, "max_iter": 1000}` |
| Random forest | `random_forest` | scikit-learn | Tree ensemble | `{"n_estimators": 50, "max_depth": 5}` |
| Gradient boosting | `gradient_boosting` | scikit-learn | Boosted trees | `{"n_estimators": 50}` |
| LightGBM | `lightgbm` | Native LightGBM in pandas extra | sklearn-compatible wrapper | `{"n_estimators": 50, "learning_rate": 0.05}` |
| Custom classifier/pipeline | Estimator object | Cloneable sklearn API | Must implement `predict_proba` | Estimator or pipeline parameter names |

For a decision tree, pass `sklearn.tree.DecisionTreeClassifier(...)` as `model`;
`train_model` does **not** accept the string `"decision_tree"`, although pandas
selection/CV factories do. [Standalone training examples](training.md#pandas-training-example)
show fitting and prediction. Scale-sensitive models need appropriately fitted
preprocessing; passing an sklearn Pipeline keeps learned preprocessing in its fit.

### pandas evaluate metrics

Use the frozen model's June OOT predictions for the diagnostics below.

```python
df_predictions = result.oot_predictions
```

Targets are binary 0/1. AUC/Gini expect higher scores for class 1; ranking scores
need not be calibrated probabilities. The model's `score` is a probability.
KS measures separation magnitude, not calibration or direction. Scalars are in
decimal units; Gini is `2 * AUC - 1`. Undefined metrics are NaN for single-class
or empty valid pairs (Spark grouped output may have no row for absent groups).

| Metric or utility | What it answers | Interpretation | Usage/example |
| --- | --- | --- | --- |
| `ks` | How separated are class distributions? | 0 to 1; larger means more separation; exact score thresholds. | [pandas KS](evaluation.md#pandas-kolmogorov-smirnov-ks) |
| `auc_gini` | How well are positives ranked? | AUC 0.5 is chance ranking, 1 is perfect; Gini 0 and 1 respectively. | [AUC/Gini](evaluation.md#pandas-roc-auc-and-gini) |
| `roc_auc_gini` | Same AUC/Gini calculation | Public alias of `auc_gini`, same signature/shape. | [Alias example](evaluation.md#public-alias-and-scalar-utility) |
| `curve_roc` | Tradeoff across thresholds | DataFrame of curve points; plot separately. | [ROC example](evaluation.md#pandas-plot-a-roc-curve) |
| `risk_table` | Event rate across ordered score tiles | DataFrame of occupied tiles, ranges, volumes, and event rates. | [Risk table](evaluation.md#pandas-risk-sorting-table) |
| `calculate_ks` | Scalar KS from two Series | Float; no grouping wrapper. | [Scalar example](evaluation.md#public-alias-and-scalar-utility) |

```python
from brainmodelkit.metrics.pandas import auc_gini, ks

print(
    ks(
        df=df_predictions,  # Required: scored input rows (pd.DataFrame | None). Default=None.
        group_columns="segment",  # Optional: columns defining reporting groups (str | Sequence[str] | None). Default=None.
    )
)
print(
    auc_gini(
        df=df_predictions,  # Required: scored input rows (pd.DataFrame). Signature default=None.
    )
)
```

Pandas computes exact KS and sklearn ROC AUC/ROC. KS/AUC wrappers support grouping; filter the input for segment-specific ROC/risk tables. Tied score behavior differs from Spark tiling.
See [metric input and undefined-case details](evaluation.md).

### pandas analyze segments

Overall performance can hide weaker segments. Start with a few meaningful,
adequately populated dimensions from `df_predictions`.

```python
from brainmodelkit.cube_analysis.pandas import calculate_metrics, calculate_ntile

cube = calculate_metrics(
    df=df_predictions,  # Required: input rows for this operation (pd.DataFrame). No default.
    group_columns=[
        "segment"
    ],  # Optional: columns defining reporting groups (str | Sequence[str] | None). Default=None.
)
tile_cube = calculate_ntile(
    df=df_predictions,  # Required: input rows for this operation (pd.DataFrame). No default.
    group_columns=[
        "segment"
    ],  # Optional: columns defining reporting groups (str | Sequence[str] | None). Default=None.
    n_tiles=4,  # Optional: number of ordered score groups (int). Default=10.
)
print(cube)
print(tile_cube)
```

Metric rows contain `segment`, `KS`, `AUC`, `Gini`, `score`; `score` here is the
**source score column name**. `General` denotes the overall rollup. With more
dimensions, omitted dimensions also contain `General`; actual missing keys remain
missing. All `2 ** dimensions` grouping subsets are retained. Metric cubes expand rows
across scores and subsets before grouped aggregation; memory and work grow with
that product, so choose dimensions deliberately.
Risk cubes additionally report volumes/events per occupied tile; use these to
judge support. Small groups are noisy, single-class metrics are undefined, and
there is no automatic minimum-volume suppression. Real keys named `General` collide
visually with rollups. [Cube interpretation](evaluation.md#interpreting-segment-results)
includes an illustrative result and full output conventions.

### pandas calibration and score alignment

Starting from `df_predictions = result.oot_predictions`, apply illustrative fixed
calibration coefficients, then map the calibrated default probability to a
business score from 300 to 850. A lower default probability earns more points.

```python
from brainmodelkit.calibration.pandas import LogisticCalibrator
from brainmodelkit.scoring.pandas import ScoreAligner

calibrator = LogisticCalibrator(
    intercept=-0.2,  # Optional: intercept of the logistic calibration equation (float | None). Default=None.
    slope=1.1,  # Optional: multiplier applied to the transformed input in the calibration equation (float | None). Default=None.
)
aligner = ScoreAligner(
    score_min=300,  # Optional: lower endpoint of score scale (float). Default=0.0.
    score_max=850,  # Optional: upper endpoint of score scale (float). Default=1000.0.
)
calibrated = calibrator.transform(
    df=df_predictions,  # Required: input rows for this operation (pd.DataFrame). No default.
    input_col="score",  # Optional: input score or probability column (str). Default='score'.
)
scored = aligner.transform(
    df=calibrated,  # Required: input rows for this operation (pd.DataFrame). No default.
    input_col="calibrated_probability",  # Optional: input score or probability column (str). Default='score'.
)
print(scored[["score", "calibrated_probability", "business_score"]].head())
```

To learn the coefficients, fit the calibrator on a separate labeled partition
held out from model training and tuning. The [runnable pandas example](../examples/probability_workflow_pandas.py)
shows the split and compares calibration before and after fitting.

### pandas explain predictions

Use `ModelExplainer` to see how each selected feature contributes to an individual
account's unrounded business score. Pass the calibrator and aligner from the
preceding step and use training rows as the reference for the explanation.

```python
from brainmodelkit.explainability.pandas import ModelExplainer

explainer = ModelExplainer(
    model=result,  # Required: fitted predictor, TrainingResult or ArtifactSpec. No default.
    df_reference=df_train[feature_cols].head(
        20
    ),  # Required: background (pd.DataFrame). No default.
    feature_cols=feature_cols,  # Optional: unique predictor names in model input order (list[str] | None). Default=None.
    key_cols=[
        "account_id",
        "reference_date",
    ],  # Optional: entity identifier column names (list[str] | None). Default=None.
    calibrator=calibrator,  # Optional: optional fitted or manually specified LogisticCalibrator (LogisticCalibrator). Default=None.
    score_aligner=aligner,  # Optional: optional ScoreAligner defining the fixed display scale (ScoreAligner). Default=None.
    target="business_score",  # Optional: target (str). Default='raw'.
    method="permutation",  # Optional: method (str). Default='optimized'.
    max_background=20,  # Optional: maximum number of sampled reference rows (int). Default=100.
    max_evals=2 * len(feature_cols)
    + 1,  # Optional: evaluation budget for permutation explanations (int). Default=501.
)
explanation = explainer.explain(
    df=scored.head(
        3
    ),  # Required: input rows for this operation (pd.DataFrame). No default.
)
print(explanation.to_frame().to_string(index=False))
```

See the [explainability reference](probability-workflow.md) for optional
dependencies, supported models, and execution limits.

### pandas save, load, and score

The walkthrough used `save_model_to="none"`. To persist the frozen final recipe,
run that final fit with folder persistence enabled (or use `--save-dir` in the
[separate fixture-based runnable example](../examples/journey/README.md)). This does not choose new settings.

```python
saved_result = train_model(
    run_name="saved_final",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_development,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    model="logistic_regression",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    model_params=model_params,  # Optional: concrete estimator settings using backend-native names (dict). Default=None.
    save_model_to="folder",  # Optional: artifact destination (folder, mlflow or none) (Literal['folder', 'mlflow', 'none']). Default="folder".
    model_format="pickle",  # Optional: folder serialization format (str | None). Default=None.
    output_dir="training_runs",  # Optional: parent directory for saved run artifacts (str). Default='training_runs'.
)
print(saved_result.output_dir, saved_result.model_uri)

from brainmodelkit.persistence import load_model

loaded = load_model(
    path=saved_result.model_uri,  # Required: artifact or configuration location (str or Path). No default.
    format="pickle",  # Optional: explicit serialization format. Use the format written by the saving operation (str). Default='pickle'.
)
df_scoring = df_oot.drop(
    columns="target"
)  # Replace with future rows of the same schema.
positive = list(loaded.classes_).index(1)
df_scoring["score"] = loaded.predict_proba(df_scoring[feature_cols])[:, positive]
print(df_scoring[["account_id", "score"]])
```

Folder mode writes the model plus metadata, metrics, and feature-importance reports
in a unique run directory. Preserve the feature recipe, preprocessing policy, types,
and order; the persisted estimator does not reconstruct history or build features.
Pickle loads a sklearn-style estimator; only load trusted artifacts and keep the exact `feature_cols` order.
MLflow uses its own model flavors; `none` writes no artifacts. Native LightGBM,
ONNX, and Spark loaders do not return the same object type or prediction interface.
See [persistence formats and loaders](training.md#model-formats),
[MLflow](training.md#mlflow), and [legacy migration](training.md#migration-and-compatibility).
