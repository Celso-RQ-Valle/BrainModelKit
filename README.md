# BrainModelKit

BrainModelKit builds numeric time-series features, selects model inputs, trains
binary classifiers, and evaluates overall and segment performance. Choose the
backend that matches your DataFrames; the base install has no runtime dependencies.

After training, use `LogisticCalibrator` for event-probability calibration,
`ScoreAligner` for fixed bounded business scores, and `ModelExplainer` for
individual feature contributions. Both pandas and PySpark APIs are available.
See [calibration, scores, and explanations](docs/probability-workflow.md) for
formulas, supported models, execution limits, and runnable
[pandas](examples/probability_workflow_pandas.py) and
[Spark](examples/probability_workflow_pyspark.py) examples. The existing `score`
column remains a model probability; business scores use a separate column.

> [!WARNING]
> The public API is not stable yet. BrainModelKit is under active development
> and remains experimental, including its Spark integrations.

| Choose | Data and execution | Start here |
| --- | --- | --- |
| Spark | Spark DataFrames and native distributed operations; individual algorithms have driver/worker limits. | [Spark guide](#spark-guide) |
| pandas | In-memory pandas DataFrames and scikit-learn-compatible models. | [pandas guide](#pandas-guide) |

The journey is **install -> diagnose -> prepare -> build -> select -> validate/tune ->
train -> evaluate -> analyze segments -> save/load/score**. Each chapter
follows this order. Its snippets continue one workflow unless marked as an
alternative. [Complete runnable examples](examples/journey/README.md) include
imports, missing-value handling, and assertions using a separate small fixture.
Each backend workflow uses the project's credit and bureau-history simulators,
also demonstrated in [the credit notebook](notebooks/simulate_credit_data.ipynb).

See the [public parameter and return reference](docs/api-inputs.md) for argument types, defaults, and backend-specific inputs.

### Try a first model

From this checkout, install the pandas backend with
`python -m pip install -e ".[pandas]"`. The two small
tables below represent earlier training rows and later evaluation rows. Replace
them with your own pandas DataFrames containing the same named predictors and
a binary target. This example uses finite numeric predictors and both target
classes in each period.

```python
import pandas as pd
from brainmodelkit.training.pandas import train_model

df_train = pd.DataFrame({"balance": [1.0, 2.0, 3.0, 4.0], "target": [0, 1, 0, 1]})
df_oot = pd.DataFrame({"balance": [1.5, 3.5], "target": [0, 1]})
feature_cols = ["balance"]  # list[str], in the order used for fitting and scoring.
result = train_model(
    run_name="first_model",  # Required (str): training run identifier.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=feature_cols,  # Required (list[str]): ordered predictors.
    df_train=df_train,  # Required (DataFrame): training population.
    df_oot=df_oot,  # Required (DataFrame): independent OOT population.
    save_model_to="none",  # Optional (str): folder, mlflow or none. Default="folder".
)
print(result.metrics)  # Dictionary with oot_ks, oot_auc and oot_gini.
print(result.oot_predictions[["balance", "target", "score"]])  # score = P(target=1)
```

Training defaults to logistic regression. The [pandas training examples](#pandas-train)
and [Spark training examples](#spark-train) show how to
choose estimator settings directly or tune them on a separate validation period.

## Contents

- [Try a first model](#try-a-first-model)
- [Spark guide](#spark-guide)
  - [Install and diagnose](#spark-install-and-diagnose)
  - [Prepare data](#spark-prepare-data)
  - [Build features](#spark-build-features)
  - [Feature selection](#spark-feature-selection)
  - [Cross-validation](#spark-cross-validation)
  - [Optimize hyperparameters](#spark-optimize-hyperparameters)
  - [Train](#spark-train)
  - [Evaluate metrics](#spark-evaluate-metrics)
  - [Analyze segments](#spark-analyze-segments)
  - [Calibration and score alignment](#spark-calibration-and-score-alignment)
  - [Explain predictions](#spark-explain-predictions)
  - [Save, load, and score](#spark-save-load-and-score)
- [pandas guide](#pandas-guide)
  - [Install and diagnose](#pandas-install-and-diagnose)
  - [Prepare data](#pandas-prepare-data)
  - [Build features](#pandas-build-features)
  - [Feature selection](#pandas-feature-selection)
  - [Cross-validation](#pandas-cross-validation)
  - [Optimize hyperparameters](#pandas-optimize-hyperparameters)
  - [Train](#pandas-train)
  - [Evaluate metrics](#pandas-evaluate-metrics)
  - [Analyze segments](#pandas-analyze-segments)
  - [Calibration and score alignment](#pandas-calibration-and-score-alignment)
  - [Explain predictions](#pandas-explain-predictions)
  - [Save, load, and score](#pandas-save-load-and-score)
- [Advanced model usage and integrations](#advanced-model-usage-and-integrations)
  - [Use a fitted or saved model](#use-a-fitted-or-saved-model)
  - [Local model workflow](#local-model-workflow)
  - [Native models, callables and optional MLflow](#native-models-callables-and-optional-mlflow)
  - [Model support](#model-support)
  - [Execution environments](#execution-environments)
- [Custom feature quickstart](#custom-feature-quickstart)
- [External dataframe validation](#external-dataframe-validation)
- [Reference and troubleshooting](#reference-and-troubleshooting)
- [Project information](#project-information)

<a id="modeling-workflows"></a>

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
    backend="pyspark",  # Optional (str): pandas or pyspark. Default=None.
    model="logistic_regression",  # Optional (str): classifier. Default=None.
    save_model_to="none",  # Optional (str): folder, mlflow or none. Default=None.
)
```

`READY` means inspected prerequisites are present; it does not certify an actual
fit, native library execution, credentials, or artifact writes. `PARTIAL` identifies
checks that could not be completed. See [Doctor and setup](docs/setup.md#environment-doctor)
and the [tested compatibility matrix](docs/release-readiness.md).
Keep managed Spark versions; see [managed installs and SynapseML setup](docs/setup.md#installation). LightGBM execution choices are explained under training below.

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
    spark_session=spark,  # Optional (SparkSession): session for generating rows. Default=None.
    row_count=1200,  # Optional (int): number of synthetic rows. Default=10000.
    feature_count=20,  # Optional (int): number of synthetic predictors. Default=20.
    max_days=90,  # Optional (int): maximum reference-date offset in days. Default=30.
    seed=42,  # Optional (int): random seed. Default=42.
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
    ),  # Required (DataFrame): customer population.
    entity_cols="account_id",  # Required (str): entity identifiers.
    initial_date="2025-10-01",  # Required (str): inclusive beginning of the simulated history.
    final_date="2026-06-30",  # Required (str): inclusive end of the simulated history.
    seed=42,  # Optional (int): random seed. Default=42.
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
See the [credit simulation](docs/standalone-examples.md#spark-credit-simulation)
and [history simulation](docs/standalone-examples.md#spark-history-simulation) options.

### Spark features

#### Spark build features

Building creates explanatory variables; selection later chooses which enter a
model. Every reference row uses matching entity keys and its own reference date.

```python
from brainmodelkit.pyspark import build_features

enriched = build_features(
    df_base=df_base,  # Required (DataFrame): dated measurements.
    df_spine=df_spine,  # Required (DataFrame): entities and reference dates.
    key_cols=["account_id"],  # Required (list[str]): identifier columns.
    value_cols=["bureau_score"],  # Required (list[str]): measurements to summarize.
    reference_date_col="reference_date",  # Optional (str): as-of date column. Default="dt_ref".
    windows=[1, 3, 6],  # Optional (list[int]): lookback lengths. Default=(3, 6, 9).
    lags=[
        1,
        2,
        3,
    ],  # Optional (list[int]): historical lookup offsets. Default=(1, 2, 8).
    period_unit="months",  # Optional (str): unit for windows and lags. Default="months".
    aggregations=[
        "mean",
        "median",
        "min",
        "max",
        "std",
        "sum",
        "count",
    ],  # Optional (list[str]): window statistics. Default=('mean', 'median', 'max', 'min', 'std', 'sum', 'count').
)
history_feature_cols = [c for c in enriched.columns if c not in df_spine.columns]
candidate_feature_cols = credit_feature_cols + history_feature_cols
```

For explicit row-level arithmetic, use `create_cols` with nested operation
dictionaries; see the [runnable composite-key example](examples/temporal/custom_columns.py)
and [parameter reference](docs/temporal.md#custom-row-level-arithmetic).
Defaults `create_cols=None, nullable=True` preserve temporal values. Set
`nullable=False` to zero-fill existing numerical observations before calculations,
without creating absent periods. Generated feature names now use single
underscores; update downstream feature lists (see [migration](docs/temporal.md#migration)).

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
    df_base=df_base,  # Required (DataFrame): dated measurements.
    df_spine=df_spine,  # Required (DataFrame): entities and reference dates.
    value_cols=["bureau_score"],  # Required (list[str]): measurements to summarize.
    relative_historico=True,  # Optional (bool): compare with past values. Default=False.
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
    df_base=df_base,  # Required (DataFrame): dated measurements.
    df_spine=df_spine,  # Required (DataFrame): entities and reference dates.
    value_cols=[
        "used_balance",
        "credit_limit",
        "used_balance_over_credit_limit",
    ],  # Required (list[str]): measurements to summarize.
    create_cols={
        "used_balance_over_credit_limit": {
            "op": "divide",
            "args": [{"col": "used_balance"}, {"col": "credit_limit"}],
        }
    },  # Optional (dict): derived column expressions. Default=None.
    relative_historico=True,  # Optional (bool): compare with past values. Default=False.
    **feature_options,
)
history_feature_cols = [c for c in enriched.columns if c not in df_spine.columns]
candidate_feature_cols = credit_feature_cols + history_feature_cols
```

Each call replaces `enriched`; continue below with the version you want to model.
The last call includes original features, per-observation ratios, and historical
comparisons for each selected series. Used-balance/limit is utilization;
cross-column relationships require explicit expressions.
See [relationships and naming](docs/temporal.md#optional-relationship-families)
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
The [full feature catalog](docs/temporal.md#temporal-semantics) covers naming,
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
automatically generated. See [migration](docs/temporal.md#migration).

Validate provider returns before generating features with
[external dataframe validation](#external-dataframe-validation).

#### Spark feature selection

See [feature selection examples](docs/feature_selection/examples.md) for all 17 selectors in PySpark and pandas, with links to how each method works. For Stability Selection (VDI / Feature PSI), pass development validation data as `df_oot` and reserve the final holdout for evaluation.

Fit selectors on development training rows only, then carry their ordered output
into training. This minimal filter removes constants; it is not supervised ranking.

```python
from brainmodelkit.feature_selection.pyspark import variance_filter

selection = variance_filter(
    df=df_train,  # Required (DataFrame): training population.
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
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
| `completeness` | Availability | Low | Non-null aggregates; grouped shuffles | Missing-input screening | [Details](docs/feature_selection/completeness.md) |
| `variance_filter` | Remove constants | Low | Native var_pop aggregates | Before fitting | [Details](docs/feature_selection/variance_filter.md) |
| `cardinality` | Distinct values | Low to moderate | Exact distinct counts and shuffles | Before encoding | [Details](docs/feature_selection/cardinality.md) |
| `anova` | Class-mean signal | Low to moderate | Two class summaries per feature | Numeric screening | [Details](docs/feature_selection/anova.md) |
| `chi_square` | Count/category association | Low to moderate | Categorical contingency tables | Integer category codes | [Details](docs/feature_selection/chi_square.md) |
| `information_value` | Binary distribution separation | Moderate | Quantiles and grouped bin counts | Inspect WoE bins | [Details](docs/feature_selection/information_value.md) |
| Stability Selection (VDI / Feature PSI) (`distribution_stability`) | Population shift per feature | Moderate | Reference quantiles, two bin-count distributions, optional group counts | Screen unlabeled development populations | [Method](docs/feature_selection/distribution_stability.md) |
| `mutual_information` | Nonlinear univariate signal | Moderate | Quantile binning and joint-count shuffles | Nonlinear screening | [Details](docs/feature_selection/mutual_information.md) |
| `correlation_filter` | Reduce redundancy | Moderate to high | Distributed correlation (ranking for Spearman); O(p^2) driver memory | After quality checks | [Details](docs/feature_selection/correlation_filter.md) |
| `l1_selection` | Sparse linear subset | Moderate to high | Distributed logistic iterations | Compact linear models | [Details](docs/feature_selection/l1_selection.md) |
| `feature_importance_selection` | Model-based ranking | Moderate to high | One native model fit | Capture model-specific signal | [Details](docs/feature_selection/feature_importance_selection.md) |
| `permutation_importance_selection` | Held-out reliance | High | Repeated sorting, joins, and predictions per feature | Validate model reliance | [Details](docs/feature_selection/permutation_importance_selection.md) |
| `rfe` | Recursive elimination | High | Distributed fits per step; reports | Conditional importance | [Details](docs/feature_selection/rfe.md) |
| Stability Selection (Bootstrap) (`stability_selection`) | Selection repeatability | High to very high | Model fits on Poisson resamples, per group when grouped | Check robustness | [Details](docs/feature_selection/stability_selection.md) |
| `rfecv` | Choose subset size | Very high | Full-data elimination, CV fits per subset, then elimination again to the chosen size | Budgeted subset search | [Details](docs/feature_selection/rfecv.md) |
| `sequential_selection` | Greedy subset search | Very high | Distributed CV fits for candidate subsets, then a final fit | Small candidate pools | [Details](docs/feature_selection/sequential_selection.md) |
| `boruta` | All-relevant selection | Very high | Shadow sorts/joins + repeated forests | All-relevant hypothesis testing | [Details](docs/feature_selection/boruta.md) |

Spark collects bounded statistics and model summaries, including a feature-pair correlation matrix and bounded stability group keys. Permutation and Boruta require classic Spark Python workers, not Spark Connect; distribution is not a guarantee of lower cost.
See [cost evidence and backend differences](docs/selection-costs.md) and
[selection contracts](docs/feature_selection.md) for target requirements and diagnostics.

### Spark cross-validation

Use April training rows for this optional diagnostic. Stratified folds estimate performance within that population. May remains available for tuning and June for final evaluation.

```python
from brainmodelkit.model_selection.pyspark import cross_validate

feature_cols = ["feature_01", "feature_02"]
cv_result = cross_validate(
    df=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=feature_cols,  # Required (list[str]): ordered predictors.
    model="logistic_regression",  # Required (str): classifier.
    cv=3,  # Optional (int): cross-validation folds. Default=5.
)
print(cv_result.fold_metrics)
print(cv_result.summary)
```

<a id="spark-validate-and-optimize"></a>

### Spark optimize hyperparameters

#### Example 1. Traditional hyperparameter optimization

Use the prepared PySpark DataFrames `df_train` (training) and `df_validation` (development validation). Both need numeric `feature_01` and `feature_02` columns and both classes of the binary `target`.

Use the April training and May validation frames from the [Spark preparation](#spark-prepare-data) and feature steps. Install `brainmodelkit[pyspark,optimization]`.

In `search_space`, two numeric bounds define a search interval and a one-element list fixes a value. Here `regParam` ranges from 0.001 to 1.0 and `maxIter` stays at 100. A training dictionary such as `{"regParam": 0.01, "maxIter": 100}` supplies concrete values.

Maximize validation AUC with logistic regression. Pass development validation as `df_oot` and keep the separate final OOT untouched. Choose `objective_metric="auc_cv"` to select by mean held-out CV AUC instead. Use `direction="minimize"` when smaller values are preferable.

```python
from brainmodelkit.optimization.pyspark import optimize

feature_cols = ["feature_01", "feature_02"]
search_space = {"regParam": [0.001, 1.0], "maxIter": [100]}
tuning = optimize(
    df_train=df_train,  # Required (DataFrame): training population.
    df_oot=df_validation,  # Required (DataFrame): development validation rows.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=feature_cols,  # Required (list[str]): ordered predictors.
    model="logistic_regression",  # Required (str): classifier.
    search_space=search_space,  # Required (dict): candidate hyperparameter specifications.
    objective_metric="auc_oot",  # Optional (str): metric to optimize. Default="ks".
    direction="maximize",  # Optional (str): optimization direction. Default="maximize".
    n_trials=20,  # Optional (int): optimization trials. Default=50.
    cv=3,  # Optional (int): cross-validation folds. Default=5.
    save_trials_path="optimization_trials.csv",  # Optional (str): trial report destination. Default=None.
)
row = tuning.selected_record
print(tuning.best_params, row["objective_metric"], row["objective_value"])
```

`tuning.trials` contains the trial history. `selected_record` describes the winning trial, `best_params` holds its concrete estimator settings, and `best_model` is the estimator fitted on April with those settings.

[Parameters and defaults](docs/optimization.md#parameters) | [Accepted metrics](docs/optimization.md#metrics-selection-and-migration) | [Models and hyperparameters](docs/optimization.md#estimator-compatibility) | [Search spaces](docs/optimization.md#search-spaces) | [Constrained examples](docs/optimization.md#optional-constraint)

#### Example 2. Feasibility-first constrained optimization

Use the prepared PySpark DataFrames `df_train` (training) and `df_validation` (development validation). Both need numeric `feature_01` and `feature_02` columns and both classes of the binary `target`.

Require an absolute training-validation KS gap of at most five percentage points, then maximize validation KS among feasible candidates. Infeasible candidates rank by smallest violation. If all miss, the optimizer warns and returns the closest completed candidate, breaking ties by objective and then earliest trial. Sampling can still explore infeasible candidates, and individual trials can perform worse.

```python
from brainmodelkit.optimization.pyspark import optimize

feature_cols = ["feature_01", "feature_02"]
search_space = {"regParam": [0.001, 1.0], "maxIter": [100]}
constrained = optimize(
    df_train=df_train,  # Required (DataFrame): training population.
    df_oot=df_validation,  # Required (DataFrame): development validation rows.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=feature_cols,  # Required (list[str]): ordered predictors.
    model="logistic_regression",  # Required (str): classifier.
    search_space=search_space,  # Required (dict): candidate hyperparameter specifications.
    objective_metric="ks_oot",  # Optional (str): metric to optimize. Default="ks".
    direction="maximize",  # Optional (str): optimization direction. Default="maximize".
    target_metric="abs_shift_ks_train_oot",  # Optional (str): metric to constrain. Default=None.
    target_limit=0.05,  # Optional (float): constraint threshold. Default=None.
    target_operator="<=",  # Optional (str): constraint comparison (<= or >=). Default=None.
    n_trials=20,  # Optional (int): optimization trials. Default=50.
    cv=3,  # Optional (int): cross-validation folds. Default=5.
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
print(constrained.best_model)  # Fitted on April using the selected trial settings.
```

For the inverse configuration, use `target_metric="ks_oot"`, `target_operator=">="` and `target_limit=0.50`. Set `objective_metric="abs_shift_ks_train_oot"` and `direction="minimize"` to select the smallest gap among candidates meeting the validation KS floor.

[Parameters and defaults](docs/optimization.md#parameters) | [Accepted metrics](docs/optimization.md#metrics-selection-and-migration) | [Models and hyperparameters](docs/optimization.md#estimator-compatibility) | [Search spaces](docs/optimization.md#search-spaces)

The optimizer also computes stratified CV diagnostics on April; these are not
forward temporal validation. These two features are fixed before looking at any fold. Learned preprocessing and supervised selection must be fitted
inside folds for unbiased CV; the optimizer has no fold callbacks.
See [validation alternatives](docs/journey-validation.md#spark-api-alternatives).

### Spark train

Run [Spark data preparation](#spark-prepare-data) and [feature construction](#spark-build-features) through the April, May and June split. This defines `df_train`, `df_validation` and `df_oot`. Each must contain the numeric predictors below and a non-null integer `target` encoded as 0 or 1. Include both classes in training and evaluation for defined KS and AUC. Handle missing predictor values before fitting logistic regression. Reserve the June frame for final evaluation. Choose one of the following training paths.

#### Manually specified hyperparameters

Supply concrete estimator values in a `model_params` dictionary. This example combines April and May for the final fit and evaluates on June. It requires only the prepared data and the training module. Omit `model_params` or pass `None` to use the classifier's settings without overrides.

```python
from brainmodelkit.training.pyspark import train_model

# Final predictors, in training and scoring order.
feature_cols = ["feature_01", "feature_02"]

# Manually selected hyperparameters.
model_params = {
    "regParam": 0.01,  # Nonnegative regularization strength.
    "maxIter": 100,  # Maximum optimizer iterations.
    "elasticNetParam": 0.0,  # Pure L2 penalty; 1.0 selects pure L1.
}
df_development = df_train.unionByName(df_validation)
result = train_model(
    run_name="final",  # Required (str): training run identifier.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=feature_cols,  # Required (list[str]): ordered predictors.
    df_train=df_development,  # Required (DataFrame): final fitting population.
    df_oot=df_oot,  # Required (DataFrame): independent OOT population.
    model="logistic_regression",  # Optional (str): classifier. Default="logistic_regression".
    model_params=model_params,  # Optional (dict): estimator hyperparameters. Default=None.
    save_model_to="none",  # Optional (str): folder, mlflow or none. Default="folder".
)
print(result.metrics)
result.oot_predictions.select("target", "score").show(5)
```

#### Hyperparameters selected by optimization

Run either optimization example on April training and May validation. The traditional example defines `tuning`; after the constrained example, set `tuning = constrained`. `tuning.best_params` is a `dict[str, Any]` mapping estimator parameter names to their selected values. Both searches keep the supplied predictor list fixed. Refit on April and May together after fixing the configuration.

```python
from brainmodelkit.training.pyspark import train_model

feature_cols = ["feature_01", "feature_02"]  # Same ordered list used in optimize().
model_params = tuning.best_params.copy()
# Optional manual override:
# model_params["maxIter"] = 200
df_development = df_train.unionByName(df_validation)
result = train_model(
    run_name="final",  # Required (str): training run identifier.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=feature_cols,  # Required (list[str]): ordered predictors.
    df_train=df_development,  # Required (DataFrame): final fitting population.
    df_oot=df_oot,  # Required (DataFrame): independent OOT population.
    model="logistic_regression",  # Optional (str): classifier. Default="logistic_regression".
    model_params=model_params,  # Optional (dict): estimator hyperparameters. Default=None.
    save_model_to="none",  # Optional (str): folder, mlflow or none. Default="folder".
)
print(result.metrics)
result.oot_predictions.select("target", "score").show(5)
```

`TrainingResult` contains the fitted model, metrics, feature importance,
`oot_predictions`, optional `scoring_predictions`, and persistence metadata.
Use the [full training contract](docs/training.md#training-parameter-reference)
for all parameters and [output fields](docs/training.md#training-outputs).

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
See [LightGBM training examples](docs/training.md#choosing-the-lightgbm-backend)
and [runtime requirements](docs/optimization.md#spark-lightgbm).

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
| `ks_ntile` | How separated are class distributions? | 0 to 1; larger means more separation; tile approximation. | [Spark KS](docs/evaluation.md#spark-kolmogorov-smirnov-ks) |
| `auc_gini` | How well are positives ranked? | AUC 0.5 is chance ranking, 1 is perfect; Gini 0 and 1 respectively. | [AUC/Gini](docs/evaluation.md#spark-roc-auc-and-gini) |
| `roc_auc_gini` | Same AUC/Gini calculation | Public alias of `auc_gini`, same signature/shape. | [Alias example](docs/evaluation.md#public-alias-and-scalar-utility) |
| `curve_roc` | Tradeoff across thresholds | DataFrame of curve points; plot separately. | [ROC example](docs/evaluation.md#spark-plot-a-roc-curve) |
| `risk_table` | Event rate across ordered score tiles | DataFrame of occupied tiles, ranges, volumes, and event rates. | [Risk table](docs/evaluation.md#spark-risk-sorting-table) |

```python
from brainmodelkit.metrics.pyspark import auc_gini, ks_ntile

ks_ntile(
    df=df_predictions,  # Required (DataFrame): scored observations.
    group_columns="segment",  # Optional (str): reporting groups. Default=None.
    n_tiles=10,  # Optional (int): number of score groups. Default=10.
).show()
auc_gini(
    df=df_predictions,  # Required (DataFrame): scored observations.
    n_tiles=10,  # Optional (int): number of score groups. Default=10.
).show()
```

Spark's KS/AUC/ROC are tile approximations; `n_tiles`, ties, and partition ordering can change results. Grouped `auc_gini` collects distinct group keys and evaluates groups separately. For many groups prefer the native cube API below. Only ROC points need collecting for plotting.
See [metric input and undefined-case details](docs/evaluation.md).

### Spark analyze segments

Overall performance can hide weaker segments. Start with a few meaningful,
adequately populated dimensions from `df_predictions`.

```python
from brainmodelkit.cube_analysis.pyspark import calculate_metrics, calculate_ntile

cube = calculate_metrics(
    df=df_predictions,  # Required (DataFrame): scored observations.
    group_columns=["segment"],  # Optional (list[str]): reporting groups. Default=None.
)
tile_cube = calculate_ntile(
    df=df_predictions,  # Required (DataFrame): scored observations.
    group_columns=["segment"],  # Optional (list[str]): reporting groups. Default=None.
    n_tiles=4,  # Optional (int): number of score groups. Default=10.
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
visually with rollups. [Cube interpretation](docs/evaluation.md#interpreting-segment-results)
includes an illustrative result and full output conventions.

### Spark calibration and score alignment

Starting from `df_predictions = result.oot_predictions`, apply illustrative fixed
calibration coefficients, then map the calibrated default probability to a
business score from 300 to 850. A lower default probability earns more points.

```python
from brainmodelkit.calibration.pyspark import LogisticCalibrator
from brainmodelkit.scoring.pyspark import ScoreAligner

calibrator = LogisticCalibrator(
    intercept=-0.2,  # Optional (float): calibration intercept. Default=None.
    slope=1.1,  # Optional (float): calibration slope. Default=None.
)
aligner = ScoreAligner(
    score_min=300,  # Optional (int): lower score bound. Default=0.0.
    score_max=850,  # Optional (int): upper score bound. Default=1000.0.
)
calibrated = calibrator.transform(
    df=df_predictions,  # Required (DataFrame): scored observations.
    input_col="score",  # Optional (str): input score column. Default="score".
)
scored = aligner.transform(
    df=calibrated,  # Required (DataFrame): input rows.
    input_col="calibrated_probability",  # Optional (str): input score column. Default="score".
)
scored.select("score", "calibrated_probability", "business_score").show(5)
```

To learn the coefficients, fit the calibrator on a separate labeled partition
held out from model training and tuning. The [runnable Spark example](examples/probability_workflow_pyspark.py)
shows the split and compares calibration before and after fitting.

### Spark explain predictions

Use `ModelExplainer` to see how each selected feature contributes to an individual
account's unrounded business score. Pass the calibrator and aligner from the
preceding step and use training rows as the reference for the explanation.

```python
from brainmodelkit.explainability.pyspark import ModelExplainer

explainer = ModelExplainer(
    model=result,  # Required (TrainingResult): trained model.
    df_reference=df_train.select(
        *feature_cols
    ),  # Required (DataFrame): reference population.
    feature_cols=feature_cols,  # Optional (list[str]): ordered predictors. Default=None.
    execution="local",  # Optional (str): local or distributed explanations. Default="distributed".
    max_rows=3,  # Optional (int): local explanation row limit. Default=1000.
    key_cols=[
        "account_id",
        "reference_date",
    ],  # Required (list[str]): identifier columns.
    calibrator=calibrator,  # Optional (LogisticCalibrator): fitted probability calibrator. Default=None.
    score_aligner=aligner,  # Optional (ScoreAligner): business score mapping. Default=None.
    target="business_score",  # Optional (str): target. Default="raw".
    method="permutation",  # Optional (str): method. Default="optimized".
    max_background=20,  # Optional (int): reference sample limit. Default=100.
    max_evals=2 * len(feature_cols)
    + 1,  # Optional (int): explanation evaluation budget. Default=501.
)
explanation = explainer.explain(
    df=scored.limit(3),  # Required (DataFrame): input rows.
)
print(explanation.to_frame())
```

See the [explainability reference](docs/probability-workflow.md) for optional
dependencies, supported models, and execution limits.

### Spark save, load, and score

The walkthrough used `save_model_to="none"`. To persist the frozen final recipe,
run that final fit with folder persistence enabled (or use `--save-dir` in the
[separate fixture-based runnable example](examples/journey/README.md)). This does not choose new settings.

```python
saved_result = train_model(
    run_name="saved_final",  # Required (str): training run identifier.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=feature_cols,  # Required (list[str]): ordered predictors.
    df_train=df_development,  # Required (DataFrame): final fitting population.
    df_oot=df_oot,  # Required (DataFrame): independent OOT population.
    model="logistic_regression",  # Optional (str): classifier. Default="logistic_regression".
    model_params=model_params,  # Optional (dict): estimator hyperparameters. Default=None.
    save_model_to="folder",  # Optional (str): folder, mlflow or none. Default="folder".
    model_format="spark",  # Optional (str): folder serialization format. Default=None.
    output_dir="training_runs",  # Optional (str): artifact directory. Default="training_runs".
)
print(saved_result.output_dir, saved_result.model_uri)

from brainmodelkit.persistence import load_model
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array

loaded = load_model(
    path=saved_result.model_uri,  # Required (str or Path): artifact location.
    format="spark",  # Optional (str): artifact format. Default="pickle".
    model_class=PipelineModel,  # Optional (type): class used to load the model. Default=None.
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
Spark pipelines contain feature assembly and accept raw named columns. Folder writes require a working Hadoop filesystem; see [Windows setup](docs/setup.md#spark-on-windows).
MLflow uses its own model flavors; `none` writes no artifacts. Native LightGBM,
ONNX, and Spark loaders do not return the same object type or prediction interface.
See [persistence formats and loaders](docs/training.md#model-formats),
[MLflow](docs/training.md#mlflow), and [legacy migration](docs/training.md#migration-and-compatibility).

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
    path=saved_result.model_uri,  # Required (str | Path): artifact location.
    format="spark",  # Required (str): artifact format.
    model_class=PipelineModel,  # Optional (type): class used to load the model. Default=None.
)
workflow = PredictionPipeline(
    model=artifact,  # Required (ArtifactSpec): saved model to load.
    feature_cols=feature_cols,  # Optional (list[str]): ordered predictors. Default=None.
)
diagnostic = ModelExplainer(
    model=workflow,  # Required (PredictionPipeline): pipeline to explain.
    df_reference=df_train,  # Required (DataFrame): reference population.
    feature_cols=feature_cols,  # Optional (list[str]): ordered predictors. Default=None.
    key_cols=[
        "account_id",
        "reference_date",
    ],  # Required (list[str]): identifier columns.
    target="raw",  # Optional (str): target. Default="raw".
    execution="local",  # Optional (str): local or distributed explanations. Default="distributed".
    max_rows=1,  # Optional (int): local explanation row limit. Default=1000.
)
print(
    diagnostic.explain(
        df=df_oot.limit(1),  # Required (DataFrame): input rows.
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
    backend="pandas",  # Optional (str): pandas or pyspark. Default=None.
    model="logistic_regression",  # Optional (str): classifier. Default=None.
    save_model_to="none",  # Optional (str): folder, mlflow or none. Default=None.
)
```

`READY` means inspected prerequisites are present; it does not certify an actual
fit, native library execution, credentials, or artifact writes. `PARTIAL` identifies
checks that could not be completed. See [Doctor and setup](docs/setup.md#environment-doctor)
and the [tested compatibility matrix](docs/release-readiness.md).
Add optional extras only for the capabilities you use, such as `optimization`, `mlflow`, `persistence`, or `boruta`; see [installation options](docs/setup.md#installation).

### pandas prepare data

Choose one source for the credit rows. For a pandas-only run, generate a reproducible sample with one row per account. The dates define three disjoint monthly cohorts.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
credit_feature_cols = [f"feature_{i:02d}" for i in range(1, 21)]
df_spine = pd.DataFrame(rng.normal(size=(900, 20)), columns=credit_feature_cols)
df_spine["account_id"] = [f"A{i:04d}" for i in range(len(df_spine))]
df_spine["reference_date"] = pd.date_range(
    "2026-04-30", periods=3, freq=pd.offsets.MonthEnd()
).repeat(300)
df_spine["segment"] = rng.choice(["small", "large"], len(df_spine))
df_spine["target"] = (
    df_spine["feature_01"] + rng.normal(size=len(df_spine)) > 0
).astype(int)
```

Alternatively, read the exact credit sample exported in [Spark data preparation](#spark-prepare-data). This path needs pandas and the exported CSV.

```python
import pandas as pd

credit_feature_cols = [f"feature_{i:02d}" for i in range(1, 21)]
df_spine = pd.read_csv(
    "simulated_credit.csv",
    dtype={"account_id": "string"},
    parse_dates=["reference_date"],
)
```

Continue with either population to simulate the dated measurements used by the feature builder.

```python
from brainmodelkit.pandas import simulate_bureau_history

df_base = simulate_bureau_history(
    df_customers=df_spine[["account_id"]],  # Required (DataFrame): customer population.
    entity_cols="account_id",  # Required (str): entity identifiers.
    initial_date="2025-10-01",  # Required (str): inclusive beginning of the simulated history.
    final_date="2026-06-30",  # Required (str): inclusive end of the simulated history.
    seed=42,  # Optional (int): random seed. Default=42.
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
See [history simulation options](docs/standalone-examples.md#pandas-history-simulation).

### pandas features

#### pandas build features

Building creates explanatory variables; selection later chooses which enter a
model. Every reference row uses matching entity keys and its own reference date.

```python
from brainmodelkit.pandas import build_features

enriched = build_features(
    df_base=df_base,  # Required (DataFrame): dated measurements.
    df_spine=df_spine,  # Required (DataFrame): entities and reference dates.
    key_cols=["account_id"],  # Required (list[str]): identifier columns.
    value_cols=["bureau_score"],  # Required (list[str]): measurements to summarize.
    reference_date_col="reference_date",  # Optional (str): as-of date column. Default="dt_ref".
    windows=[1, 3, 6],  # Optional (list[int]): lookback lengths. Default=(3, 6, 9).
    lags=[
        1,
        2,
        3,
    ],  # Optional (list[int]): historical lookup offsets. Default=(1, 2, 8).
    period_unit="months",  # Optional (str): unit for windows and lags. Default="months".
    aggregations=[
        "mean",
        "median",
        "min",
        "max",
        "std",
        "sum",
        "count",
    ],  # Optional (list[str]): window statistics. Default=('mean', 'median', 'max', 'min', 'std', 'sum', 'count').
)
history_feature_cols = [c for c in enriched.columns if c not in df_spine.columns]
candidate_feature_cols = credit_feature_cols + history_feature_cols
```

For explicit row-level arithmetic, use `create_cols` with nested operation
dictionaries; see the [runnable composite-key example](examples/temporal/custom_columns.py)
and [parameter reference](docs/temporal.md#custom-row-level-arithmetic).
Defaults `create_cols=None, nullable=True` preserve temporal values. Set
`nullable=False` to zero-fill existing numerical observations before calculations,
without creating absent periods. Generated feature names now use single
underscores; update downstream feature lists (see [migration](docs/temporal.md#migration)).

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
    df_base=df_base,  # Required (DataFrame): dated measurements.
    df_spine=df_spine,  # Required (DataFrame): entities and reference dates.
    value_cols=["bureau_score"],  # Required (list[str]): measurements to summarize.
    relative_historico=True,  # Optional (bool): compare with past values. Default=False.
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
    df_base=df_base,  # Required (DataFrame): dated measurements.
    df_spine=df_spine,  # Required (DataFrame): entities and reference dates.
    value_cols=[
        "used_balance",
        "credit_limit",
        "used_balance_over_credit_limit",
    ],  # Required (list[str]): measurements to summarize.
    create_cols={
        "used_balance_over_credit_limit": {
            "op": "divide",
            "args": [{"col": "used_balance"}, {"col": "credit_limit"}],
        }
    },  # Optional (dict): derived column expressions. Default=None.
    relative_historico=True,  # Optional (bool): compare with past values. Default=False.
    **feature_options,
)
history_feature_cols = [c for c in enriched.columns if c not in df_spine.columns]
candidate_feature_cols = credit_feature_cols + history_feature_cols
```

Continue with the last `enriched` result, or choose either earlier variant.
Both backends share the [parameter defaults](#build-feature-parameters),
[formulas, naming, temporal rules, and null handling](docs/temporal.md#optional-relationship-families).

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
The [full feature catalog](docs/temporal.md#temporal-semantics) covers naming,
all aggregations, optional relationships, staleness, boundaries, and validation.

Run the [complete relationship example](examples/temporal/feature_relationships.py)
against the simulated credit export:

```bash
python examples/temporal/feature_relationships.py simulated_credit.csv
```

#### pandas feature selection

See [feature selection examples](docs/feature_selection/examples.md) for all 17 selectors in pandas and PySpark, with links to how each method works. For Stability Selection (VDI / Feature PSI), pass development validation data as `df_oot` and reserve the final holdout for evaluation.

Fit selectors on development training rows only, then carry their ordered output
into training. This minimal filter removes constants; it is not supervised ranking.

```python
from brainmodelkit.feature_selection.pandas import variance_filter

selection = variance_filter(
    df=df_train,  # Required (DataFrame): training population.
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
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
| `completeness` | Availability | Low | Non-null scans; optional grouped aggregates | Missing-input screening | [Details](docs/feature_selection/completeness.md) |
| `variance_filter` | Remove constants | Low | Column moments | Before fitting | [Details](docs/feature_selection/variance_filter.md) |
| `cardinality` | Distinct values | Low to moderate | Exact per-column distinct sets | Before encoding | [Details](docs/feature_selection/cardinality.md) |
| `anova` | Class-mean signal | Low to moderate | Class-wise sums and variances | Numeric screening | [Details](docs/feature_selection/anova.md) |
| `chi_square` | Count/category association | Low to moderate | Count-by-class summaries | Nonnegative counts or indicators | [Details](docs/feature_selection/chi_square.md) |
| `information_value` | Binary distribution separation | Moderate | Binning and class counts | Inspect WoE bins | [Details](docs/feature_selection/information_value.md) |
| Stability Selection (VDI / Feature PSI) (`distribution_stability`) | Population shift per feature | Moderate | Reference quantiles, two bin-count distributions, optional group counts | Screen unlabeled development populations | [Method](docs/feature_selection/distribution_stability.md) |
| `mutual_information` | Nonlinear univariate signal | Moderate | Nearest-neighbor estimation for continuous data | Nonlinear screening | [Details](docs/feature_selection/mutual_information.md) |
| `correlation_filter` | Reduce redundancy | Moderate to high | Local O(p^2) correlation matrix; ranking for Spearman | After quality checks | [Details](docs/feature_selection/correlation_filter.md) |
| `l1_selection` | Sparse linear subset | Moderate to high | Iterative penalized logistic fit | Compact linear models | [Details](docs/feature_selection/l1_selection.md) |
| `feature_importance_selection` | Model-based ranking | Moderate to high | One estimator fit | Capture model-specific signal | [Details](docs/feature_selection/feature_importance_selection.md) |
| `permutation_importance_selection` | Held-out reliance | High | Shuffle one local column and rescore per feature and repeat | Validate model reliance | [Details](docs/feature_selection/permutation_importance_selection.md) |
| `rfe` | Recursive elimination | High | Fits per elimination step; reports | Conditional importance | [Details](docs/feature_selection/rfe.md) |
| Stability Selection (Bootstrap) (`stability_selection`) | Selection repeatability | High to very high | Model fits on class-stratified bootstrap samples, per group when grouped | Check robustness | [Details](docs/feature_selection/stability_selection.md) |
| `rfecv` | Choose subset size | Very high | Full-data elimination, CV fits per subset, then one refit on the chosen subset | Budgeted subset search | [Details](docs/feature_selection/rfecv.md) |
| `sequential_selection` | Greedy subset search | Very high | Local CV fits for candidate subsets, then a final fit | Small candidate pools | [Details](docs/feature_selection/sequential_selection.md) |
| `boruta` | All-relevant selection | Very high | Forests on real + shadow columns | All-relevant hypothesis testing | [Details](docs/feature_selection/boruta.md) |

Pandas works in memory. MI uses sklearn estimation; chi-square expects integer counts/indicators; L1 uses `C`. These differ from Spark binning, categorical tests, and `reg_param`.
See [cost evidence and backend differences](docs/selection-costs.md) and
[selection contracts](docs/feature_selection.md) for target requirements and diagnostics.

### pandas cross-validation

Use April training rows for this optional diagnostic. Stratified folds estimate performance within that population. May remains available for tuning and June for final evaluation.

```python
from brainmodelkit.model_selection.pandas import cross_validate

feature_cols = ["feature_01", "feature_02"]
cv_result = cross_validate(
    df=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=feature_cols,  # Required (list[str]): ordered predictors.
    model="logistic_regression",  # Required (str): classifier.
    cv=3,  # Optional (int): cross-validation folds. Default=5.
)
print(cv_result.fold_metrics)
print(cv_result.summary)
```

<a id="pandas-validate-and-optimize"></a>

### pandas optimize hyperparameters

#### Example 1. Traditional hyperparameter optimization

Use the prepared pandas DataFrames `df_train` (training) and `df_validation` (development validation). Both need numeric `feature_01` and `feature_02` columns and both classes of the binary `target`.

Use the April training and May validation frames from the [pandas preparation](#pandas-prepare-data) and feature steps. Install `brainmodelkit[pandas,optimization]`.

In `search_space`, two numeric bounds define a search interval and a one-element list fixes a value. Here `C` ranges from 0.1 to 10.0 and `max_iter` stays at 100. A training dictionary such as `{"C": 1.0, "max_iter": 100}` supplies concrete values.

Maximize validation AUC with logistic regression. Pass development validation as `df_oot` and keep the separate final OOT untouched. Choose `objective_metric="auc_cv"` to select by mean held-out CV AUC instead. Use `direction="minimize"` when smaller values are preferable.

```python
from brainmodelkit.optimization.pandas import optimize

feature_cols = ["feature_01", "feature_02"]
search_space = {"C": [0.1, 10.0], "max_iter": [100]}
tuning = optimize(
    df_train=df_train,  # Required (DataFrame): training population.
    df_oot=df_validation,  # Required (DataFrame): development validation rows.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=feature_cols,  # Required (list[str]): ordered predictors.
    model="logistic_regression",  # Required (str): classifier.
    search_space=search_space,  # Required (dict): candidate hyperparameter specifications.
    objective_metric="auc_oot",  # Optional (str): metric to optimize. Default="ks".
    direction="maximize",  # Optional (str): optimization direction. Default="maximize".
    n_trials=20,  # Optional (int): optimization trials. Default=50.
    cv=3,  # Optional (int): cross-validation folds. Default=5.
    save_trials_path="optimization_trials.csv",  # Optional (str): trial report destination. Default=None.
)
row = tuning.selected_record
print(tuning.best_params, row["objective_metric"], row["objective_value"])
```

`tuning.trials` contains the trial history. `selected_record` describes the winning trial, `best_params` holds its concrete estimator settings, and `best_model` is the estimator fitted on April with those settings.

[Parameters and defaults](docs/optimization.md#parameters) | [Accepted metrics](docs/optimization.md#metrics-selection-and-migration) | [Models and hyperparameters](docs/optimization.md#estimator-compatibility) | [Search spaces](docs/optimization.md#search-spaces) | [Constrained examples](docs/optimization.md#optional-constraint)

#### Example 2. Feasibility-first constrained optimization

Use the prepared pandas DataFrames `df_train` (training) and `df_validation` (development validation). Both need numeric `feature_01` and `feature_02` columns and both classes of the binary `target`.

Require an absolute training-validation KS gap of at most five percentage points, then maximize validation KS among feasible candidates. Infeasible candidates rank by smallest violation. If all miss, the optimizer warns and returns the closest completed candidate, breaking ties by objective and then earliest trial. Sampling can still explore infeasible candidates, and individual trials can perform worse.

```python
from brainmodelkit.optimization.pandas import optimize

feature_cols = ["feature_01", "feature_02"]
search_space = {"C": [0.1, 10.0], "max_iter": [100]}
constrained = optimize(
    df_train=df_train,  # Required (DataFrame): training population.
    df_oot=df_validation,  # Required (DataFrame): development validation rows.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=feature_cols,  # Required (list[str]): ordered predictors.
    model="logistic_regression",  # Required (str): classifier.
    search_space=search_space,  # Required (dict): candidate hyperparameter specifications.
    objective_metric="ks_oot",  # Optional (str): metric to optimize. Default="ks".
    direction="maximize",  # Optional (str): optimization direction. Default="maximize".
    target_metric="abs_shift_ks_train_oot",  # Optional (str): metric to constrain. Default=None.
    target_limit=0.05,  # Optional (float): constraint threshold. Default=None.
    target_operator="<=",  # Optional (str): constraint comparison (<= or >=). Default=None.
    n_trials=20,  # Optional (int): optimization trials. Default=50.
    cv=3,  # Optional (int): cross-validation folds. Default=5.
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
print(constrained.best_model)  # Fitted on April using the selected trial settings.
```

For the inverse configuration, use `target_metric="ks_oot"`, `target_operator=">="` and `target_limit=0.50`. Set `objective_metric="abs_shift_ks_train_oot"` and `direction="minimize"` to select the smallest gap among candidates meeting the validation KS floor.

[Parameters and defaults](docs/optimization.md#parameters) | [Accepted metrics](docs/optimization.md#metrics-selection-and-migration) | [Models and hyperparameters](docs/optimization.md#estimator-compatibility) | [Search spaces](docs/optimization.md#search-spaces)

The optimizer also computes stratified CV diagnostics on April; these are not
forward temporal validation. These two features are fixed before looking at any fold. Learned preprocessing and supervised selection must be fitted
inside folds for unbiased CV; the optimizer has no fold callbacks.
See [validation alternatives](docs/journey-validation.md#pandas-api-alternatives).

### pandas train

Run [pandas data preparation](#pandas-prepare-data) and [feature construction](#pandas-build-features) through the April, May and June split. This defines `df_train`, `df_validation` and `df_oot`. Each must contain the numeric predictors below and a non-null integer `target` encoded as 0 or 1. Include both classes in training and evaluation for defined KS and AUC. Handle missing predictor values before fitting logistic regression. Reserve the June frame for final evaluation. Choose one of the following training paths.

#### Manually specified hyperparameters

Supply concrete estimator values in a `model_params` dictionary. This example combines April and May for the final fit and evaluates on June. It requires only the prepared data and the training module. Omit `model_params` or pass `None` to use the classifier's settings without overrides.

```python
from brainmodelkit.training.pandas import train_model

# Final predictors, in training and scoring order.
feature_cols = ["feature_01", "feature_02"]

# Manually selected hyperparameters.
model_params = {
    "C": 1.0,  # Positive inverse regularization strength.
    "max_iter": 100,  # Maximum solver iterations.
}
df_development = pd.concat([df_train, df_validation], ignore_index=True)
result = train_model(
    run_name="final",  # Required (str): training run identifier.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=feature_cols,  # Required (list[str]): ordered predictors.
    df_train=df_development,  # Required (DataFrame): final fitting population.
    df_oot=df_oot,  # Required (DataFrame): independent OOT population.
    model="logistic_regression",  # Optional (str): classifier. Default="logistic_regression".
    model_params=model_params,  # Optional (dict): estimator hyperparameters. Default=None.
    save_model_to="none",  # Optional (str): folder, mlflow or none. Default="folder".
)
print(result.metrics)
print(result.oot_predictions[["target", "score"]].head())
```

#### Hyperparameters selected by optimization

Run either optimization example on April training and May validation. The traditional example defines `tuning`; after the constrained example, set `tuning = constrained`. `tuning.best_params` is a `dict[str, Any]` mapping estimator parameter names to their selected values. Both searches keep the supplied predictor list fixed. Refit on April and May together after fixing the configuration.

```python
from brainmodelkit.training.pandas import train_model

feature_cols = ["feature_01", "feature_02"]  # Same ordered list used in optimize().
model_params = tuning.best_params.copy()
# Optional manual override:
# model_params["max_iter"] = 200
df_development = pd.concat([df_train, df_validation], ignore_index=True)
result = train_model(
    run_name="final",  # Required (str): training run identifier.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=feature_cols,  # Required (list[str]): ordered predictors.
    df_train=df_development,  # Required (DataFrame): final fitting population.
    df_oot=df_oot,  # Required (DataFrame): independent OOT population.
    model="logistic_regression",  # Optional (str): classifier. Default="logistic_regression".
    model_params=model_params,  # Optional (dict): estimator hyperparameters. Default=None.
    save_model_to="none",  # Optional (str): folder, mlflow or none. Default="folder".
)
print(result.metrics)
print(result.oot_predictions[["target", "score"]].head())
```

`TrainingResult` contains the fitted model, metrics, feature importance,
`oot_predictions`, optional `scoring_predictions`, and persistence metadata.
Use the [full training contract](docs/training.md#training-parameter-reference)
for all parameters and [output fields](docs/training.md#training-outputs).

| Model | Public identifier | Dependency/backend | Key notes | Example settings in `model_params` |
| --- | --- | --- | --- | --- |
| Logistic regression | `logistic_regression` | scikit-learn | Linear probability classifier | `{"C": 1.0, "max_iter": 1000}` |
| Random forest | `random_forest` | scikit-learn | Tree ensemble | `{"n_estimators": 50, "max_depth": 5}` |
| Gradient boosting | `gradient_boosting` | scikit-learn | Boosted trees | `{"n_estimators": 50}` |
| LightGBM | `lightgbm` | Native LightGBM in pandas extra | sklearn-compatible wrapper | `{"n_estimators": 50, "learning_rate": 0.05}` |
| Custom classifier/pipeline | Estimator object | Cloneable sklearn API | Must implement `predict_proba` | Estimator or pipeline parameter names |

For a decision tree, pass `sklearn.tree.DecisionTreeClassifier(...)` as `model`;
`train_model` does **not** accept the string `"decision_tree"`, although pandas
selection/CV factories do. [Standalone training examples](docs/training.md#pandas-training-example)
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
| `ks` | How separated are class distributions? | 0 to 1; larger means more separation; exact score thresholds. | [pandas KS](docs/evaluation.md#pandas-kolmogorov-smirnov-ks) |
| `auc_gini` | How well are positives ranked? | AUC 0.5 is chance ranking, 1 is perfect; Gini 0 and 1 respectively. | [AUC/Gini](docs/evaluation.md#pandas-roc-auc-and-gini) |
| `roc_auc_gini` | Same AUC/Gini calculation | Public alias of `auc_gini`, same signature/shape. | [Alias example](docs/evaluation.md#public-alias-and-scalar-utility) |
| `curve_roc` | Tradeoff across thresholds | DataFrame of curve points; plot separately. | [ROC example](docs/evaluation.md#pandas-plot-a-roc-curve) |
| `risk_table` | Event rate across ordered score tiles | DataFrame of occupied tiles, ranges, volumes, and event rates. | [Risk table](docs/evaluation.md#pandas-risk-sorting-table) |
| `calculate_ks` | Scalar KS from two Series | Float; no grouping wrapper. | [Scalar example](docs/evaluation.md#public-alias-and-scalar-utility) |

```python
from brainmodelkit.metrics.pandas import auc_gini, ks

print(
    ks(
        df=df_predictions,  # Required (DataFrame): scored observations.
        group_columns="segment",  # Optional (str): reporting groups. Default=None.
    )
)
print(
    auc_gini(
        df=df_predictions,  # Required (DataFrame): scored observations.
    )
)
```

Pandas computes exact KS and sklearn ROC AUC/ROC. KS/AUC wrappers support grouping; filter the input for segment-specific ROC/risk tables. Tied score behavior differs from Spark tiling.
See [metric input and undefined-case details](docs/evaluation.md).

### pandas analyze segments

Overall performance can hide weaker segments. Start with a few meaningful,
adequately populated dimensions from `df_predictions`.

```python
from brainmodelkit.cube_analysis.pandas import calculate_metrics, calculate_ntile

cube = calculate_metrics(
    df=df_predictions,  # Required (DataFrame): scored observations.
    group_columns=["segment"],  # Optional (list[str]): reporting groups. Default=None.
)
tile_cube = calculate_ntile(
    df=df_predictions,  # Required (DataFrame): scored observations.
    group_columns=["segment"],  # Optional (list[str]): reporting groups. Default=None.
    n_tiles=4,  # Optional (int): number of score groups. Default=10.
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
visually with rollups. [Cube interpretation](docs/evaluation.md#interpreting-segment-results)
includes an illustrative result and full output conventions.

### pandas calibration and score alignment

Starting from `df_predictions = result.oot_predictions`, apply illustrative fixed
calibration coefficients, then map the calibrated default probability to a
business score from 300 to 850. A lower default probability earns more points.

```python
from brainmodelkit.calibration.pandas import LogisticCalibrator
from brainmodelkit.scoring.pandas import ScoreAligner

calibrator = LogisticCalibrator(
    intercept=-0.2,  # Optional (float): calibration intercept. Default=None.
    slope=1.1,  # Optional (float): calibration slope. Default=None.
)
aligner = ScoreAligner(
    score_min=300,  # Optional (int): lower score bound. Default=0.0.
    score_max=850,  # Optional (int): upper score bound. Default=1000.0.
)
calibrated = calibrator.transform(
    df=df_predictions,  # Required (DataFrame): scored observations.
    input_col="score",  # Optional (str): input score column. Default="score".
)
scored = aligner.transform(
    df=calibrated,  # Required (DataFrame): input rows.
    input_col="calibrated_probability",  # Optional (str): input score column. Default="score".
)
print(scored[["score", "calibrated_probability", "business_score"]].head())
```

To learn the coefficients, fit the calibrator on a separate labeled partition
held out from model training and tuning. The [runnable pandas example](examples/probability_workflow_pandas.py)
shows the split and compares calibration before and after fitting.

### pandas explain predictions

Use `ModelExplainer` to see how each selected feature contributes to an individual
account's unrounded business score. Pass the calibrator and aligner from the
preceding step and use training rows as the reference for the explanation.

```python
from brainmodelkit.explainability.pandas import ModelExplainer

explainer = ModelExplainer(
    model=result,  # Required (TrainingResult): trained model.
    df_reference=df_train[feature_cols].head(
        20
    ),  # Required (DataFrame): reference population.
    feature_cols=feature_cols,  # Optional (list[str]): ordered predictors. Default=None.
    key_cols=[
        "account_id",
        "reference_date",
    ],  # Optional (list[str]): identifier columns. Default=None.
    calibrator=calibrator,  # Optional (LogisticCalibrator): fitted probability calibrator. Default=None.
    score_aligner=aligner,  # Optional (ScoreAligner): business score mapping. Default=None.
    target="business_score",  # Optional (str): target. Default="raw".
    method="permutation",  # Optional (str): method. Default="optimized".
    max_background=20,  # Optional (int): reference sample limit. Default=100.
    max_evals=2 * len(feature_cols)
    + 1,  # Optional (int): explanation evaluation budget. Default=501.
)
explanation = explainer.explain(
    df=scored.head(3),  # Required (DataFrame): input rows.
)
print(explanation.to_frame().to_string(index=False))
```

See the [explainability reference](docs/probability-workflow.md) for optional
dependencies, supported models, and execution limits.

### pandas save, load, and score

The walkthrough used `save_model_to="none"`. To persist the frozen final recipe,
run that final fit with folder persistence enabled (or use `--save-dir` in the
[separate fixture-based runnable example](examples/journey/README.md)). This does not choose new settings.

```python
saved_result = train_model(
    run_name="saved_final",  # Required (str): training run identifier.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=feature_cols,  # Required (list[str]): ordered predictors.
    df_train=df_development,  # Required (DataFrame): final fitting population.
    df_oot=df_oot,  # Required (DataFrame): independent OOT population.
    model="logistic_regression",  # Optional (str): classifier. Default="logistic_regression".
    model_params=model_params,  # Optional (dict): estimator hyperparameters. Default=None.
    save_model_to="folder",  # Optional (str): folder, mlflow or none. Default="folder".
    model_format="pickle",  # Optional (str): folder serialization format. Default=None.
    output_dir="training_runs",  # Optional (str): artifact directory. Default="training_runs".
)
print(saved_result.output_dir, saved_result.model_uri)

from brainmodelkit.persistence import load_model

loaded = load_model(
    path=saved_result.model_uri,  # Required (str or Path): artifact location.
    format="pickle",  # Optional (str): artifact format. Default="pickle".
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
See [persistence formats and loaders](docs/training.md#model-formats),
[MLflow](docs/training.md#mlflow), and [legacy migration](docs/training.md#migration-and-compatibility).

## Advanced model usage and integrations

### Use a fitted or saved model

Choose the model source independently of its execution backend. Pass a fitted
estimator or `TrainingResult` directly, or use `ArtifactSpec(path=..., format=...)`
for a saved model. Training's `save_model_to` selects a destination and
`model_format` selects its representation. Loading uses the matching `format`.
Windows paths and mounted directories such as `/Volumes/...` work when visible
to the process. Use the MLflow format for `runs:/` and `models:/` URIs.
Spark model readers can also use filesystems configured in Spark.

For optional integrations, install the relevant extras, for example
`python -m pip install -e ".[pandas,onnx,xgboost,catboost,secure]"`.
The pandas and PySpark namespaces choose the DataFrame backend. Spark's
`execution="local"` and `"distributed"` choose where explanations run.
Driver, worker, JVM and filesystem capabilities depend on the actual runtime.

### Local model workflow

From a checkout, install the extras and run the [complete local example](examples/saved_workflow.py).

```bash
python -m pip install -e ".[pandas,persistence,explainability]"
python examples/saved_workflow.py
```

The direct pipeline below takes the in-memory training result. Its saved
counterpart recovers feature order and class labels, fits calibration on held-out
predictions, and explains the resulting score using the original training inputs.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from brainmodelkit.pandas import (
    LogisticCalibrator,
    ModelExplainer,
    PredictionPipeline,
    ScoreAligner,
)
from brainmodelkit.persistence import ArtifactSpec, load_workflow, save_workflow
from brainmodelkit.training.pandas import train_model


folder = TemporaryDirectory()
frame = pd.DataFrame({"income": np.arange(60) % 7, "debt": np.arange(60) % 5})
frame["target"] = ((frame.income > frame.debt) ^ (frame.index % 4 == 0)).astype(int)
feature_cols = ["income", "debt"]
df_train, df_calibration, df_oot = frame[:30], frame[30:45], frame[45:]
trained = train_model(
    run_name="demo",  # Required (str): training run identifier.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=feature_cols,  # Required (list[str]): ordered predictors.
    df_train=df_train,  # Required (DataFrame): training population.
    df_oot=df_oot,  # Required (DataFrame): independent OOT population.
    model="logistic_regression",  # Optional (str): classifier. Default="logistic_regression".
    save_model_to="folder",  # Optional (str): folder, mlflow or none. Default="folder".
    model_format="joblib",  # Optional (str): folder serialization format. Default=None.
    output_dir=folder.name,  # Optional (str): artifact directory. Default="training_runs".
)
direct = PredictionPipeline(
    model=trained,  # Required (TrainingResult): trained model.
)
held_out = direct.transform(
    df=df_calibration,  # Required (DataFrame): calibration population.
)
calibrator = LogisticCalibrator().fit(
    df=held_out,  # Required (DataFrame): input rows.
    input_col="event_probability",  # Optional (str): input score column. Default="score".
    target_col="target",  # Optional (str): binary target column (0/1). Default="target".
)
artifact = ArtifactSpec(
    path=trained.model_uri,  # Required (str | Path): artifact location.
    format="joblib",  # Required (str): artifact format.
)
workflow = PredictionPipeline(
    model=artifact,  # Required (ArtifactSpec): saved model to load.
    calibrator=calibrator,  # Optional (LogisticCalibrator): fitted probability calibrator. Default=None.
    score_aligner=ScoreAligner(
        score_min=300,  # Optional (int): lower score bound. Default=0.0.
        score_max=850,  # Optional (int): upper score bound. Default=1000.0.
    ),  # Optional (ScoreAligner): business score mapping. Default=None.
)
scored = workflow.transform(
    df=df_oot,  # Required (DataFrame): evaluation population.
)
np.testing.assert_allclose(
    scored.event_probability,
    direct.predict(
        df=df_oot,  # Required (DataFrame): evaluation population.
    ),
)
bundle = Path(folder.name) / "workflow"
save_workflow(
    path=bundle,  # Required (str or Path): artifact location.
    workflow=workflow,  # Required (PredictionPipeline): fitted prediction workflow.
    format="joblib",  # Optional (str): artifact format. Default=None.
)
restored = load_workflow(
    path=bundle,  # Required (str or Path): artifact location.
    format="joblib",  # Required (str): artifact format.
)
explanation = ModelExplainer(
    model=restored,  # Required (fitted model): predictor to explain or score.
    df_reference=df_train,  # Required (DataFrame): reference population.
    target="business_score",  # Optional (str): target. Default="raw".
    method="permutation",  # Optional (str): method. Default="optimized".
    max_background=8,  # Optional (int): reference sample limit. Default=100.
    max_evals=9,  # Optional (int): explanation evaluation budget. Default=501.
)
result = explanation.explain(
    df=scored.head(2),  # Required (DataFrame): input rows.
)
np.testing.assert_allclose(result.predictions, scored.business_score_unrounded.head(2))
print(result.to_frame())


folder.cleanup()
```

Use `feature_space="transformed"` when bundling an estimator fitted on already transformed coordinates. Supply those same inputs and names for explanations.
The bundle contains a relative model path, ordered schema when known, event
orientation, postprocessing configuration and package versions. Supply the
expected format when loading and only open trusted pickle-family artifacts.
To reference an existing artifact, pass `reference=artifact` when saving and
again when loading. Optional `background_reference={"uri": ..., "sha256": ...}`
records the identity of a separately managed reference dataset. Supply that
data to the explainer again. To embed an explicit pandas reference sample, pass
`df_reference=sample` with PyArrow installed. Loading verifies its SHA-256 digest and
exposes `restored.background`. Only declared feature columns are embedded. Custom adapters require registration in each process.

### Native models, callables and optional MLflow

For a LightGBM native file, supply the original ordered class labels when the
training report is unavailable. This example continues from the local example's
`df_train`, `df_oot` and `features`.

```python
from lightgbm import Booster, LGBMClassifier

with TemporaryDirectory() as native_dir:
    path = Path(native_dir) / "credit.txt"
    fitted = LGBMClassifier(n_estimators=5, min_child_samples=2, verbosity=-1).fit(
        df_train[feature_cols], df_train.target
    )
    fitted.booster_.save_model(str(path))
    native = PredictionPipeline(
        model=ArtifactSpec(
            path=path, format="native", model_class=Booster
        ),  # Required (fitted model): predictor to explain or score.
        feature_cols=feature_cols,  # Optional (list[str]): ordered predictors. Default=None.
        class_labels=list(
            fitted.classes_
        ),  # Optional (sequence): classes in model output order. Default=None.
        event_label=1,  # Optional (int): class value treated as the event. Default=None.
    )
    np.testing.assert_allclose(
        native.predict(
            df=df_oot,  # Required (DataFrame): evaluation population.
        ),
        fitted.predict_proba(df_oot[feature_cols])[:, 1],
    )
```

For a custom probability function, return one probability of the declared event
per row. Callables require explicit feature_cols, including when passed directly
to ModelExplainer. Supply a separate `raw_callable` for an event-oriented raw target.

```python
def probability(inputs):
    return direct.predict(inputs)


custom = PredictionPipeline(
    model=None,  # Required (None): use the custom prediction callable.
    feature_cols=feature_cols,  # Optional (list[str]): ordered predictors. Default=None.
    prediction_callable=probability,  # Optional (callable): predict on ordered inputs. Default=None.
)
explained = ModelExplainer(
    model=custom,  # Required (fitted model): predictor to explain or score.
    df_reference=df_train,  # Required (DataFrame): reference population.
    target="event_probability",  # Optional (str): target. Default="raw".
    method="permutation",  # Optional (str): method. Default="optimized".
    max_background=8,  # Optional (int): reference sample limit. Default=100.
    max_evals=9,  # Optional (int): explanation evaluation budget. Default=501.
)
print(
    explained.explain(
        df=df_oot.head(1),  # Required (DataFrame): input rows.
    ).to_frame()
)
```

MLflow is optional. Install `python -m pip install -e ".[pandas,mlflow]"` for
this alternative using the same fitted estimator. A registered URI may replace
the local MLflow directory.

```python
import mlflow.sklearn

with TemporaryDirectory() as mlflow_dir:
    path = Path(mlflow_dir) / "credit"
    mlflow.sklearn.save_model(trained.model, str(path), pip_requirements=[])
    tracked = PredictionPipeline(
        model=ArtifactSpec(
            path=path, format="mlflow", flavor="sklearn"
        ),  # Required (fitted model): predictor to explain or score.
    )
    np.testing.assert_allclose(
        tracked.predict(
            df=df_oot,  # Required (DataFrame): evaluation population.
        ),
        direct.predict(df_oot),
    )
```

### Model support

| Fitted model | Loaded format | Prediction | Explanation method and target | Preprocessing and execution |
| --- | --- | --- | --- | --- |
| sklearn logistic regression | pickle, joblib, cloudpickle, trusted skops, MLflow sklearn | Probability and decision margin | Linear SHAP for raw, permutation for probability | pandas, fitted pipelines use permutation |
| sklearn random forest, decision tree, gradient boosting | Same sklearn formats | Probability, also decision margin for gradient boosting | Tree SHAP for base probability or uncalibrated points, gradient boosting also raw | Direct numeric inputs for optimized SHAP |
| Binary LightGBM classifier or Booster | Python formats, native Booster, MLflow lightgbm | Probability and margin | Interventional Tree SHAP for raw or base probability | Direct numeric inputs for optimized SHAP |
| Binary XGBoost classifier or logistic Booster, CatBoost classifier | Python formats, native, installed native MLflow flavor | Probability and margin | Explicit permutation | pandas, native Booster needs class order |
| Other binary classifiers, registered adapters, callables | Python formats where serializable, or in memory | Ordered two-column `predict_proba` or declared event callable | Explicit permutation for supported outputs | Select original inputs, retain fitted preprocessing |
| ONNX Runtime binary classifier | ONNX or MLflow ONNX | Selected probability tensor or ZipMap and explicit ordered classes | Explicit permutation for probability | Supported tensor dtypes, CPU session |
| MLflow pyfunc | MLflow, explicit pyfunc flavor | Explicit named event-probability DataFrame column or callable | Explicit permutation | Caller supplies original features and output meaning |
| Spark binary classifier or PipelineModel | Spark, MLflow Spark | Native transform and configured probability vector | Exported logistic or binary LightGBM only | Native preprocessing for prediction. Worker export accepts scalar inputs and a supported classifier, optionally after VectorAssembler |

All pandas probability adapters can apply calibration and alignment. Select
permutation explicitly for calibrated outputs and unrounded score points after
calibration. Rounded points are display values. For custom model classes,
register `register_adapter(ModelClass, factory)` from
`brainmodelkit.prediction.adapters`. The factory receives the fitted object and
event-class index. Its `probability(frame)` and `raw(frame)` methods return one
event-oriented value per row and should raise `CapabilityError` for unavailable
outputs. An optional `raw_units` attribute describes the margin units. Custom
registrations support local prediction and permutation explanation.

Spark prediction reads the fitted classifier's probability column. Pass
`probability_col="name"` for a pipeline that exposes its binary probability
vector under a different name. Standalone Spark ML classifiers require their
fitted vector column among the declared inputs.

### Execution environments

| Runtime | Status and restrictions |
| --- | --- |
| Local Python / pandas | Tested with small binary models and local artifacts. Install the model framework as well as the chosen persistence extras. |
| Classic local Spark | Tested native Spark ML prediction and bounded local diagnostics on Windows. In this environment, a Python worker running SHAP terminated in a minimal Arrow job. Distributed explanations require matching worker Python, SHAP, pandas, PyArrow and model dependencies. |
| SynapseML on classic Spark | Parity test supplied, unvalidated locally because the JVM assembly was unavailable. The adapter checks native text predictions against Spark probabilities on a bounded reference before explanation. |
| Spark Connect / Databricks Serverless | Unvalidated. SQL calibration and alignment have separate requirements from Spark ML fitting or JVM model export. |
| Arbitrary remote Python artifact URIs | Unsupported. Stage to a local or mounted path, or use a supported MLflow source. |

## Custom feature quickstart

This standalone example uses pandas and includes all its input data. From a
checkout containing the new API, install the backend:

```bash
python -m pip install -e ".[pandas]"
```

Copy and run the complete block below, or run
`python examples/temporal/custom_columns.py` from the repository root.
Two accounts share a customer ID; the composite key keeps their histories separate.

```python
import pandas as pd

from brainmodelkit.pandas import build_features

df_base = pd.DataFrame(
    {
        "customer_id": ["c1", "c1", "c1", "c1"],
        "account_id": ["a1", "a1", "a1", "a2"],
        "observation_date": ["2026-01-01", "2026-02-01", "2026-03-01", "2026-03-01"],
        "used_balance": [10.0, None, 20.0, 90.0],
        "overdue_balance": [1.0, 2.0, None, 5.0],
        "credit_limit": [100.0, 0.0, 100.0, 200.0],
    }
)
df_spine = pd.DataFrame(
    {
        "customer_id": ["c1", "c1"],
        "account_id": ["a1", "a2"],
        "dt_ref": ["2026-03-01", "2026-03-01"],
    }
)
create_cols = {
    "total_balance": {
        "op": "sum",
        "args": [{"col": "used_balance"}, {"col": "overdue_balance"}],
    },
    "total_utilization": {
        "op": "divide",
        "args": [
            {
                "op": "sum",
                "args": [{"col": "used_balance"}, {"col": "overdue_balance"}],
            },
            {"col": "credit_limit"},
        ],
    },
}
# These options do not duplicate any explicitly passed keyword arguments.
feature_options = dict(windows=[3], lags=[1], period_unit="months")
enriched = build_features(
    df_base=df_base,  # Required (DataFrame): dated measurements.
    df_spine=df_spine,  # Required (DataFrame): entities and reference dates.
    key_cols=["customer_id", "account_id"],  # Required (list[str]): identifier columns.
    value_cols=[
        "used_balance",
        "credit_limit",
        "total_balance",
        "total_utilization",
    ],  # Required (list[str]): measurements to summarize.
    create_cols=create_cols,  # Optional (dict): derived column expressions. Default=None.
    nullable=False,  # Optional (bool): preserve missing measurements. Default=True.
    relative_historico=True,  # Optional (bool): compare with past values. Default=False.
    **feature_options,
)
default = build_features(
    df_base=df_base,  # Required (DataFrame): dated measurements.
    df_spine=df_spine,  # Required (DataFrame): entities and reference dates.
    key_cols=["customer_id", "account_id"],  # Required (list[str]): identifier columns.
    value_cols=[
        "used_balance",
        "credit_limit",
    ],  # Required (list[str]): measurements to summarize.
    create_cols=None,  # Optional (dict): derived column expressions. Default=None.
    nullable=True,  # Optional (bool): preserve missing measurements. Default=True.
    **feature_options,
)
assert enriched.loc[0, "used_balance_mean_3_months"] == 10
assert default.loc[0, "used_balance_mean_3_months"] == 15
print(
    enriched[
        [
            "customer_id",
            "account_id",
            "total_balance_mean_3_months",
            "total_utilization_mean_3_months",
        ]
    ].to_string(index=False)
)
```

Expected output (rounded here):

| customer_id | account_id | total_balance_mean_3_months | total_utilization_mean_3_months |
| --- | --- | ---: | ---: |
| c1 | a1 | 11.0 | 0.103333 |
| c1 | a2 | 95.0 | 0.475000 |

`sum` adds operands on each historical row. Both custom names must appear in
`value_cols`; `overdue_balance` is only an operand and needs no temporal outputs.
The nested utilization expression uses original columns, since custom expressions
cannot reference another newly declared custom column.

With `nullable=False`, the existing null observations become zero before arithmetic.
February's zero credit limit produces a null utilization, then zero before temporal
aggregation. No absent periods are added. The assertions demonstrate that the mean
of `[10, null, 20]` is 10 under this policy and 15 with the defaults.
`relative_historico=True` additionally compares each series with its own past.
For more options, see the [full parameter reference](docs/temporal.md).

## External dataframe validation

Use `brainmodelkit.pyspark.validate_external_dataframe` to check provider key
coverage, missing scores, monthly volume, baseline score-band stability and
fixed-bin score density. Install `matplotlib` for charts; notebooks display the
report automatically. The returned dictionary exposes metrics, aggregated tables,
thresholds, figures and warnings for reuse.

```python
from pyspark.sql import SparkSession
from brainmodelkit.pyspark import validate_external_dataframe

spark = SparkSession.builder.getOrCreate()
# Matching keys have identical types in both frames. No target is needed.
df_sent = spark.createDataFrame(
    [("A", "2026-01-01"), ("B", "2026-02-01")],
    "customer_id string, reference_date string",
)
df_received = spark.createDataFrame(
    [("A", "2026-01-01", 620.0), ("B", "2026-02-01", 590.0)],
    "customer_id string, reference_date string, bureau_score double",
)
report = validate_external_dataframe(
    df_sent=df_sent,  # Required (DataFrame): submitted rows with the matching keys.
    df_received=df_received,  # Required (DataFrame): returned rows with matching keys, cohort date and numeric score.
    key_cols=[
        "customer_id",
        "reference_date",
    ],  # Required (list[str]): identifier columns.
    date_col="reference_date",  # Required (str): date column.
    score_col="bureau_score",  # Required (str): score column.
)

report = validate_external_dataframe(
    df_sent=df_sent,  # Required (DataFrame): submitted rows with the matching keys.
    df_received=df_received,  # Required (DataFrame): returned rows with matching keys, cohort date and numeric score.
    key_cols=[
        "customer_id",
        "reference_date",
    ],  # Required (list[str]): identifier columns.
    date_col="reference_date",  # Required (str): date column.
    score_col="bureau_score",  # Required (str): score column.
    baseline="202601",  # Optional (str): baseline month (YYYYMM). Default=None.
)
print(report["range_status"])
print(report["scores"]["below_range"], report["scores"]["above_range"])
print(report["scores"]["below_range_percentage"])
print(report["scores"]["above_range_percentage"])
```

The default baseline is the earliest valid received month, even if that month
has no valid scores. Coverage rates use distinct valid submitted/received keys
as separate denominators, excluding null-key rows and reporting duplicates
separately. All received rows still contribute to overall score analyses.

The stability chart freezes percentiles calculated only from finite, nonmissing
baseline scores in [0, 1000]. Deciles are [0, p10], (p10, p20], ..., (p90, 1000];
ties stay together and empty deciles remain visible. SQL null/NaN form Missing.
Out-of-range scores, including infinities, trigger a bold red notebook warning
(or labeled plain text) showing separate below-0 and above-1000 counts.
`report["scores"]["below_range_percentage"]` and `above_range_percentage` use all
received rows. Additional orange/red `Below 0` and `Above 1000` quality categories
keep monthly stacked percentages at 100%. Invalid dates are excluded only from
monthly analyses; nonnumeric scores are rejected. A baseline without in-range
scores makes deciles unavailable while preserving other report sections.
The histogram retains fixed 100-point bins over [0, 1000], including 1000,
normalized only over valid in-range scores, with excluded range counts reported.

See the [parameter and return reference](docs/external_validation.md), including
chart interpretation and Spark scalability, and run the
[complete simulated example](examples/external_validation.py) for three monthly
cohorts with missing/unexpected keys, duplicates, missing scores and a score shift.
Only aggregated summaries are collected to the driver.

## Reference and troubleshooting

[Documentation home](docs/README.md) organizes the detailed guides by task.
The previous README's substantive material remains reachable through these topics;
[the move map](docs/navigation.md) records previous section destinations.

| Need | Destination |
| --- | --- |
| Installation, extras, Doctor, managed Spark, SynapseML, Windows | [Setup and troubleshooting](docs/setup.md) |
| Feature definitions, staleness, naming, simulation | [Temporal feature catalog](docs/temporal.md) |
| Selector signatures, rules, outputs, examples | [Selection index](docs/feature_selection.md) and [cost comparison](docs/selection-costs.md) |
| Model parameters, outputs, persistence, loaders, MLflow | [Training reference](docs/training.md) |
| CV folds, search spaces, scoring, constraints, result fields | [Validation](docs/model_selection.md), [optimization](docs/optimization.md), [safe alternatives](docs/journey-validation.md) |
| KS/AUC/Gini, ROC, risk tables, cube schemas | [Evaluation reference](docs/evaluation.md) |
| Complete prior demonstrations and feature-summary examples | [Standalone alternatives](docs/standalone-examples.md) |
| Version matrix and release checks | [Compatibility](docs/release-readiness.md) |
| Distributed costs and limitations | [Spark scalability](docs/setup.md#spark-scalability-limits) and [selector execution](docs/feature_selection/spark.md) |

<a id="migration-and-compatibility"></a>
Legacy training destinations/formats: [migration and compatibility](docs/training.md#migration-and-compatibility).
Legacy feature builders and date outputs: [feature migration](docs/temporal.md#migration).

<a id="training-parameter-reference"></a>
All training arguments: [parameter reference](docs/training.md#training-parameter-reference).

<a id="feature-selection"></a>
All seventeen selectors: [method index](docs/feature_selection.md#api-quick-reference).

<a id="numeric-time-series-features"></a>
Feature engineering: [Spark](#spark-build-features), [pandas](#pandas-build-features),
[full contract](docs/temporal.md).

## Project information

- [Development and contribution](CONTRIBUTING.md), [development commands and notebooks](docs/project.md#development).
- [Project layout](docs/project.md#project-layout), [changelog](CHANGELOG.md), [security policy](SECURITY.md).
- [MIT License](LICENSE).
