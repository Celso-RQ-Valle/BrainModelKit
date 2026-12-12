# Optimize hyperparameters

<a id="hyperparameter-optimization"></a>

[Traditional search](#minimal-search) | [Constrained search](#optional-constraint) | [Runnable example](../examples/optimization/tune.py) | [Installation](#installation-and-backend-requirements) | [CV limitations](model_selection.md)

<a id="minimal-search"></a>

## Example 1. Traditional hyperparameter optimization

Maximize validation AUC with logistic regression. Pass development validation as `df_oot` and keep the separate final OOT untouched. Choose `objective_metric="auc_cv"` to select by mean held-out CV AUC instead. Use `direction="minimize"` when smaller values are preferable. CSV export is optional. Install `brainmodelkit[pandas,optimization]` or `brainmodelkit[pyspark,optimization]` in the interpreter running the search.

[Parameters and defaults](#parameters) | [Accepted metrics](#metrics-selection-and-migration) | [Models and hyperparameters](#estimator-compatibility) | [Search spaces](#search-spaces) | [Constrained examples](#optional-constraint)

From the repository root, the standalone example creates synthetic development data and runs two trials with two folds. Choose a backend and optionally a constrained variation.

```sh
python examples/optimization/tune.py pandas
python examples/optimization/tune.py pyspark
python examples/optimization/tune.py pandas limit-gap
python examples/optimization/tune.py pyspark require-ks
```

Both backends accept each mode.

### Spark

Use the prepared PySpark DataFrames `df_train` (training) and `df_validation` (development validation). Both need numeric `feature_01` and `feature_02` columns and both classes of the binary `target`. [Data preparation](modeling-journeys.md#spark-build-features)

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

### pandas

Use the prepared pandas DataFrames `df_train` (training) and `df_validation` (development validation). Both need numeric `feature_01` and `feature_02` columns and both classes of the binary `target`. [Data preparation](modeling-journeys.md#pandas-build-features)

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

<a id="optional-constraint"></a>
<a id="advanced-configuration"></a>

## Example 2. Feasibility-first constrained optimization

**Feasibility-first constrained hyperparameter optimization.** BrainModelKit records the requested objective and a separate threshold residual in one Optuna constrained TPE study. Before the first feasible result, smaller violations guide the sampler's preferred ordering. Afterward, the requested objective ranks feasible candidates. TPE can still explore infeasible configurations. The first feasible trial neither stops nor restarts the study. The total budget remains `n_trials`. Neither improvement at every trial nor feasibility is guaranteed.

`objective_metric` is what to optimize. `target_metric` is the measurement that must satisfy the condition defined by `target_operator` and `target_limit`.

[Parameters and defaults](#parameters) | [Accepted metrics](#metrics-selection-and-migration) | [Models and hyperparameters](#estimator-compatibility) | [Search spaces](#search-spaces)

### A. Limit shift, maximize KS

Allow an absolute training-validation KS gap of at most five percentage points. Until a candidate qualifies, prefer a smaller excess over 0.05. Among feasible candidates, prefer higher validation KS. Reducing an acceptable gap further gives no ranking advantage unless the gap itself is the objective.

| Candidate (illustrative) | Validation KS | Absolute KS gap | Selection |
| --- | ---: | ---: | --- |
| A | 0.65 | 0.08 | Infeasible despite highest KS |
| B | 0.55 | 0.01 | Feasible |
| C | 0.60 | 0.04 | Selected for higher feasible KS |

#### Spark

Use the prepared PySpark DataFrames `df_train` (training) and `df_validation` (development validation). Both need numeric `feature_01` and `feature_02` columns and both classes of the binary `target`.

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

#### pandas

Use the prepared pandas DataFrames `df_train` (training) and `df_validation` (development validation). Both need numeric `feature_01` and `feature_02` columns and both classes of the binary `target`.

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

### B. Require KS, minimize shift

For the inverse configuration, use `target_metric="ks_oot"`, `target_operator=">="` and `target_limit=0.50`. Set `objective_metric="abs_shift_ks_train_oot"` and `direction="minimize"` to select the smallest gap among candidates meeting the validation KS floor.

Require validation KS of at least 50%. Until a candidate qualifies, a smaller shortfall means higher KS toward 0.50. Once the floor is met, prefer the smallest absolute training-validation KS gap.

| Candidate (illustrative) | Validation KS | Absolute KS gap | Selection |
| --- | ---: | ---: | --- |
| A | 0.49 | 0.01 | Infeasible despite smallest gap |
| B | 0.56 | 0.04 | Feasible |
| C | 0.50 | 0.02 | Selected; equality satisfies the floor |

<a id="save-and-compare-trials"></a>

## Reading results and fallback behavior

For unconstrained optimization, the selected completed trial has the best requested objective and `constraint_satisfied` is `None`. For constrained optimization, a feasible candidate takes precedence over every infeasible candidate. If all completed candidates miss the threshold, BrainModelKit warns and returns the one with the smallest remaining violation. Ties go to the better objective, then the earlier trial number. The fallback remains infeasible. Its parameters, fitted model and objective all refer to that same trial.

Each trial fits one model per CV fold and one on all training rows to score
training and validation. After selection, one final fit on **df_train alone**
produces best_model. An OOT objective or constraint uses df_oot for selection.
Fit learned preprocessing and feature selection inside each CV training fold.
Optimization always uses stratified CV. Standalone pandas temporal CV uses
expanding splits. Spark time_series uses complementary date blocks, which can
include future training rows. Optimize exposes no arbitrary temporal, group or
fold callbacks. [Cross-validation](model_selection.md)

## Parameters

Rows with a default are optional. Supply all three target arguments together or omit all three. Practical budgets and fold counts depend on the model, dataset and runtime.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df_train` | backend DataFrame | Yes | No default | Backend DataFrame with binary 0/1 target and both classes. Used for every fit, e.g. April accounts. | `df_train` |
| `df_oot` | backend DataFrame | Yes | No default | Same backend, features and binary target, both classes. Scored each trial, e.g. May accounts. | `df_validation` |
| `target_col` | str | Yes | No default | String naming the label, e.g. "target". | `'target'` |
| `feature_cols` | Sequence[str] | Yes | No default | Nonempty sequence of distinct column names excluding target, e.g. ["income"]. Wider inputs increase fit cost. | `["income", "age"]` |
| `model` | str or estimator | Yes | No default | Registered string or compatible estimator object, e.g. "logistic_regression". See matrix below. | `'logistic_regression'` |
| `search_space` | dict[str, Any] | Yes | No default | Nonempty dict of estimator parameters, e.g. {"C": [0.1, 1.0]}. See search spaces below. | `{'C': [0.1, 1.0]}` |
| `objective_metric` | str | No | `'ks'` | String, canonical default ks_cv. objective_value equals this metric, e.g. auc_oot. | `'auc_oot'` |
| `direction` | str | No | `'maximize'` | "maximize" or "minimize", e.g. minimize an absolute shift. | `'maximize'` |
| `target_metric` | str or None | No | `None` | Optional metric name, e.g. abs_shift_ks_train_oot. Supply the three target settings together. | `'abs_shift_ks_train_oot'` |
| `target_operator` | str or None | No | `None` | "<=" or ">=", inclusive. Equality is feasible. | `'<='` |
| `target_limit` | float or None | No | `None` | Finite decimal number. 0.05 for an absolute KS gap means five percentage points. Relative change, PSI and VDI are different measures. Impossible finite limits are evaluated literally and can leave every candidate infeasible. | `0.05` |
| `n_trials` | int | No | `50` | Positive integer trial budget, e.g. 20. Sampling need not exhaust the space or reach feasibility. | `20` |
| `cv` | int | No | `5` | Integer >=2, e.g. 3. Each class needs enough training rows for every validation fold. | `3` |
| `metrics` | Sequence[str] | No | `('ks', 'auc', 'gini')` | Sequence of base metric names including those needed for objective and constraint, e.g. ("auc",). Extra metrics can add scoring and Spark aggregation work. | `('auc', 'ks')` |
| `random_state` | int | No | `42` | Integer seed, e.g. 7, for sampling and fold assignment and supported estimator defaults. | `42` |
| `study_name` | str or None | No | `None` | Optional string, e.g. "stability". Optuna otherwise generates a name. | `'credit'` |
| `save_trials_path` | str or None | No | `None` | Local driver CSV path, e.g. "reports/trials.csv". Creates parents and overwrites after selection. | `'trials.csv'` |
| `save_as` | str or None | No | `None` | "folder", "mlflow" or "none". Defaults to folder when save_path is supplied, otherwise none. Persistence adds I/O and MLflow requires its runtime. | `'folder'` |
| `save_path` | str or None | No | `None` | Optional model destination string, e.g. "model.pkl" for pandas folder persistence. Uses training persistence semantics. Supplying save_path can trigger a training-layer deprecation warning even though optimize still exposes this argument. | `'models/credit'` |
| `n_tiles` (Spark only) | int | No | `10` | Spark only, integer >=2, e.g. 20 score buckets for approximate metrics. Affects aggregation and resolution. | `10` |
| `lgbm_backend` (Spark only) | str | No | `'default'` | Spark LightGBM selector, "default" or "synapseml". Example and resource requirements below. | `'default'` |

Objective, direction, seed, study name and constraint settings do not add fits.
They control sampling, ranking or metadata. Saving adds driver or model I/O.

Approximate fit count for a completed search is `n_trials * (cv + 1) + 1`.
Twenty trials with three folds require 81 fits plus predictions and aggregation.
The trial field `search_phase` describes the history before the proposal. Unconstrained trials use `objective`. In a constrained study, trial zero uses `startup` (one random proposal). Later trials use `feasibility` until a previous trial has met the threshold, then `constrained_objective`. The trial that first meets the threshold still carries its original stage. In every stage, `objective_value` contains the requested objective. [Optuna TPE sampler](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html)

More iterations or trees generally increase training time. Deeper trees and
larger ensembles increase memory use. Worker count changes concurrency, memory
per worker and coordination costs.

## Metrics, selection and migration

For m in ks, auc and gini, m_train, m_cv and m_oot denote in-sample, mean
held-out fold, and tuning validation performance. KS and AUC range from 0 to 1,
Gini from -1 to 1. shift_ks_train_oot = ks_oot - ks_train and
abs_shift_ks_train_oot = abs(ks_oot - ks_train). Substitute cv for train or
auc/gini for ks. Signed shifts range from -1 to 1 for KS/AUC and -2 to 2
for Gini. Absolute shifts range from zero to the corresponding maximum.

| Measurement | KS | AUC | Gini |
| --- | --- | --- | --- |
| Training | `ks_train` | `auc_train` | `gini_train` |
| Held-out CV mean | `ks_cv` | `auc_cv` | `gini_cv` |
| Validation | `ks_oot` | `auc_oot` | `gini_oot` |
| Signed change from train | `shift_ks_train_oot` | `shift_auc_train_oot` | `shift_gini_train_oot` |
| Absolute gap from train | `abs_shift_ks_train_oot` | `abs_shift_auc_train_oot` | `abs_shift_gini_train_oot` |
| Signed change from CV | `shift_ks_cv_oot` | `shift_auc_cv_oot` | `shift_gini_cv_oot` |
| Absolute gap from CV | `abs_shift_ks_cv_oot` | `abs_shift_auc_cv_oot` | `abs_shift_gini_cv_oot` |

A negative signed shift indicates lower validation performance. An absolute shift measures magnitude in either direction.

### Legacy aliases

Historical inputs still work. For report or CSV lookup use
`row[resolve_metric(old_name)]` with `from brainmodelkit.optimization import resolve_metric`.
Bare metric names mean CV. Old train_m/cv_m/oot_m map to m_train/m_cv/m_oot.
m_shift and cv_oot_m_shift mean shift_m_cv_oot. Old reference_oot_m_abs_shift
and reference_oot_m_shift map to abs_shift_m_reference_oot and shift_m_reference_oot.
`value` and `parameters` map to the report fields `objective_value` and `params`. Optuna trial.value retains its meaning.
best_value and best_objective_value both report the selected objective.
Reports contain one canonical column per metric and one selected row.
Pandas returns a DataFrame, Spark a list of dicts. CSV params is JSON.

A residual is observed minus limit for <= and limit minus observed for >=.
Violation is max(0, residual). Both Optuna APIs receive signed residuals for
constrained sampling. Optuna 5+ exposes Trial.set_constraint(key, value). Earlier
versions use the sampler constraints_func callback.
[Optuna Trial](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.trial.Trial.html)

## Estimator compatibility

| Model | pandas | Spark |
| --- | --- | --- |
| [logistic_regression](models.md#logistic-regression) | sklearn, C/max_iter | Spark ML, regParam/maxIter |
| [decision_tree](models.md#decision-tree) | DecisionTreeClassifier, max_depth | DecisionTreeClassifier, maxDepth |
| [random_forest](models.md#random-forest) | RandomForestClassifier, n_estimators | RandomForestClassifier, numTrees |
| [gradient_boosting](models.md#gradient-boosting) | GradientBoostingClassifier, learning_rate | GBTClassifier, stepSize |
| [lightgbm](models.md#lightgbm) | native LGBMClassifier | SparkLightGBM or SynapseML, also accepts lgbm |
| [Custom object](models.md#custom-classifiers-and-pipelines) | cloneable classifier or sklearn Pipeline with classes_ and predict_proba. Use step__parameter for pipelines. XGBClassifier and CatBoostClassifier use this object route. | Copyable Spark classifier exposing featuresCol, labelCol, probabilityCol, predictionCol and rawPredictionCol. |

Feature missing-value handling depends on the estimator and library version.
Use fold-fitted imputation when needed. Spark's default VectorAssembler rejects
null/NaN scalar inputs. Infinite values can fail during fitting or scoring.
Consult [model parameter examples](models.md) for backend-specific options.

## Search spaces

See [models and hyperparameters](models.md) for each supported model,
including SparkLightGBM, SynapseML, and pandas parameter names.

Use `[minimum, maximum]` intervals in `search_space`:

```python
search_space = {"min_data_in_leaf": [200, 1000], "num_leaves": [15, 63]}
```

Two integer bounds sample integers throughout the inclusive interval, so
`[200, 1000]` can produce 537. If either bound is a float, the optimizer samples
a float, for example `"learning_rate": [0.01, 0.1]`. Bounds must be finite,
numeric, and ordered. Use `{"maxIter": [100]}` to explicitly fix the Spark logistic regression iteration limit. This setting belongs to the estimator. Single-value lists also
accept strings, booleans, or `None`, for example `["gini"]`, `[True]`, or
`[None]`. Empty lists, lists with more than two elements, non-finite numbers,
and non-numeric interval bounds are rejected, except for two boolean choices.
Use `[False, True]` (or `[True, False]`) to sample a boolean categorically on
both backends. Mixed boolean/numeric pairs such as `[False, 1]` are rejected. Equal numeric bounds remain
accepted for compatibility; prefer `[value]` for fixed settings. This replaces the earlier candidate-list interpretation.

A callable that uses Optuna suggestion methods exposes those choices to the sampler. A callable that chooses a value independently bypasses sampler guidance for that parameter. Sampling is linear by default. A callable such as `{"max_depth": lambda trial: trial.number + 1}` returns the actual estimator value. Dictionary ranges remain
supported: use `{"type": "float", "low": 0.001, "high": 10.0, "log": True}`
for logarithmic sampling. For discrete choices, use an explicit dictionary such
as `{"type": "categorical", "choices": ["gini", "entropy"]}`.
Optuna samples within the trial budget; it does not guarantee every value or
combination is tested. `best_params` contains chosen scalar values for refitting.

## Installation and backend requirements

Both backends use Optuna on the driver. Install the extra for the backend you use. For notebooks, run the command with
the kernel interpreter (or use %pip in the active kernel).

```sh
python -m pip install "brainmodelkit[pandas,optimization]"
python -m pip install "brainmodelkit[pyspark,optimization]"
# From GitHub main
python -m pip install "brainmodelkit[pandas,optimization] @ git+https://github.com/Celso-RQ-Valle/BrainModelKit.git@main"
python -m pip install "brainmodelkit[pyspark,optimization] @ git+https://github.com/Celso-RQ-Valle/BrainModelKit.git@main"
```

On managed Spark with the backend already provisioned, install only
`python -m pip install "brainmodelkit[optimization]"` in the driver environment.
Keep the platform's Spark distribution. See the LightGBM runtime requirements below.
For import errors, check the exact missing module in the traceback,
`python -m pip show brainmodelkit optuna`, `python -m pip check`, and
`brainmodelkit.__file__` in the failing interpreter. Restart existing notebook
kernels after upgrades. The installed release and a main-branch checkout can
differ even when the package version string matches. The archived 0.1.0 wheel
lacks the optimization namespace entirely. On a clean bare wheel, both optimizer
entry points import without the backend or Optuna installed. Calling either
entry point then names the matching installation command. If Optuna itself
imports a missing dependency, its original exception identifies that dependency.

## Spark LightGBM

`train_model`, `cross_validate`, and `optimize` accept
`lgbm_backend="default"` (SparkLightGBM) or `"synapseml"`. It is an execution
choice, never a model hyperparameter: do not put it in `model_params` or
`search_space`. `model="lightgbm"` and Spark's alias `model="lgbm"` both work.
The same backend and parameters are used for CV, full-training metric
evaluation, and final refitting. Pandas continues using native `LGBMClassifier`;
custom Spark estimators continue to be copied and configured normally.

For an existing managed Spark installation:

```bash
pip install "brainmodelkit[sparklightgbm,optimization]"
# Or explicitly choose SynapseML:
pip install "brainmodelkit[synapseml,optimization]"
```

SparkLightGBM 0.9.2 uses `LightGBMClassifier(features_col=..., label_col=...,
**native_lightgbm_parameters)`, including `num_iterations`, `learning_rate`,
`num_leaves`, and `num_workers`. SynapseML uses its own Spark parameter names,
such as `numIterations`, `learningRate`, and `numLeaves`, and requires matching
JVM artifacts configured before Spark starts. Missing dependencies never cause
an automatic backend switch. See the verified
[SparkLightGBM public API](https://pypi.org/project/sparklightgbm/0.9.2/).

SparkLightGBM requires classic Spark with RDD/barrier access and the Python
package, NumPy, and compatible native LightGBM installed on **every executor**.
Spark Connect is unsupported. Its automatic `num_workers=None` uses one worker
on local Spark, collecting training data into driver NumPy arrays. Set
`num_workers>1` for distributed native training; each worker shard must fit in
executor memory and barrier tasks need concurrent slots and reachable ports.
Match `num_threads` to executor CPU allocation. BrainModelKit does not collect
Spark data into pandas.

On Windows with Python 3.13.16, the SparkLightGBM optimization test encountered
a Python worker socket failure with Spark 4.0.2 and passed with Spark 4.0.3.
The native Spark ML optimizer tests passed with 4.0.2 in the same environment.
For managed clusters, check the provider's supported Python/Spark combination.
[Apache Spark worker issue](https://issues.apache.org/jira/browse/SPARK-53759)

BrainModelKit adapts the bridge to a Python Spark ML stage and converts its
probability/raw-score arrays to Spark vectors. Class-1 probability is `score`.
Returned pipelines accept raw feature columns. Folder persistence uses the
normal Spark `PipelineModel` writer/reader, embedding native LightGBM text and
bridge metadata; BrainModelKit and SparkLightGBM must be importable when loading.
The upstream native model alone is not a Spark pipeline. The adapter implements
Spark ML readable/writable interfaces, so the existing folder and MLflow Spark
persistence paths can save the Python pipeline. Both require a working Hadoop
filesystem (including MLflow's DFS staging). For loading in another environment,
install the BrainModelKit version containing this adapter plus SparkLightGBM
and compatible LightGBM on the driver and executors; MLflow dependency inference
alone cannot guarantee executor dependencies.
