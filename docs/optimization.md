# Optimize hyperparameters

<a id="hyperparameter-optimization"></a>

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

## Minimal search

Use development training and a separate tuning validation frame. Reserve a later
temporal holdout for final evaluation. Use predetermined features in this example.

```python
from brainmodelkit.optimization.pandas import optimize

space = {"C": [0.01, 1.0]}
# For Spark use the following two lines instead:
# from brainmodelkit.optimization.pyspark import optimize
# space = {"regParam": [0.01, 1.0]}
args = (df_train, validation_df, "target", features, "logistic_regression", space)
result = optimize(*args, n_trials=3, cv=2)
print(result.best_params, result.best_objective_value)
```

## Optional constraint

```python
result = optimize(
    *args,
    objective_metric="auc_oot",
    target_metric="abs_shift_ks_train_oot",
    target_limit=0.05,
    target_operator="<=",
    n_trials=20,
    cv=3,
)
```

## Advanced configuration

```python
result = optimize(
    *args,
    objective_metric="abs_shift_auc_cv_oot",
    direction="minimize",
    metrics=("auc",),
    target_metric="auc_oot",
    target_operator=">=",
    target_limit=0.75,
    n_trials=20,
    cv=3,
    random_state=7,
    study_name="stability",
    save_trials_path="reports/trials.csv",
)
```

## Save and compare trials

```python
row = result.selected_record
print(row["trial"], row["objective_metric"], row["objective_value"], row["direction"])
if result.constraint_satisfied is False:
    fallback_model = result.best_model  # Available for inspection or explicit use.
    print(
        "No feasible trial.",
        row["constraint_metric"],
        row["constraint_operator"],
        row["constraint_limit"],
        "observed",
        row["constraint_observed"],
        "violation",
        row["constraint_violation"],
    )
else:
    print("Unconstrained" if result.constraint_satisfied is None else "Target met")
    accepted_model = result.best_model
```

Each trial fits one model per CV fold and one on all training rows to score
training and validation. After selection, one final fit on **train_df alone**
produces best_model. An OOT objective or constraint uses oot_df for selection.
Fit learned preprocessing and feature selection inside each CV training fold.
Optimization always uses stratified CV. Standalone pandas temporal CV uses
expanding splits. Spark time_series uses complementary date blocks, which can
include future training rows. Optimize exposes no arbitrary temporal, group or
fold callbacks. [Cross-validation](model_selection.md)

## Parameters

| Parameter | Required or default | Type, interpretation, cost and example |
| --- | --- | --- |
| train_df | Required | Backend DataFrame with binary 0/1 target and both classes. Used for every fit, e.g. April accounts. |
| oot_df | Required | Same backend, features and binary target, both classes. Scored each trial, e.g. May accounts. |
| target_col | Required | String naming the label, e.g. "target". |
| feature_cols | Required | Nonempty sequence of distinct column names excluding target, e.g. ["income"]. Wider inputs increase fit cost. |
| model | Required | Registered string or compatible estimator object, e.g. "logistic_regression". See matrix below. |
| search_space | Required | Nonempty dict of estimator parameters, e.g. {"C": [0.1, 1.0]}. See search spaces below. |
| objective_metric | "ks" | String, canonical default ks_cv. objective_value equals this metric, e.g. auc_oot. |
| direction | "maximize" | "maximize" or "minimize", e.g. minimize an absolute shift. |
| target_metric | None | Optional metric name, e.g. abs_shift_ks_train_oot. Supply the three target settings together. |
| target_operator | None | "<=" or ">=", inclusive. Equality is feasible. |
| target_limit | None | Finite decimal number. 0.05 for an absolute KS gap means five percentage points. Relative change, PSI and VDI are different measures. Impossible finite limits are evaluated literally and can leave every candidate infeasible. |
| n_trials | 50 | Positive integer trial budget, e.g. 20. Sampling need not exhaust the space or reach feasibility. |
| cv | 5 | Integer >=2, e.g. 3. Each class needs enough training rows for every validation fold. |
| metrics | ("ks", "auc", "gini") | Sequence of base metric names including those needed for objective and constraint, e.g. ("auc",). Extra metrics can add scoring and Spark aggregation work. |
| random_state | 42 | Integer seed, e.g. 7, for sampling and fold assignment and supported estimator defaults. |
| study_name | None | Optional string, e.g. "stability". Optuna otherwise generates a name. |
| save_trials_path | None | Local driver CSV path, e.g. "reports/trials.csv". Creates parents and overwrites after selection. |
| save_as | None | "folder", "mlflow" or "none". Defaults to folder when save_path is supplied, otherwise none. Persistence adds I/O and MLflow requires its runtime. |
| save_path | None | Optional model destination string, e.g. "model.pkl" for pandas folder persistence. Uses training persistence semantics. |
| n_tiles | 10 | Spark only, integer >=2, e.g. 20 score buckets for approximate metrics. Affects aggregation and resolution. |
| lgbm_backend | "default" | Spark LightGBM selector, "default" or "synapseml". Example and resource requirements below. |

Objective, direction, seed, study name and constraint settings do not add fits.
They control sampling, ranking or metadata. Saving adds driver or model I/O.

Approximate fit count for a completed search is `n_trials * (cv + 1) + 1`.
Twenty trials with three folds require 81 fits plus predictions and aggregation.
A constrained search uses one random startup trial. With a budget of one, only
that trial runs. From the second proposal, constrained TPE builds its preferred
sample group from feasible trials ranked by requested objective, filling any
remaining places with the smallest violations. Until the first feasible result,
only violation determines that ordering. Once feasible, a smaller already-acceptable
gap gives no advantage over a better objective. TPE can still explore infeasible
configurations. A callable that chooses its own values bypasses sampler guidance
unless it calls Optuna's suggestion methods.

The report labels each constrained proposal with its phase at sampling time:
`startup`, `feasibility`, or `constrained_objective`. One study retains every
observation and uses exactly the requested trial budget on a successful run;
the first feasible observation does not trigger a restart or early stop.
Unconstrained searches report `objective` and keep TPE's ten startup trials.
All trial values are the requested objective throughout.
[Optuna TPE sampler](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html)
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

Historical inputs still work. For report or CSV lookup use
`row[resolve_metric(old_name)]` with `from brainmodelkit.optimization import resolve_metric`.
Bare metric names mean CV. Old train_m/cv_m/oot_m map to m_train/m_cv/m_oot.
m_shift and cv_oot_m_shift mean shift_m_cv_oot. Old reference_oot_m_abs_shift
and reference_oot_m_shift map to abs_shift_m_reference_oot and shift_m_reference_oot.
value maps to objective_value. Optuna trial.value retains its meaning.
best_value and best_objective_value both report the selected objective.
Reports contain one canonical column per metric and one selected row.
Pandas returns a DataFrame, Spark a list of dicts. CSV params is JSON.

A residual is observed minus limit for <= and limit minus observed for >=.
Violation is max(0, residual). Both Optuna APIs receive signed residuals for
constrained sampling. Optuna 5+ exposes Trial.set_constraint(key, value). Earlier
versions use the sampler constraints_func callback.
[Optuna Trial](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.trial.Trial.html)

Without a constraint, the report uses zero residual and violation and marks every
completed candidate feasible. The result-level constraint_satisfied is None.
Feasible trials rank first, then objective in the requested
direction. If none qualify, a warning identifies the least violation, with
objective then earliest trial breaking ties. The selected row, parameters, model,
saved model and objective all follow this ranking. The fallback remains infeasible.
For example, a KS gap of 0.06639637218453487 exceeds 0.05 by
0.016396372184534866 even if validation AUC is 0.7745803357314148. Trial 1 in the reported run
is the fallback: a 6.64 percentage-point gap against a 5-point limit, leaving
1.64 percentage points of violation.

## Estimator compatibility

| Model | pandas | Spark |
| --- | --- | --- |
| logistic_regression | sklearn, C/max_iter | Spark ML, regParam/maxIter |
| decision_tree, random_forest, gradient_boosting | sklearn tree/ensemble | Spark ML tree/RF/GBT |
| lightgbm | native LGBMClassifier | SparkLightGBM or SynapseML, also accepts lgbm |
| Custom object | cloneable classifier or sklearn Pipeline with classes_ and predict_proba. Use step__parameter for pipelines. XGBClassifier and CatBoostClassifier use this object route. | Copyable Spark classifier exposing featuresCol, labelCol, probabilityCol, predictionCol and rawPredictionCol. |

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
numeric, and ordered. Use `[100]` to fix a parameter. Single-value lists also
accept strings, booleans, or `None`, for example `["gini"]`, `[True]`, or
`[None]`. Empty lists, lists with more than two elements, non-finite numbers,
and non-numeric interval bounds are rejected, except for two boolean choices.
Use `[False, True]` (or `[True, False]`) to sample a boolean categorically on
both backends. Mixed boolean/numeric pairs such as `[False, 1]` are rejected. Equal numeric bounds remain
accepted for compatibility; prefer `[value]` for fixed settings. This replaces the earlier candidate-list interpretation.

Sampling is linear by default. A callable such as `{"max_depth": lambda trial: trial.number + 1}` returns the actual estimator value. Dictionary ranges remain
supported: use `{"type": "float", "low": 0.001, "high": 10.0, "log": True}`
for logarithmic sampling. For discrete choices, use an explicit dictionary such
as `{"type": "categorical", "choices": ["gini", "entropy"]}`.
Optuna samples within the trial budget; it does not guarantee every value or
combination is tested. `best_params` contains chosen scalar values for refitting.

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
