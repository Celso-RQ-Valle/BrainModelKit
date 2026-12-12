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
| Spark | Spark DataFrames and native distributed operations; individual algorithms have driver/worker limits. | [Spark guide](docs/modeling-journeys.md#spark-guide) |
| pandas | In-memory pandas DataFrames and scikit-learn-compatible models. | [pandas guide](docs/modeling-journeys.md#pandas-guide) |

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
    run_name="first_model",  # Required: run name (str). No default.
    target_col="target",  # Required: 0/1 label column name (str). No default.
    feature_cols=feature_cols,  # Required: ordered predictors (list[str]). No default.
    df_train=df_train,  # Required: labeled fitting rows (pd.DataFrame). No default.
    df_oot=df_oot,  # Required: later labeled evaluation rows (pd.DataFrame). No default.
    save_model_to="none",  # Optional: destination (str: folder, mlflow, none). Default="folder".
)
print(result.metrics)  # Dictionary with oot_ks, oot_auc and oot_gini.
print(result.oot_predictions[["balance", "target", "score"]])  # score = P(target=1)
```

Training defaults to logistic regression. The [pandas training examples](docs/modeling-journeys.md#pandas-train)
and [Spark training examples](docs/modeling-journeys.md#spark-train) show how to
choose estimator settings directly or tune them on a separate validation period.

## Contents

- [Use a fitted or saved model](#use-a-fitted-or-saved-model)
  - [Local model workflow](#local-model-workflow)
  - [Native models, callables and optional MLflow](#native-models-callables-and-optional-mlflow)
  - [Model support](#model-support)
  - [Execution environments](#execution-environments)
- [Custom feature quickstart](#custom-feature-quickstart)
- [Backend modeling workflows](#modeling-workflows)
- [External dataframe validation](#external-dataframe-validation)
- [Reference and troubleshooting](#reference-and-troubleshooting)
- [Project information](#project-information)

## Use a fitted or saved model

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
    run_name="demo",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    model="logistic_regression",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    save_model_to="folder",  # Optional: artifact destination (folder, mlflow or none) (Literal['folder', 'mlflow', 'none']). Default="folder".
    model_format="joblib",  # Optional: folder serialization format (str | None). Default=None.
    output_dir=folder.name,  # Optional: parent directory for saved run artifacts (str). Default='training_runs'.
)
direct = PredictionPipeline(
    model=trained,  # Required: fitted predictor, TrainingResult or ArtifactSpec. No default.
)
held_out = direct.transform(
    df=df_calibration,  # Required: input rows for this operation (pd.DataFrame). No default.
)
calibrator = LogisticCalibrator().fit(
    df=held_out,  # Required: input rows for this operation (pd.DataFrame). No default.
    input_col="event_probability",  # Optional: input score or probability column (str). Default='score'.
    target_col="target",  # Optional: binary label column (0/1 in these examples) (str). Default='target'.
)
artifact = ArtifactSpec(
    path=trained.model_uri,  # Required: artifact location (str | Path). No default.
    format="joblib",  # Required: artifact serialization format (str). No default.
)
workflow = PredictionPipeline(
    model=artifact,  # Required: fitted predictor, TrainingResult or ArtifactSpec. No default.
    calibrator=calibrator,  # Optional: optional fitted or manually specified LogisticCalibrator (LogisticCalibrator | None). Default=None.
    score_aligner=ScoreAligner(
        score_min=300,  # Optional: lower endpoint of score scale (float). Default=0.0.
        score_max=850,  # Optional: upper endpoint of score scale (float). Default=1000.0.
    ),  # Optional: score aligner (ScoreAligner | None). Default=None.
)
scored = workflow.transform(
    df=df_oot,  # Required: input rows for this operation (pd.DataFrame). No default.
)
np.testing.assert_allclose(
    scored.event_probability,
    direct.predict(
        df=df_oot,  # Required: frame (pd.DataFrame). No default.
    ),
)
bundle = Path(folder.name) / "workflow"
save_workflow(
    path=bundle,  # Required: artifact or configuration location (str or Path). No default.
    workflow=workflow,  # Required: fitted prediction workflow (PredictionPipeline). No default.
    format="joblib",  # Optional: explicit serialization format. Use the format written by the saving operation (str). Default=None.
)
restored = load_workflow(
    path=bundle,  # Required: artifact or configuration location (str or Path). No default.
    format="joblib",  # Required: explicit serialization format. Use the format written by the saving operation (str). No default.
)
explanation = ModelExplainer(
    model=restored,  # Required: fitted predictor, TrainingResult or ArtifactSpec. No default.
    df_reference=df_train,  # Required: background (pd.DataFrame). No default.
    target="business_score",  # Optional: target (str). Default='raw'.
    method="permutation",  # Optional: method (str). Default='optimized'.
    max_background=8,  # Optional: maximum number of sampled reference rows (int). Default=100.
    max_evals=9,  # Optional: evaluation budget for permutation explanations (int). Default=501.
)
result = explanation.explain(
    df=scored.head(
        2
    ),  # Required: input rows for this operation (pd.DataFrame). No default.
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
        ),  # Required: fitted predictor, TrainingResult or ArtifactSpec. No default.
        feature_cols=feature_cols,  # Optional: unique predictor names in model input order (list[str] | None). Default=None.
        class_labels=list(
            fitted.classes_
        ),  # Optional: classes in model output order (sequence). Default=None.
        event_label=1,  # Optional: class value treated as the event (int). Default=None.
    )
    np.testing.assert_allclose(
        native.predict(
            df=df_oot,  # Required: frame (pd.DataFrame). No default.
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
    model=None,  # Required: use None for the custom callable defined above. No default.
    feature_cols=feature_cols,  # Optional: unique predictor names in model input order (list[str] | None). Default=None.
    prediction_callable=probability,  # Optional: function producing predictions on ordered inputs (callable). Default=None.
)
explained = ModelExplainer(
    model=custom,  # Required: fitted predictor, TrainingResult or ArtifactSpec. No default.
    df_reference=df_train,  # Required: background (pd.DataFrame). No default.
    target="event_probability",  # Optional: target (str). Default='raw'.
    method="permutation",  # Optional: method (str). Default='optimized'.
    max_background=8,  # Optional: maximum number of sampled reference rows (int). Default=100.
    max_evals=9,  # Optional: evaluation budget for permutation explanations (int). Default=501.
)
print(
    explained.explain(
        df=df_oot.head(
            1
        ),  # Required: input rows for this operation (pd.DataFrame). No default.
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
        ),  # Required: fitted predictor, TrainingResult or ArtifactSpec. No default.
    )
    np.testing.assert_allclose(
        tracked.predict(
            df=df_oot,  # Required: frame (pd.DataFrame). No default.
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
    df_base=df_base,  # Required: dated measurement history (pd.DataFrame). No default.
    df_spine=df_spine,  # Required: entities and reference dates to enrich (pd.DataFrame). No default.
    key_cols=[
        "customer_id",
        "account_id",
    ],  # Required: entity identifier column names (str | Sequence[str]). No default.
    value_cols=[
        "used_balance",
        "credit_limit",
        "total_balance",
        "total_utilization",
    ],  # Required: numeric measurement names, including any requested computed columns (str | Sequence[str]). No default.
    create_cols=create_cols,  # Optional: map a new measurement name to a row-level arithmetic expression over source columns (dict | None). Default=None.
    nullable=False,  # Optional: missing-value policy for temporal feature construction. See the temporal guide (bool). Default=True.
    relative_historico=True,  # Optional: include derived differences, ratios and other relationship features (bool). Default=False.
    **feature_options,
)
default = build_features(
    df_base=df_base,  # Required: dated measurement history (pd.DataFrame). No default.
    df_spine=df_spine,  # Required: entities and reference dates to enrich (pd.DataFrame). No default.
    key_cols=[
        "customer_id",
        "account_id",
    ],  # Required: entity identifier column names (str | Sequence[str]). No default.
    value_cols=[
        "used_balance",
        "credit_limit",
    ],  # Required: numeric measurement names, including any requested computed columns (str | Sequence[str]). No default.
    create_cols=None,  # Optional: map a new measurement name to a row-level arithmetic expression over source columns (dict | None). Default=None.
    nullable=True,  # Optional: missing-value policy for temporal feature construction. See the temporal guide (bool). Default=True.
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

## Modeling workflows

### Spark guide

- <a id="spark-install-and-diagnose"></a>[Spark install and diagnose](docs/modeling-journeys.md#spark-install-and-diagnose)
- <a id="spark-prepare-data"></a>[Spark prepare data](docs/modeling-journeys.md#spark-prepare-data)
- <a id="spark-features"></a>[Spark features](docs/modeling-journeys.md#spark-features)
- <a id="spark-build-features"></a>[Spark build features](docs/modeling-journeys.md#spark-build-features)
- <a id="spark-feature-selection"></a>[Spark feature selection](docs/modeling-journeys.md#spark-feature-selection)
- <a id="spark-optimize-hyperparameters"></a>[Spark optimize hyperparameters](docs/modeling-journeys.md#spark-optimize-hyperparameters)
- <a id="example-1-traditional-hyperparameter-optimization"></a>[Example 1. Traditional hyperparameter optimization](docs/modeling-journeys.md#example-1-traditional-hyperparameter-optimization)
- <a id="example-2-feasibility-first-constrained-optimization"></a>[Example 2. Feasibility-first constrained optimization](docs/modeling-journeys.md#example-2-feasibility-first-constrained-optimization)
- <a id="spark-train"></a>[Spark train](docs/modeling-journeys.md#spark-train)
- <a id="manually-specified-hyperparameters"></a>[Manually specified hyperparameters](docs/modeling-journeys.md#manually-specified-hyperparameters)
- <a id="hyperparameters-selected-by-optimization"></a>[Hyperparameters selected by optimization](docs/modeling-journeys.md#hyperparameters-selected-by-optimization)
- <a id="spark-evaluate-metrics"></a>[Spark evaluate metrics](docs/modeling-journeys.md#spark-evaluate-metrics)
- <a id="spark-analyze-segments"></a>[Spark analyze segments](docs/modeling-journeys.md#spark-analyze-segments)
- <a id="spark-calibration-and-score-alignment"></a>[Spark calibration and score alignment](docs/modeling-journeys.md#spark-calibration-and-score-alignment)
- <a id="spark-explain-predictions"></a>[Spark explain predictions](docs/modeling-journeys.md#spark-explain-predictions)
- <a id="spark-save-load-and-score"></a>[Spark save, load, and score](docs/modeling-journeys.md#spark-save-load-and-score)

### pandas guide

- <a id="pandas-install-and-diagnose"></a>[pandas install and diagnose](docs/modeling-journeys.md#pandas-install-and-diagnose)
- <a id="pandas-prepare-data"></a>[pandas prepare data](docs/modeling-journeys.md#pandas-prepare-data)
- <a id="pandas-features"></a>[pandas features](docs/modeling-journeys.md#pandas-features)
- <a id="pandas-build-features"></a>[pandas build features](docs/modeling-journeys.md#pandas-build-features)
- <a id="pandas-feature-selection"></a>[pandas feature selection](docs/modeling-journeys.md#pandas-feature-selection)
- <a id="pandas-optimize-hyperparameters"></a>[pandas optimize hyperparameters](docs/modeling-journeys.md#pandas-optimize-hyperparameters)
- <a id="example-1-traditional-hyperparameter-optimization-1"></a>[Example 1. Traditional hyperparameter optimization](docs/modeling-journeys.md#example-1-traditional-hyperparameter-optimization-1)
- <a id="example-2-feasibility-first-constrained-optimization-1"></a>[Example 2. Feasibility-first constrained optimization](docs/modeling-journeys.md#example-2-feasibility-first-constrained-optimization-1)
- <a id="pandas-train"></a>[pandas train](docs/modeling-journeys.md#pandas-train)
- <a id="manually-specified-hyperparameters-1"></a>[Manually specified hyperparameters](docs/modeling-journeys.md#manually-specified-hyperparameters-1)
- <a id="hyperparameters-selected-by-optimization-1"></a>[Hyperparameters selected by optimization](docs/modeling-journeys.md#hyperparameters-selected-by-optimization-1)
- <a id="pandas-evaluate-metrics"></a>[pandas evaluate metrics](docs/modeling-journeys.md#pandas-evaluate-metrics)
- <a id="pandas-analyze-segments"></a>[pandas analyze segments](docs/modeling-journeys.md#pandas-analyze-segments)
- <a id="pandas-calibration-and-score-alignment"></a>[pandas calibration and score alignment](docs/modeling-journeys.md#pandas-calibration-and-score-alignment)
- <a id="pandas-explain-predictions"></a>[pandas explain predictions](docs/modeling-journeys.md#pandas-explain-predictions)
- <a id="pandas-save-load-and-score"></a>[pandas save, load, and score](docs/modeling-journeys.md#pandas-save-load-and-score)
- <a id="build-feature-parameters"></a>[Build feature parameters](docs/modeling-journeys.md#build-feature-parameters)
- <a id="pandas-validate-and-optimize"></a>[Pandas validate and optimize](docs/modeling-journeys.md#pandas-validate-and-optimize)
- <a id="spark-validate-and-optimize"></a>[Spark validate and optimize](docs/modeling-journeys.md#spark-validate-and-optimize)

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
Feature engineering: [Spark](docs/modeling-journeys.md#spark-build-features), [pandas](docs/modeling-journeys.md#pandas-build-features),
[full contract](docs/temporal.md).

## Project information

- [Development and contribution](CONTRIBUTING.md), [development commands and notebooks](docs/project.md#development).
- [Project layout](docs/project.md#project-layout), [changelog](CHANGELOG.md), [security policy](SECURITY.md).
- [MIT License](LICENSE).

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
    df_sent=df_sent,  # Required: submitted rows with the matching keys (DataFrame). No default.
    df_received=df_received,  # Required: returned rows with matching keys, cohort date and numeric score (DataFrame). No default.
    key_cols=[
        "customer_id",
        "reference_date",
    ],  # Required: entity identifier column names (list[str]). No default.
    date_col="reference_date",  # Required: name of the date column in the input frame (str). No default.
    score_col="bureau_score",  # Required: numeric score column name (str). No default.
)

report = validate_external_dataframe(
    df_sent=df_sent,  # Required: submitted rows with the matching keys (DataFrame). No default.
    df_received=df_received,  # Required: returned rows with matching keys, cohort date and numeric score (DataFrame). No default.
    key_cols=[
        "customer_id",
        "reference_date",
    ],  # Required: entity identifier column names (list[str]). No default.
    date_col="reference_date",  # Required: name of the date column in the input frame (str). No default.
    score_col="bureau_score",  # Required: numeric score column name (str). No default.
    baseline="202601",  # Optional: reference cohort as YYYYMM; omission chooses the earliest valid received month (str | None). Default=None.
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
