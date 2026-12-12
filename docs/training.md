# Training, model formats, and persistence reference

[Documentation home](README.md) ? [Modeling journeys](../README.md)

These retained examples are **standalone alternatives**, not consecutive cells.
Define the inputs named in each example. A random split called `df_oot` in an API
example is a holdout, not a chronological out-of-time evaluation. Never use a
final OOT period to select features or tune configurations.

- [Spark training module](#spark-training-module)
- [Pandas training module](#pandas-training-module)
- [Model Training](#model-training)

## Spark training module

`brainmodelkit.training.pyspark.train_model` fits a model, evaluates OOT rows,
and optionally scores unlabeled rows or saves artifacts. Pass raw numeric feature
columns and keep the evaluation data separate from training.

| Parameters | Meaning / expected result |
| --- | --- |
| `run_name`, `target_col`, `feature_cols` | Run identity, binary label, and ordered model inputs. |
| `df_train`, `df_oot` | Training data and held-out evaluation data for this backend. |
| `model`, `model_params` | Algorithm and its backend-specific estimator settings. |
| `df_scoring` | Optional additional rows; label not required. |
| `save_model_to`, `model_format`, `output_dir` | Persistence destination, folder format, and artifact directory; `save_model_to="none"` keeps the run in memory. |
| `analysis_cube` | Optional OOT breakdown columns for grouped diagnostics. |

Expected result: `TrainingResult` with the fitted `model`, scalar `metrics`
(`oot_ks`, `oot_auc`, `oot_gini`), `feature_importance`, `oot_predictions`, and
optional `scoring_predictions`. Prediction frames include `score`, the class-1
probability. See the [full parameter reference](../docs/training.md#training-parameter-reference),
[training outputs](../docs/training.md#training-outputs), and [persistence options](../docs/training.md#saving-trained-models).

### Spark training example

For chronological logistic regression, follow the [manual and optimized Spark training examples](modeling-journeys.md#spark-train). The random forest below illustrates a random holdout.

Follow the [PySpark installation requirements](../docs/setup.md#installation) first.

Import `train_model` and pass your Spark DataFrames. This complete example
generates sample data and trains a random forest:

```python
from pyspark.sql import SparkSession

from brainmodelkit.pyspark import simulate_credit_data
from brainmodelkit.training.pyspark import train_model

spark = SparkSession.builder.appName("BrainModelTraining").getOrCreate()
data, feature_cols = simulate_credit_data(
    spark_session=spark,  # Optional: existing Spark session. Omission obtains or creates a local session (SparkSession | None). Default=None.
    row_count=1000,  # Optional: number of synthetic credit records (int). Default=10000.
    feature_count=6,  # Optional: number of numeric predictors to generate (int). Default=20.
)
df_train, df_oot = data.randomSplit([0.75, 0.25], seed=42)

result = train_model(
    run_name="spark_random_forest",  # Required: name for this training or selection run (str). No default.
    target_col="default_flag",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    model="random_forest",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    model_params={
        "numTrees": 20,
        "maxDepth": 5,
        "seed": 42,
    },  # Optional: concrete estimator settings using backend-native names (dict). Default=None.
    df_scoring=df_oot.drop(
        "default_flag"
    ),  # Optional: rows with all predictors, label optional (DataFrame). Default=None.
    save_model_to="none",  # Optional: artifact destination (folder, mlflow or none) (Literal['folder', 'mlflow', 'none']). Default="folder".
    n_tiles=10,  # Optional: number of ordered score groups (int). Default=10.
)

print(result.metrics)  # oot_ks, oot_auc, oot_gini
print(result.output_dir)
result.scoring_predictions.select(*feature_cols, "score").show(5)

# The fitted pipeline includes feature assembly and accepts raw features.
result.model.transform(df_oot.drop("default_flag")).show(5)
```

#### Choosing the LightGBM backend

Pass `lgbm_backend` directly to `train_model()`, outside `model_params`.
`"default"` selects SparkLightGBM and is used when omitted; `"synapseml"`
explicitly selects SynapseML. See [Installation](../docs/setup.md#installation) and
[SynapseML setup](../docs/setup.md#synapseml-setup) for prerequisites.

Using the same data and features from the example above:

```python
# SparkLightGBM: native LightGBM parameter names.
result = train_model(
    run_name="spark_lightgbm",  # Required: name for this training or selection run (str). No default.
    target_col="default_flag",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    model="lightgbm",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    lgbm_backend="default",  # Optional: spark LightGBM implementation: default or synapseml (str). Default='default'.
    model_params={
        "num_iterations": 100,
        "learning_rate": 0.05,
    },  # Optional: concrete estimator settings using backend-native names (dict). Default=None.
    save_model_to="none",  # Optional: artifact destination (folder, mlflow or none) (Literal['folder', 'mlflow', 'none']). Default="folder".
)
```

```python
# SynapseML: Spark parameter names.
result = train_model(
    run_name="synapseml_lightgbm",  # Required: name for this training or selection run (str). No default.
    target_col="default_flag",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    model="lightgbm",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    lgbm_backend="synapseml",  # Optional: spark LightGBM implementation: default or synapseml (str). Default='default'.
    model_params={
        "numIterations": 100,
        "learningRate": 0.05,
    },  # Optional: concrete estimator settings using backend-native names (dict). Default=None.
    save_model_to="none",  # Optional: artifact destination (folder, mlflow or none) (Literal['folder', 'mlflow', 'none']). Default="folder".
)
```

The same selector works in PySpark `cross_validate()` and `optimize()`;
keep it outside `model_params` and optimization `search_space`. It does not
apply to pandas training. Missing dependencies do not switch the backend.

Spark KS/AUC use tile approximations controlled by `n_tiles` (at least 2).
Use numeric, non-null features. SparkLightGBM requires classic Spark;
Spark Connect is unsupported. Its local/single-worker mode uses driver memory;
set `num_workers>1` in `model_params` for distributed training. See
[backend runtime limitations](../docs/optimization.md#spark-lightgbm) for worker
memory and barrier execution requirements.

The SparkLightGBM adapter supports raw-feature pipelines, class-1 probabilities,
and Spark folder/MLflow persistence. Loading requires BrainModelKit and the
selected LightGBM backend in the target environment. Configure persistence
before choosing `save_model_to="folder"` or `"mlflow"` with either backend;
see [Spark on Windows](../docs/setup.md#spark-on-windows).

To execute the standalone example from the repository root:

```bash
python examples/training/spark_example.py
```

## Pandas training module

`brainmodelkit.training.pandas.train_model` fits a model, evaluates OOT rows,
and optionally scores unlabeled rows or saves artifacts. Pass raw numeric feature
columns and keep the evaluation data separate from training.

| Parameters | Meaning / expected result |
| --- | --- |
| `run_name`, `target_col`, `feature_cols` | Run identity, binary label, and ordered model inputs. |
| `df_train`, `df_oot` | Training data and held-out evaluation data for this backend. |
| `model`, `model_params` | Algorithm and its backend-specific estimator settings. |
| `df_scoring` | Optional additional rows; label not required. |
| `save_model_to`, `model_format`, `output_dir` | Persistence destination, folder format, and artifact directory; `save_model_to="none"` keeps the run in memory. |
| `analysis_cube` | Optional OOT breakdown columns for grouped diagnostics. |

Expected result: `TrainingResult` with the fitted `model`, scalar `metrics`
(`oot_ks`, `oot_auc`, `oot_gini`), `feature_importance`, `oot_predictions`, and
optional `scoring_predictions`. Prediction frames include `score`, the class-1
probability. See the [full parameter reference](../docs/training.md#training-parameter-reference),
[training outputs](../docs/training.md#training-outputs), and [persistence options](../docs/training.md#saving-trained-models).

### Pandas training example

For chronological logistic regression, follow the [manual and optimized Pandas training examples](modeling-journeys.md#pandas-train). The random forest below illustrates a random holdout.

Install the integration from your local clone:

```bash
python -m pip install -e ".[pandas]"
```

Import the Pandas version of `train_model` and pass Pandas DataFrames:

```python
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from brainmodelkit.training.pandas import train_model

X, y = make_classification(n_samples=500, n_features=6, random_state=42)
feature_cols = [f"feature_{i}" for i in range(6)]
data = pd.DataFrame(X, columns=feature_cols).assign(target=y)
df_train, df_oot = train_test_split(
    data,
    test_size=0.25,
    random_state=42,
    stratify=y,
)

result = train_model(
    run_name="pandas_random_forest",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    model="random_forest",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    model_params={
        "n_estimators": 50,
        "max_depth": 5,
        "random_state": 42,
    },  # Optional: concrete estimator settings using backend-native names (dict). Default=None.
    df_scoring=df_oot.drop(
        columns="target"
    ),  # Optional: rows with all predictors, label optional (DataFrame). Default=None.
    save_model_to="folder",  # Optional: artifact destination (folder, mlflow or none) (Literal['folder', 'mlflow', 'none']). Default="folder".
    model_format="pickle",  # Optional: folder serialization format (str | None). Default=None.
    output_dir="training_runs",  # Optional: parent directory for saved run artifacts (str). Default='training_runs'.
)

print(result.metrics)  # Exact oot_ks, oot_auc, oot_gini
print(result.output_dir)
print(result.scoring_predictions.head())

# Reuse the fitted estimator with the same features in the same order.
predicted_labels = result.model.predict(df_oot[feature_cols])
```

To execute the standalone example from the repository root:

```bash
python examples/training/pandas_example.py
```

## Model Training

Start with the [Spark training module](../docs/training.md#spark-training-module) or [Pandas training module](../docs/training.md#pandas-training-module).

### Overview

`train_model` provides a unified interface for training, evaluating, scoring,
and optionally persisting models. Choose the backend import for your DataFrames.

- `model`: which algorithm or estimator is trained.
- `save_model_to`: the persistence destination/mechanism:
  - `"folder"` (default): saves the fitted model and training artifacts in a run directory.
  - `"mlflow"`: logs the training run and model through MLflow.
  - `"none"`: keeps the trained model in memory without creating persistence artifacts.
- `model_format`: selects serialization for folder persistence only; ignored
  for MLflow and `"none"`.

The defaults are `save_model_to="folder"`, `model_format=None`, and
`output_dir="training_runs"`. For example, with Pandas data and LightGBM installed:

```python
from brainmodelkit.training.pandas import train_model

result = train_model(
    run_name="credit_model_v1",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    model="lightgbm",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
)
```

This implicitly uses `save_model_to="folder"` and saves a pickle model.

Pass `analysis_cube=["size", "segment", "date"]` to calculate grouped KS,
AUC, and Gini diagnostics from the OOT predictions. The cube is optional and
is kept separate from the scalar OOT metrics:

```python
result = train_model(
    run_name="credit_model_v1",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    analysis_cube=[
        "size",
        "segment",
        "date",
    ],  # Optional: analysis cube (str or list[str]). Default=None.
    save_model_to="none",  # Optional: artifact destination (folder, mlflow or none) (Literal['folder', 'mlflow', 'none']). Default="folder".
)
print(result.analysis_cube)
```

PySpark returns a Spark DataFrame and pandas returns a pandas DataFrame. Breakdown
columns must exist in the OOT frame and are never used to train the model.

### Supported Models

Both backends accept `model="logistic_regression"` (default), `"random_forest"`,
`"gradient_boosting"`, or `"lightgbm"`. Pass algorithm parameters in
`model_params` using the backend's native names, as shown above. You may also
pass a custom estimator instance through `model`; it must support probability
predictions. LightGBM is included in the Pandas extra.

Training labels must contain both classes, 0 and 1, and the target must not be
included in `feature_cols`. Preprocess your features before training. The examples
use random holdouts for demonstration; replace `df_oot` with a later-period
dataset for actual out-of-time evaluation.

### Saving Trained Models

The calls below use the Pandas feature selection quickstart's data and `target` label. For the
Spark feature selection quickstart, use its import and replace `"target"` with `"default_flag"`.
Choose one mode:

| `save_model_to` | Equivalent deprecated alias | Setup | Result location |
| --- | --- | --- | --- |
| `"folder"` (default) | `run_as="local"` | Writable folder; configured Hadoop for Spark writes | `output_dir`, `model_uri` |
| `"mlflow"` | `run_as="mlflow"` | MLflow extra and tracking/artifact access; Hadoop for Spark writes | `run_id`, `model_uri` |
| `"none"` | `run_as="none"` | Training backend only | All locations and run ID are `None` |

Options specific to another destination are ignored. In particular, MLflow
does not use `output_dir`, `model_format`, `save_path`, `save_format`,
`save_metadata` or Spark `overwrite`. `signature` is used only by MLflow.
Contradictory destination arguments still raise an error.

#### Folder

##### How to execute `run_as="local"`

Use `save_model_to="folder"` in the example below (recommended), or replace it
with `run_as="local"` in an existing notebook. Both perform the same operation.
Relative paths start at your script/notebook's working directory. `output_dir`
is a parent directory, not a model filename. Each execution gets a new run ID,
so rerunning does not replace the previous run. Read `result.model_uri` to
locate the actual saved model.

`save_model_to="folder"` saves under `output_dir` in a unique directory named
`<sanitized_run_name>_<run_id>`. The default root is `training_runs`.
Each run includes the model, `model_info.json`, `metrics.json`,
`feature_importance.csv`, and `metadata.json`.

```python
result = train_model(
    run_name="credit_folder",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    save_model_to="folder",  # Optional: artifact destination (folder, mlflow or none) (Literal['folder', 'mlflow', 'none']). Default="folder".
    output_dir="training_runs",  # Optional: parent directory for saved run artifacts (str). Default='training_runs'.
)
print(result.output_dir, result.model_uri)
```

#### MLflow

##### How to execute `run_as="mlflow"`

Use `save_model_to="mlflow"` below, or replace it with `run_as="mlflow"`.
First install the dependencies and configure tracking. For a remote server,
use `mlflow.set_tracking_uri("http://localhost:5000")` with your actual server
address and credentials. The example below uses local SQLite tracking.
Run `mlflow ui --backend-store-uri sqlite:///mlflow.db` in the same working
directory to inspect it, then open the URL printed by MLflow. SQLite stores
metadata; model files go to the experiment's artifact location.

Install the MLflow extra together with the backend you use:

```bash
python -m pip install "BrainModelKit[pyspark,mlflow]"
# or: python -m pip install "BrainModelKit[pandas,mlflow]"
```

Configure a tracking URI and experiment in a writable working directory:

```python
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("brainmodelkit-training")
result = train_model(
    run_name="credit_tracked",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    save_model_to="mlflow",  # Optional: artifact destination (folder, mlflow or none) (Literal['folder', 'mlflow', 'none']). Default="folder".
    signature=True,  # Optional: infer an MLflow model signature (bool). Default=False.
)
```

Both backends log their native MLflow flavor, parameters, finite metrics,
metadata tags, and the four report files under `training_report/`.
An existing active run causes a nested run. Temporary reports are removed after
upload. `result.model_uri` is `runs:/<run_id>/model`; `result.output_dir` is `None`.

##### Databricks Serverless / Shared Compute

Normal usage remains unchanged for local environments, Colab, and Spark setups
where MLflow already works without a DFS temporary directory:

```python
result = train_model(
    run_name="experiment",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    save_model_to="mlflow",  # Optional: artifact destination (folder, mlflow or none) (Literal['folder', 'mlflow', 'none']). Default="folder".
)
```

Databricks Serverless/shared compute may require a Unity Catalog Volume while
MLflow serializes Spark ML models. When MLflow reports that requirement, use
the Spark `train_model` parameter with the labeled Spark frames from the Spark training example (use its `default_flag` label):

```python
from brainmodelkit.training.pyspark import train_model

result = train_model(
    run_name="experiment",  # Required: name for this training or selection run (str). No default.
    target_col="default_flag",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    save_model_to="mlflow",  # Optional: artifact destination (folder, mlflow or none) (Literal['folder', 'mlflow', 'none']). Default="folder".
    mlflow_dfs_tmp="/Volumes/<catalog>/<schema>/<volume>/mlflow_tmp",  # Optional: distributed staging path for MLflow Spark saves (str | None). Default=None.
)
```

Alternatively, configure
`MLFLOW_DFS_TMP=/Volumes/<catalog>/<schema>/<volume>/mlflow_tmp` in your environment.
The optional parameter defaults to `None`, which leaves MLflow's existing
defaults/environment handling unchanged. An explicit value is passed only to
`mlflow.spark.log_model` as `dfs_tmpdir`; generic DFS paths are accepted without
requiring `/Volumes/`. This does not apply to Pandas/sklearn MLflow persistence.
BrainModelKit neither creates Unity Catalog volumes nor changes your storage,
Spark configuration, or environment variables.

#### No Persistence

##### How to execute `run_as="none"`

Use `save_model_to="none"` below, or replace it with `run_as="none"`.
Inspect `result.metrics` and use `result.model` for subsequent predictions.
The model exists only in the current session. All persistence options are
ignored, including `signature=True`; this mode does not import MLflow.

```python
result = train_model(
    run_name="experiment",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    save_model_to="none",  # Optional: artifact destination (folder, mlflow or none) (Literal['folder', 'mlflow', 'none']). Default="folder".
)
```

Training, evaluation, and optional scoring still run. No directories, model
files, or report artifacts are created, and no MLflow run is started or logged.
`result.output_dir`, `result.model_uri`, and `result.run_id` are `None`.

### Model Formats

For folder persistence, `model_format=None` resolves to `"pickle"` for Pandas
and `"spark"` for PySpark. Pandas also supports `joblib`, `cloudpickle`, `skops`,
`onnx`, and `native`. Spark supports its native pipeline format only.

```python
result = train_model(
    run_name="credit_joblib",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_oot,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    save_model_to="folder",  # Optional: artifact destination (folder, mlflow or none) (Literal['folder', 'mlflow', 'none']). Default="folder".
    model_format="joblib",  # Optional: folder serialization format (str | None). Default=None.
)
```

Joblib, cloudpickle, skops, and ONNX are separate optional persistence extras;
they are imported only when the corresponding format is requested.
Native serialization supports LightGBM, XGBoost, and CatBoost. ONNX requires a
supported skl2onnx converter and uses one training row to describe inputs.
Spark persistence requires a configured Spark/Hadoop environment.

`model_format` is used and validated only for folder persistence. MLflow manages
its own serialization; `none` does not serialize. Both ignore folder options.

### Training Outputs

`TrainingResult` exposes `model`, `metrics`, `feature_importance`,
`oot_predictions`, `scoring_predictions`, `save_model_to`, `model_format`,
`run_id`, `model_uri`, and `output_dir`. `model_format` is the resolved folder
format, or `None` for MLflow/no persistence. Prediction frames include `score`,
the probability of class 1; `scoring_predictions` is `None` without `df_scoring`.
Metrics are `oot_ks`, `oot_auc`, and `oot_gini`.

`model_info.json` records the model, run name/ID, target, features, and serializable
parameters. `metrics.json` stores metrics, with undefined values represented as
JSON null. `feature_importance.csv` contains native importances or signed
coefficients. `metadata.json` records versions, timestamp, destination, format,
framework, and model class. Persistence calculates no additional metrics.

### Loading Trained Models

```python
from brainmodelkit.persistence import load_model

model = load_model(
    path=result.model_uri,  # Required: artifact or configuration location (str or Path). No default.
    format="joblib",  # Optional: explicit serialization format. Use the format written by the saving operation (str). Default='pickle'.
)  # Match the saved format.
```

Use `format="mlflow"` for MLflow URIs. For Spark, pass `format="spark"` and
`model_class=pyspark.ml.PipelineModel`. Native models require their loader class;
LightGBM files use `model_class=lightgbm.Booster`, including sklearn wrapper saves.
ONNX loads as an `onnxruntime.InferenceSession` with its `run` API.
Formats are never guessed from filename extensions. Only load trusted artifacts
with pickle, joblib, cloudpickle, or MLflow; reviewed skops types can be passed
through `trusted=[...]`.

### Advanced Configuration

Pass backend-specific estimator options through `model_params` and optional
unlabeled data through `df_scoring`. Pandas custom estimators must be cloneable
and implement `predict_proba`; Spark estimators must expose standard probabilistic
classifier columns. Inputs are not modified.

`signature=True` applies only to MLflow and describes native prediction labels, not the
added score column. Spark `n_tiles` controls metric approximation and must be at
least 2. Spark `overwrite` is forwarded to its native writer; automatic run
directories remain unique.

### Training parameter reference

Both backends accept the following arguments unless marked Spark-only.
Arguments after `model` must be passed by keyword.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `run_name` | str | Yes | No default | Human-readable name. Folder names are sanitized and receive a unique ID; MLflow uses this as the run name. | `'final'` |
| `target_col` | str | Yes | No default | Label column in training/OOT, with non-null 0/1 values. Training must contain both classes. Never include it in features. | `'target'` |
| `feature_cols` | Sequence[str] | Yes | No default | Nonempty sequence of unique column names, in model input order. Must exist in all supplied frames. Preprocess before training; Spark requires numeric, non-null inputs. | `["income", "age"]` |
| `df_train` | DataFrame | Yes | No default | Labeled development DataFrame used to fit. Its backend must match the import. | `df_development` |
| `df_oot` | DataFrame | Yes | No default | Separate labeled evaluation frame. Prefer a later period for real OOT. Single-class metrics are undefined (NaN). | `df_oot` |
| `model` | str or estimator | No | `'logistic_regression'` | Name: `logistic_regression`, `random_forest`, `gradient_boosting`, `lightgbm`; or compatible estimator. A fresh clone/copy is fitted. | `'logistic_regression'` |
| `model_params` | dict[str, object] | No | `None` | Estimator options using native backend names, e.g. Spark `{"maxIter": 100}` or pandas `{"max_iter": 100}`. `None` uses estimator defaults. | `{"max_iter": 100} (pandas)` |
| `lgbm_backend` (Spark only) | str | No | `'default'` | LightGBM backend: `"default"` (SparkLightGBM) or `"synapseml"`. Pass directly to `train_model()`, outside `model_params`; see [backend examples](../docs/training.md#choosing-the-lightgbm-backend). | `'default'` |
| `df_scoring` | DataFrame | No | `None` | Optional frame with every feature. Label is optional and may remain present. Omission produces `scoring_predictions=None`. | `df_scoring` |
| `save_model_to` | Literal['folder', 'mlflow', 'none'] | No | `'folder'` | `folder`, `mlflow` or `none`; see execution examples above. | `'none'` |
| `output_dir` | str or Path | No | `'training_runs'` | Folder-mode parent directory, created if needed. Ignored in other modes, where `None` is accepted. | `'training_runs'` |
| `model_format` | str or None | No | `None` | Folder format, defaulting to Spark `spark` or pandas `pickle`. Other formats/dependencies are listed above. Ignored outside folder mode. | `'joblib'` |
| `signature` | bool | No | `False` | Infer MLflow input/native prediction schemas. Does not change fitting or add score output to the logged model. Ignored outside MLflow. | `False` |
| `analysis_cube` | str or list[str] | No | `None` | Grouping column or list, e.g. `["company_size", "industry_section"]`, present in OOT. Returns `result.analysis_cube`. `[]` requests overall metrics; `None` disables it. More dimensions create exponentially more groups. Not included in the four persisted reports. | `['segment']` |
| `n_tiles` (Spark only) | int | No | `10` | Integer >= 2 for approximate KS/AUC/Gini and the optional metric cube. Changes approximation granularity, not model fitting. Pandas has no training `n_tiles` argument. | `10` |
| `random_state` (Spark only) | int | No | `42` | Integer seed for supported stochastic estimators. | `42` |
| `mlflow_dfs_tmp` (Spark only) | str or None | No | `None` | Optional distributed filesystem staging path (str) for MLflow Spark logging. | `'hdfs:///tmp/mlflow'` |
| `overwrite` (Spark only) | bool | No | `False` | Native folder-writer overwrite, useful with an explicit legacy `save_path`. Generated run directories remain unique. Ignored outside folder mode. | `False` |
| `run_as` | str or None | No | `None` | Deprecated destination aliases: `local`, `mlflow`, `none`. Conflicting destinations remain errors. | `'local'` |
| `runs_as` | str or None | No | `None` | Deprecated destination aliases: `local`, `mlflow`, `none`. Conflicting destinations remain errors. | `'local'` |
| `mlflow_logging` | bool | No | `None` | Deprecated: `True` selects MLflow; `False` does not override the destination. | `False` |
| `save_path` | str or None | No | `None` | Deprecated explicit folder-mode model path. Reports still use `output_dir`. Ignored in other modes. | `'models/credit'` |
| `save_format` | str or None | No | `None` | Deprecated folder format alias. Conflicting folder formats are errors. Ignored outside folder mode. | `'pickle'` |
| `save_metadata` | bool | No | `True` | Sidecar for an explicit legacy folder `save_path` only. Does not disable standard reports or MLflow tags. | `True` |

Input `score` is reserved in both backends. Spark also reserves `features`,
`prediction`, `probability`, `rawPrediction`: pass raw feature columns rather
than an assembled frame. Predictions preserve input columns and add outputs.
Dropping the label from `df_scoring` is optional and does not fix saving errors.

### Migration and compatibility

On both backends, update training and optimization keyword calls from `train_df=` to `df_train=` and from `oot_df=` to `df_oot=`. Apply the same change to keys in dictionaries unpacked with `**kwargs`. The old keywords are unsupported. Positional order is unchanged.

| Affected call | Previous keyword | Current keyword |
|---|---|---|
| pandas `ks`, Spark `ks_ntile` | `dataframe` | `df` |
| Both backends, `simulate_bureau_history` | `customers` | `df_customers` |
| Both backends, `temporal_features` | `spine`, `history` | `df_spine`, `df_history` |
| Both backends, `ModelExplainer`, and shared `save_workflow` | `background` | `df_reference` |
| pandas `PredictionPipeline.predict` | `frame` | `df` |
| Spark `ExplanationResult` constructor | `frame` | `df_explanations` |

Existing workflow manifests and model artifacts use the same on-disk field names.

| Previous API | New API |
| --- | --- |
| `run_as="local"` | `save_model_to="folder"` |
| `run_as="mlflow"` | `save_model_to="mlflow"` |
| `run_as="none"` | `save_model_to="none"` |
| `runs_as=...` | Deprecated alias; use the same mappings above |
| `result.run_as` | `result.save_model_to` (`"folder"` replaces `"local"`) |

Legacy aliases emit `DeprecationWarning`; incompatible destination arguments
raise `ValueError`. The deprecated result property retains historical values.
`mlflow_logging=True` remains a deprecated alias for MLflow. Replace `save_format`
with `model_format`; `save_format="mlflow"` raises a migration error in folder mode.
Replace `save_path` with `output_dir` and read `result.model_uri`. Deprecated
explicit paths still save the model at that path and reports in the run directory;
`save_metadata` controls only the external model sidecar. External paths take
effect only with folder persistence. Read metrics from `metrics.json`.

## Verified differences between public entry points

Pandas `train_model` has named logistic regression, random forest, gradient
boosting, and LightGBM. Decision trees require an estimator object there, although
pandas selection and CV accept `"decision_tree"`. Spark training accepts that
identifier. Doctor's `model` choices omit decision trees and Spark's `"lgbm"`
alias: diagnose with `model=None` or the canonical supported name instead.

Spark RFE uses the shared trainer with its default SparkLightGBM backend. RFE does not
expose `lgbm_backend` itself; do not copy a training keyword into its call.
These are entry-point/documentation differences; this documentation reorganization
does not change behavior or public signatures.

## Reload a prediction workflow

Pass `PredictionPipeline(result)` to compose an in-memory fit, or use
`PredictionPipeline(ArtifactSpec(path=result.model_uri, format=result.model_format))`
for a pandas pickle or joblib folder run. Native and Spark artifacts also
require an explicit loader class, such as LightGBM's `Booster` or Spark's
`PipelineModel`. New training reports persist ordered features,
input dtypes and binary class labels. Older reports can supply feature order;
provide `class_labels` for native Boosters when the labels are unavailable. MLflow is optional. Install the backend and format extras on the runtime that reads the model. See the [executable workflow and capability matrices](../README.md#use-a-fitted-or-saved-model).
