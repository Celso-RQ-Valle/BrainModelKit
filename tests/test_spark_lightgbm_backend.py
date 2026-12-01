"""Backend factory contracts and optional real SparkLightGBM round trips."""

import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from brainmodelkit.training._spark_estimators import make_estimator, validate_backend


def test_default_uses_public_snake_case_api(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "sparklightgbm", SimpleNamespace(__version__="0.9.2")
    )
    estimator = make_estimator("lightgbm", {"num_iterations": 3}, "y", 17)
    options = estimator.getOrDefault(estimator.options)
    assert options["num_iterations"] == 3
    assert options["label_col"] == "y"
    assert options["seed"] == 17
    assert options["probability_col"] == "probability"
    assert options["leaf_prediction_col"] is None
    assert type(make_estimator("lgbm", {}, "y")) is type(estimator)
    with pytest.raises(ValueError, match="snake_case"):
        make_estimator("lightgbm", {"numIterations": 3}, "y")


def test_no_silent_backend_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "sparklightgbm", None)
    with pytest.raises(ImportError, match=r"brainmodelkit\[sparklightgbm\]"):
        make_estimator("lightgbm", {}, "y")


@pytest.mark.parametrize("version", ["0.9.0", "0.10.0"])
def test_unsupported_bridge_version(monkeypatch, version):
    monkeypatch.setitem(
        sys.modules, "sparklightgbm", SimpleNamespace(__version__=version)
    )
    with pytest.raises(ImportError, match="Unsupported SparkLightGBM version"):
        make_estimator("lightgbm", {}, "y")


def test_custom_estimator_is_copied_and_parameters_preserved():
    original = Mock()
    copied = original.copy.return_value
    copied.hasParam.return_value = True
    copied.isSet.return_value = True
    result = make_estimator(original, {"regParam": 0.1}, "y")
    assert result is copied
    copied.setParams.assert_called_once_with(regParam=0.1)
    original.setParams.assert_not_called()


def test_explicit_synapse_backend(monkeypatch):
    constructor = Mock()
    constructor.return_value.hasParam.return_value = True
    monkeypatch.setitem(
        sys.modules,
        "synapse.ml.lightgbm",
        SimpleNamespace(LightGBMClassifier=constructor),
    )
    make_estimator("lightgbm", {"numIterations": 3}, "y", lgbm_backend="synapseml")
    constructor.assert_called_once_with(numIterations=3)


def test_backend_not_a_model_parameter():
    with pytest.raises(ValueError, match="model_params"):
        validate_backend("default", {"lgbm_backend": "synapseml"})
    with pytest.raises(ValueError, match="default or synapseml"):
        validate_backend("unknown")


@pytest.fixture(scope="module")
def spark():
    pytest.importorskip("sparklightgbm")
    from pyspark.sql import SparkSession

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    session = (
        SparkSession.builder.master("local[2]").appName("BMKLightGBM").getOrCreate()
    )
    yield session
    session.stop()


def test_real_bridge_pipeline_probability_and_cv(spark):
    from pyspark.ml.linalg import VectorUDT

    from brainmodelkit.model_selection.pyspark import cross_validate
    from brainmodelkit.training.pyspark import train_model

    data = spark.createDataFrame(
        [(float(i), int(i > 19)) for i in range(40)], "x double, y int"
    )
    params = {
        "num_iterations": 3,
        "min_data_in_leaf": 1,
        "num_threads": 1,
        "verbosity": -1,
    }
    result = train_model(
        "bridge",
        "y",
        ["x"],
        data,
        data,
        model="lightgbm",
        model_params=params,
        save_model_to="none",
        n_tiles=4,
    )
    assert isinstance(result.oot_predictions.schema["probability"].dataType, VectorUDT)
    rows = result.model.transform(data).select("probability", "prediction").collect()
    assert all(sum(row.probability) == pytest.approx(1) for row in rows)
    assert all(0 <= row.probability[1] <= 1 for row in rows)
    assert result.metrics["oot_ks"] > 0.85
    # Exercise exactly the metadata serializer used by Spark's Python-stage
    # writer even on Windows hosts without Hadoop's local file writer.
    import json

    from pyspark.ml import PipelineModel
    from pyspark.ml.util import DefaultParamsReader, DefaultParamsWriter

    from brainmodelkit.training._spark_lightgbm import SparkLightGBMModel

    stage = result.model.stages[-1]
    metadata = json.loads(
        DefaultParamsWriter._get_metadata_to_save(stage, spark.sparkContext)
    )
    restored_stage = SparkLightGBMModel()
    DefaultParamsReader.getAndSetParams(restored_stage, metadata)
    restored = PipelineModel(stages=[result.model.stages[0], restored_stage])
    assert (
        restored.transform(data).select("probability", "prediction").collect() == rows
    )
    cv = cross_validate(
        data,
        "y",
        ["x"],
        "lightgbm",
        model_params=params,
        cv=2,
        metrics=("ks",),
        n_tiles=4,
    )
    assert len(cv.fold_metrics) == 2
    assert cv.summary[0]["mean"] > 0.8


@pytest.mark.skipif(
    os.name == "nt" and not os.environ.get("HADOOP_HOME"),
    reason="Spark disk writes on Windows require Hadoop/winutils",
)
@pytest.mark.parametrize("format", ["spark", "mlflow"])
def test_real_bridge_pipeline_persistence(spark, tmp_path, format):
    from pyspark.ml import PipelineModel

    from brainmodelkit.training._spark_estimators import make_pipeline

    data = spark.createDataFrame(
        [(float(i), int(i > 9)) for i in range(20)], "x double, y int"
    )
    fitted = make_pipeline(
        ["x"], "y", "lightgbm", {"num_iterations": 2, "num_threads": 1}
    ).fit(data)
    path = str(tmp_path / "pipeline")
    if format == "spark":
        fitted.write().save(path)
        restored = PipelineModel.load(path)
    else:
        mlflow_spark = pytest.importorskip("mlflow.spark")
        mlflow_spark.save_model(fitted, path)
        restored = mlflow_spark.load_model(path)
    assert (
        fitted.transform(data).select("probability").collect()
        == restored.transform(data).select("probability").collect()
    )


def test_mlflow_accepts_python_pipeline_stage():
    mlflow_spark = pytest.importorskip("mlflow.spark")
    from pyspark.ml import PipelineModel

    from brainmodelkit.training._spark_lightgbm import SparkLightGBMModel

    mlflow_spark._validate_model(PipelineModel(stages=[SparkLightGBMModel()]))


@pytest.mark.parametrize("backend", ["default", "synapseml"])
@pytest.mark.parametrize("no_feasible", [False, True])
def test_optimizer_propagates_backend_and_refits_selected_trial(
    monkeypatch, backend, no_feasible, tmp_path
):
    from unittest.mock import MagicMock

    import brainmodelkit.optimization.pyspark as module

    pytest.importorskip("optuna")
    monkeypatch.setattr(module, "_validate", lambda *args: None)
    cv = Mock(return_value=SimpleNamespace(summary=[{"metric": "ks", "mean": 0.3}]))
    pipeline = MagicMock()
    final = Mock(return_value=SimpleNamespace(model="selected-model"))
    monkeypatch.setattr(module, "cross_validate", cv)
    monkeypatch.setattr(module, "_pipeline", pipeline)
    monkeypatch.setattr("brainmodelkit.training.pyspark.train_model", final)
    monkeypatch.setattr("pyspark.ml.functions.vector_to_array", MagicMock())
    metrics = iter([0.8, 1.0, 0.4, 0.43])
    monkeypatch.setattr(module, "_metrics", lambda *args: {"ks": next(metrics)})

    def optimize():
        return module.optimize(
            object(),
            object(),
            "y",
            ["x"],
            "lightgbm",
            {"num_leaves": lambda t: t.number + 2},
            objective_metric="oot_ks",
            target_metric="train_oot_ks_abs_shift",
            target_limit=0.01 if no_feasible else 0.05,
            target_operator="<=",
            lgbm_backend=backend,
            metrics=("ks",),
            n_trials=2,
            random_state=7,
            save_trials_path=tmp_path / "trials.csv",
        )

    if no_feasible:
        with pytest.warns(RuntimeWarning, match="No feasible trial"):
            result = optimize()
    else:
        result = optimize()
    import json

    import pandas as pd

    saved = pd.read_csv(result.trials_path)
    assert len(saved) == 2
    assert saved.param_num_leaves.tolist() == [2, 3]
    assert saved.search_phase.tolist() == ["startup", "feasibility"]
    assert saved.ks_oot.tolist() == [0.8, 0.4]
    assert saved.selected.tolist() == [False, True]
    assert json.loads(saved.iloc[1].params) == result.best_params
    assert result.selected_trial_number == 1
    assert result.best_value == 0.4
    assert result.best_params == {"num_leaves": 3}
    assert result.best_model == "selected-model"
    assert result.constraint_satisfied is (not no_feasible)
    assert all(call.kwargs["lgbm_backend"] == backend for call in cv.call_args_list)
    assert all(call.args[-1] == backend for call in pipeline.call_args_list)
    assert final.call_args.kwargs["lgbm_backend"] == backend
    assert final.call_args.kwargs["random_state"] == 7
    assert final.call_args.kwargs["model_params"] == result.best_params


@pytest.mark.parametrize(
    "model,param,value",
    [
        ("logistic_regression", "maxIter", 3),
        ("decision_tree", "maxDepth", 2),
        ("random_forest", "numTrees", 2),
        ("gradient_boosting", "maxIter", 2),
        ("lightgbm", "num_iterations", 2),
        ("custom", "maxDepth", 2),
    ],
)
def test_real_optimizer_prediction_and_export(spark, tmp_path, model, param, value):
    import pandas as pd
    from pyspark.ml.classification import DecisionTreeClassifier

    from brainmodelkit.optimization.pyspark import optimize

    data = spark.range(40).selectExpr("cast(id as double) x", "cast(id % 2 as int) y")
    train = data.filter("x < 30")
    validation = data.filter("x >= 30")
    if model == "custom":
        model = DecisionTreeClassifier()
    space = {param: [value]}
    if model == "lightgbm":
        space["num_threads"] = [1]
    save_path = None
    if os.name != "nt" or os.environ.get("HADOOP_HOME"):
        save_path = str(tmp_path / "selected-model")
    result = optimize(
        train,
        validation,
        "y",
        ["x"],
        model,
        space,
        cv=2,
        n_trials=1,
        n_tiles=3,
        save_path=save_path,
        save_trials_path=tmp_path / "trials.csv",
    )
    assert result.best_params[param] == value
    fitted_stage = result.best_model.stages[-1]
    if model == "lightgbm":
        assert fitted_stage.getOrDefault("options")[param] == value
    else:
        assert fitted_stage.getOrDefault(param) == value
    assert result.constraint_satisfied is None
    assert (
        result.best_model.transform(validation).select("probability").first()[0].size
        == 2
    )
    row = pd.read_csv(result.trials_path).iloc[0]
    assert row.selected and row.objective_value == pytest.approx(result.best_value)

    if save_path:
        from pyspark.ml import PipelineModel

        def predictions(pipeline):
            return (
                pipeline.transform(validation)
                .orderBy("x")
                .select("probability")
                .collect()
            )

        assert predictions(PipelineModel.load(save_path)) == predictions(
            result.best_model
        )


@pytest.mark.parametrize(
    "target_expr", ["0", "NULL", "CASE WHEN id=1 THEN 2 ELSE 1 END"]
)
def test_real_optimizer_rejects_bad_spark_labels(spark, target_expr):
    from brainmodelkit.optimization.pyspark import optimize

    data = spark.range(10).selectExpr("id as x", "cast(id % 2 as int) y")
    invalid = spark.range(4).selectExpr("id as x", f"cast(({target_expr}) as int) y")
    with pytest.raises(ValueError, match=r"oot_df\.y must contain both binary"):
        optimize(data, invalid, "y", ["x"], "decision_tree", {"maxDepth": [1]}, cv=2)


@pytest.mark.parametrize(
    "rows,features,cv,error",
    [
        (0, ["x"], 2, "both binary"),
        (6, ["missing"], 2, "Missing columns"),
        (6, ["x", "x"], 2, "unique"),
        (6, ["x"], 1, "cv"),
        (6, ["x"], 4, "both target classes"),
    ],
)
def test_spark_optimizer_invalid_training_input(spark, rows, features, cv, error):
    from brainmodelkit.optimization.pyspark import optimize

    data = spark.range(6).selectExpr("double(id) x", "int(id % 2) y")
    with pytest.raises(ValueError, match=error):
        optimize(
            data.limit(rows),
            data,
            "y",
            features,
            "decision_tree",
            {"maxDepth": [1]},
            cv=cv,
            n_trials=1,
        )


@pytest.mark.parametrize("invalid", ["NULL", "'NaN'", "'Infinity'"])
def test_real_optimizer_spark_invalid_features(spark, invalid):
    from py4j.protocol import Py4JJavaError
    from pyspark.errors import PySparkException

    from brainmodelkit.optimization.pyspark import optimize

    data = spark.range(16).selectExpr("id as x", "cast(id % 2 as int) y")
    bad = data.selectExpr(
        f"case when x=0 then cast({invalid} as double) else x end as x", "y"
    )
    with pytest.raises(
        (Py4JJavaError, PySparkException),
        match=r"(?i)null|nan|infinity|infinite|finite",
    ):
        optimize(
            bad,
            data,
            "y",
            ["x"],
            "logistic_regression",
            {"maxIter": [2]},
            cv=2,
            n_trials=1,
        )


@pytest.mark.parametrize("limit,expected", [(0.0, True), (-0.1, False)])
def test_real_optimizer_constraint_and_ties(spark, tmp_path, limit, expected):
    from contextlib import nullcontext

    import pandas as pd

    from brainmodelkit.optimization.pyspark import optimize

    data = spark.range(16).selectExpr("cast(id as double) x", "cast(id % 2 as int) y")
    save_path = None
    if os.name != "nt" or os.environ.get("HADOOP_HOME"):
        save_path = str(tmp_path / "selected")
    context = (
        nullcontext()
        if expected
        else pytest.warns(RuntimeWarning, match="No feasible trial")
    )
    with context:
        result = optimize(
            data,
            data,
            "y",
            ["x"],
            "decision_tree",
            {"maxDepth": [1]},
            target_metric="train_oot_ks_abs_shift",
            target_limit=limit,
            target_operator="<=",
            objective_metric="ks_cv",
            direction="minimize",
            metrics=["ks"],
            cv=2,
            n_tiles=2,
            n_trials=2,
            save_path=save_path,
            save_trials_path=tmp_path / "tied.csv",
        )
    row = result.selected_record
    assert row["trial"] == result.selected_trial_number == 0
    assert row["feasible"] is result.constraint_satisfied is expected
    assert row["abs_shift_ks_train_oot"] == 0
    assert row["constraint_violation"] == -limit
    assert row["constraint_observed"] == 0
    assert result.trials[1]["search_phase"] == (
        "constrained_objective" if expected else "feasibility"
    )
    assert row["objective_value"] == result.best_objective_value
    assert pd.read_csv(result.trials_path).selected.tolist() == [True, False]
    if save_path:
        from pyspark.ml import PipelineModel

        loaded = PipelineModel.load(save_path)
        assert loaded.stages[-1].getMaxDepth() == result.best_params["maxDepth"]
        assert loaded.transform(data).orderBy("x").select("probability").collect() == (
            result.best_model.transform(data)
            .orderBy("x")
            .select("probability")
            .collect()
        )
