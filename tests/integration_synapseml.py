"""Run explicitly on classic Spark with the matching SynapseML JVM artifacts."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from pyspark.ml import PipelineModel
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import SparkSession
from synapse.ml.lightgbm import LightGBMClassificationModel

from brainmodelkit.pyspark import ModelExplainer, PredictionPipeline


def test_synapse_native_export():
    spark = SparkSession.builder.appName("SynapseExportParity").getOrCreate()
    try:
        frame = pd.DataFrame(
            {"x": np.arange(24, dtype=float), "z": np.arange(24) % 3.0}
        )
        model = LGBMClassifier(
            n_estimators=5, min_child_samples=2, verbosity=-1, n_jobs=1
        ).fit(frame, (frame.x % 4 == 0).astype(int))
        native = LightGBMClassificationModel.loadNativeModelFromString(
            model.booster_.model_to_string()
        )
        assembler = VectorAssembler(
            inputCols=list(frame), outputCol=native.getFeaturesCol()
        )
        workflow = PredictionPipeline(PipelineModel([assembler, native]), list(frame))
        data = spark.createDataFrame(frame.assign(key=frame.index))
        rows = workflow.transform(data).where("key < 3")
        explained = ModelExplainer(
            workflow,
            data,
            key_cols=["key"],
            target="event_probability",
            execution="local",
            max_rows=3,
            max_background=6,
        ).explain(rows)
        expected = rows.select("key", "event_probability").toPandas().set_index("key")
        np.testing.assert_allclose(
            explained.predictions, expected.loc[explained.keys.key, "event_probability"]
        )
    finally:
        spark.stop()


def test_synapse_constrained_optimizer(tmp_path):
    from brainmodelkit.optimization.pyspark import optimize

    spark = SparkSession.builder.appName("SynapseOptimization").getOrCreate()
    try:
        data = spark.range(120).selectExpr(
            "id", "cast(id % 7 as double) x", "cast(id % 2 as int) y"
        )
        validation = data.where("id >= 80")
        path = str(tmp_path / "model")
        result = optimize(
            data.where("id < 80"),
            validation,
            "y",
            ["x"],
            "lightgbm",
            {"numIterations": [2]},
            lgbm_backend="synapseml",
            cv=2,
            n_trials=1,
            target_metric="auc_oot",
            target_limit=0,
            target_operator=">=",
            save_path=path,
            save_trials_path=tmp_path / "trials.csv",
        )
        row = pd.read_csv(result.trials_path).iloc[0]
        assert row.selected and row.feasible and row.param_numIterations == 2

        def probabilities(model):
            return [
                r.probability
                for r in model.transform(validation).orderBy("id").collect()
            ]

        np.testing.assert_allclose(
            probabilities(result.best_model), probabilities(PipelineModel.load(path))
        )
    finally:
        spark.stop()
