"""Run with Java 17 and brainmodelkit[pyspark,explainability] installed.

python examples/probability_workflow_pyspark.py --output spark_probability_artifacts
Uses classic local Spark, not a claim of Databricks Serverless compatibility.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession

from brainmodelkit.calibration.pyspark import LogisticCalibrator, compare_calibration
from brainmodelkit.explainability.pyspark import ModelExplainer
from brainmodelkit.persistence import ArtifactSpec
from brainmodelkit.prediction.pyspark import PredictionPipeline
from brainmodelkit.scoring.pyspark import ScoreAligner
from brainmodelkit.training.pyspark import train_model


def main(output: Path, execution="distributed", save_model=False) -> None:
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.master("local[2]")
        .appName("CreditCalibration")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    try:
        rng = np.random.default_rng(42)
        pdf = pd.DataFrame(
            {
                "utilization": rng.uniform(0, 1, 800),
                "late_payments": rng.poisson(1, 800).astype(float),
            }
        )
        feature_cols = list(pdf)
        p = 1 / (1 + np.exp(-(-2 + 2 * pdf.utilization + 0.4 * pdf.late_payments)))
        pdf["target"] = rng.binomial(1, p)
        pdf["customer_id"], pdf["month"] = np.arange(800), 1
        data = spark.createDataFrame(pdf)
        df_train = data.where("customer_id < 400")
        df_validation = data.where("customer_id >= 400 AND customer_id < 500")
        df_calibration = data.where("customer_id >= 500 AND customer_id < 650")
        df_test = data.where("customer_id >= 650")
        trained = train_model(
            run_name="credit_calibration",  # Required (str): training run identifier.
            target_col="target",  # Required (str): binary target column (0/1).
            feature_cols=feature_cols,  # Required (list[str]): ordered predictors.
            df_train=df_train,  # Required (DataFrame): training population.
            df_oot=df_validation,  # Required (DataFrame): development validation rows.
            # Optional (dict): estimator hyperparameters. Default=None.
            model_params={"maxIter": 100},
            save_model_to="folder"
            if save_model
            else "none",  # Optional (str): folder, mlflow or none. Default="folder".
            # Optional (str): artifact directory. Default="training_runs".
            output_dir=output,
        )
        source = (
            ArtifactSpec(
                path=trained.model_uri,  # Required (str | Path): artifact location.
                format="spark",  # Required (str): artifact format.
                # Optional (type): class used to load the model. Default=None.
                model_class=PipelineModel,
            )
            if save_model
            else trained
        )
        base = PredictionPipeline(
            model=source,  # Required (fitted model): predictor to explain or score.
            # Optional (list[str]): ordered predictors. Default=None.
            feature_cols=feature_cols,
        )
        cal_predictions = base.transform(
            df=df_calibration,  # Required (DataFrame): calibration population.
        )
        fitted = LogisticCalibrator(
            # Optional (list[str]): ordered feature names recorded with this
            # configuration. Default=[].
            feature_order=feature_cols,
        ).fit(
            df=cal_predictions,  # Required (DataFrame): input rows.
            # Optional (str): input score column. Default="score".
            input_col="event_probability",
            # Optional (str): binary target column (0/1). Default="target".
            target_col="target",
        )
        # Independent manual transform; it does not certify empirical calibration.
        LogisticCalibrator(
            intercept=-0.1,  # Optional (float): calibration intercept. Default=None.
            slope=0.9,  # Optional (float): calibration slope. Default=None.
        ).transform(
            df=cal_predictions,  # Required (DataFrame): input rows.
            # Optional (str): input score column. Default="score".
            input_col="event_probability",
            # Optional (str): output column. Default="calibrated_probability".
            output_col="manual_probability",
        ).select("manual_probability").show(3)
        aligner = ScoreAligner(
            # Optional (int): number of decimal places for displayed scores.
            # Default=None.
            decimals=0,
            # Optional (list[str]): ordered feature names recorded with this
            # configuration. Default=[].
            feature_order=feature_cols,
        )
        workflow = PredictionPipeline(
            model=base,  # Required (fitted model): predictor to explain or score.
            # Optional (LogisticCalibrator): fitted probability calibrator.
            # Default=None.
            calibrator=fitted,
            # Optional (ScoreAligner): business score mapping. Default=None.
            score_aligner=aligner,
        )
        df_predictions = workflow.transform(
            df=df_test,  # Required (DataFrame): input rows.
        ).cache()
        reports = compare_calibration(
            df=df_predictions,  # Required (DataFrame): scored observations.
            # Required (str): probability column before calibration.
            before_col="event_probability",
            # Required (str): probability column after calibration.
            after_col="calibrated_event_probability",
        )
        print({name: report["brier_score"] for name, report in reports.items()})
        reports["after"]["reliability"].show()
        ScoreAligner(
            score_min=300,  # Optional (int): lower score bound. Default=0.0.
            score_max=850,  # Optional (int): upper score bound. Default=1000.0.
            # Optional (str): probability orientation: event or non_event.
            # Default="event".
            input_probability="non_event",
        ).transform(
            df=df_predictions,  # Required (DataFrame): scored observations.
            # Optional (str): input score column. Default="score".
            input_col="calibrated_non_event_probability",
            # Optional (str): output column. Default="business_score".
            output_col="custom_score",
        ).select("business_score", "custom_score").show(3)
        explainer = ModelExplainer(
            model=workflow,  # Required (PredictionPipeline): pipeline to explain.
            df_reference=df_train,  # Required (DataFrame): reference population.
            # Required (list[str]): identifier columns.
            key_cols=["customer_id", "month"],
            # Optional (str): local or distributed explanations. Default="distributed".
            execution=execution,
            max_rows=3,  # Optional (int): local explanation row limit. Default=1000.
            target="business_score",  # Optional (str): target. Default="raw".
            method="permutation",  # Optional (str): method. Default="optimized".
            max_background=10,  # Optional (int): reference sample limit. Default=100.
            max_evals=15,  # Optional (int): explanation evaluation budget. Default=501.
            # Optional (str): identifier recorded for the explanation reference dataset.
            # Default=None.
            reference_id="synthetic-credit-training-v1",
        )
        explained = explainer.explain(
            # Required (DataFrame): input rows.
            df=df_predictions.where("customer_id < 653"),
        )
        if execution == "distributed":
            explained.to_frame().show(truncate=False)
        else:
            print(explained.to_frame().to_string(index=False))
        # Explicit bounded local diagnostics for one customer, using the same reference.
        local = ModelExplainer(
            model=trained,  # Required (TrainingResult): trained model.
            # Required (DataFrame): reference population.
            df_reference=df_train.select(*feature_cols),
            # Optional (list[str]): ordered predictors. Default=None.
            feature_cols=feature_cols,
            # Required (list[str]): identifier columns.
            key_cols=["customer_id", "month"],
            # Optional (LogisticCalibrator): fitted probability calibrator.
            # Default=None.
            calibrator=fitted,
            # Optional (str): target. Default="raw".
            target="calibrated_event_probability",
            method="permutation",  # Optional (str): method. Default="optimized".
            # Optional (str): local or distributed explanations. Default="distributed".
            execution="local",
            max_rows=1,  # Optional (int): local explanation row limit. Default=1000.
            max_background=10,  # Optional (int): reference sample limit. Default=100.
            max_evals=15,  # Optional (int): explanation evaluation budget. Default=501.
            # Optional (str): identifier recorded for the explanation reference dataset.
            # Default=None.
            reference_id="synthetic-credit-training-v1",
        )
        print(
            local.explain(
                df=df_test.select("customer_id", "month", *feature_cols).where(
                    "customer_id = 650"
                ),  # Required (DataFrame): input rows.
            ).summary()
        )
        fitted.save(
            # Required (str | Path): artifact location.
            path=output / "calibration.json",
        )
        aligner.save(
            path=output / "scoring.json",  # Required (str | Path): artifact location.
        )
        restored = LogisticCalibrator.load(
            # Required (str | Path): artifact location.
            path=output / "calibration.json",
        )
        assert restored.slope == fitted.slope
        df_predictions.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("spark_probability_artifacts")
    )
    parser.add_argument(
        "--execution", choices=["distributed", "local"], default="distributed"
    )
    parser.add_argument(
        "--save-model",
        action="store_true",
        help="Save and reload the fitted Spark PipelineModel",
    )
    args = parser.parse_args()
    main(args.output, args.execution, args.save_model)
