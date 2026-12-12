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
            # Name for this training or selection run.
            run_name="credit_calibration",  # Required: str. No default.
            # Binary label column (0/1 in these examples).
            target_col="target",  # Required: str. No default.
            # Unique predictor names in model input order.
            feature_cols=feature_cols,  # Required: sequence[str]. No default.
            # Labeled rows used for fitting.
            df_train=df_train,  # Required: DataFrame. No default.
            # Held-out labeled evaluation rows.
            df_oot=df_validation,  # Required: DataFrame. No default.
            # Concrete estimator settings using backend-native names.
            model_params={"maxIter": 100},  # Optional: dict. Default=None.
            # Artifact destination (folder, mlflow or none). Type: Literal['folder',
            # 'mlflow', 'none'].
            save_model_to="folder"
            if save_model
            else "none",  # Optional. Default="folder".
            # Parent directory for saved run artifacts.
            output_dir=output,  # Optional: str. Default='training_runs'.
        )
        source = (
            ArtifactSpec(
                # Artifact location.
                path=trained.model_uri,  # Required: str | Path. No default.
                # Artifact serialization format.
                format="spark",  # Required: str. No default.
                # Native loader class for the stored model.
                model_class=PipelineModel,  # Optional: type | None. Default=None.
            )
            if save_model
            else trained
        )
        base = PredictionPipeline(
            # Estimator or supported algorithm.
            model=source,  # Required: fitted model or artifact. No default.
            # Unique predictor names in model input order.
            feature_cols=feature_cols,  # Optional: list[str] | None. Default=None.
        )
        cal_predictions = base.transform(
            # Input rows for this operation.
            df=df_calibration,  # Required: DataFrame. No default.
        )
        fitted = LogisticCalibrator(
            # Ordered feature names recorded with this configuration.
            feature_order=feature_cols,  # Optional: list[str]. Default=[].
        ).fit(
            # Input rows for this operation.
            df=cal_predictions,  # Required: DataFrame. No default.
            # Input score or probability column.
            input_col="event_probability",  # Optional: str. Default='score'.
            # Binary label column (0/1 in these examples).
            target_col="target",  # Optional: str. Default='target'.
        )
        # Independent manual transform; it does not certify empirical calibration.
        LogisticCalibrator(
            # Intercept of the logistic calibration equation.
            intercept=-0.1,  # Optional: float | None. Default=None.
            # Multiplier applied to the transformed input in the calibration equation.
            slope=0.9,  # Optional: float | None. Default=None.
        ).transform(
            # Input rows for this operation.
            df=cal_predictions,  # Required: DataFrame. No default.
            # Input score or probability column.
            input_col="event_probability",  # Optional: str. Default='score'.
            # Destination column name. Type: str.
            # Default='calibrated_probability'.
            output_col="manual_probability",  # Optional.
        ).select("manual_probability").show(3)
        aligner = ScoreAligner(
            # Number of decimal places for displayed scores.
            decimals=0,  # Optional: int | None. Default=None.
            # Ordered feature names recorded with this configuration.
            feature_order=feature_cols,  # Optional: list[str]. Default=[].
        )
        workflow = PredictionPipeline(
            # Estimator or supported algorithm.
            model=base,  # Required: fitted model or artifact. No default.
            # Optional fitted or manually specified LogisticCalibrator.
            calibrator=fitted,  # Optional: LogisticCalibrator. Default=None.
            # Optional ScoreAligner defining the fixed display scale.
            score_aligner=aligner,  # Optional: ScoreAligner. Default=None.
        )
        df_predictions = workflow.transform(
            # Input rows for this operation.
            df=df_test,  # Required: DataFrame. No default.
        ).cache()
        reports = compare_calibration(
            # Input rows for this operation.
            df=df_predictions,  # Required: DataFrame. No default.
            # Probability column before calibration.
            before_col="event_probability",  # Required: str. No default.
            # Probability column after calibration.
            after_col="calibrated_event_probability",  # Required: str. No default.
        )
        print({name: report["brier_score"] for name, report in reports.items()})
        reports["after"]["reliability"].show()
        ScoreAligner(
            # Lower endpoint of score scale.
            score_min=300,  # Optional: float. Default=0.0.
            # Upper endpoint of score scale.
            score_max=850,  # Optional: float. Default=1000.0.
            # Probability orientation: event or non_event.
            input_probability="non_event",  # Optional: str. Default='event'.
        ).transform(
            # Input rows for this operation.
            df=df_predictions,  # Required: DataFrame. No default.
            # Input score or probability column. Type: str.
            input_col="calibrated_non_event_probability",  # Optional. Default='score'.
            # Destination column name.
            output_col="custom_score",  # Optional: str. Default='business_score'.
        ).select("business_score", "custom_score").show(3)
        explainer = ModelExplainer(
            # Estimator or supported algorithm.
            model=workflow,  # Required: fitted model or artifact. No default.
            # Representative reference rows with ordered input features.
            df_reference=df_train,  # Required: DataFrame. No default.
            # Identifier columns used for joining or grouping.
            key_cols=["customer_id", "month"],  # Required: list[str]. No default.
            # Spark explanation mode: distributed or bounded local evaluation.
            execution=execution,  # Optional: str. Default='distributed'.
            # Maximum number of rows permitted for the bounded operation.
            max_rows=3,  # Optional: int. Default=1000.
            target="business_score",  # Optional: target (str). Default='raw'.
            method="permutation",  # Optional: method (str). Default='optimized'.
            # Maximum number of sampled reference rows.
            max_background=10,  # Optional: int. Default=100.
            # Evaluation budget for each explanation.
            max_evals=15,  # Optional: int. Default=501.
            # Identifier recorded for the explanation reference dataset. Type: str |
            # None.
            reference_id="synthetic-credit-training-v1",  # Optional. Default=None.
        )
        explained = explainer.explain(
            # Input rows for this operation. Type: DataFrame.
            df=df_predictions.where("customer_id < 653"),  # Required. No default.
        )
        if execution == "distributed":
            explained.to_frame().show(truncate=False)
        else:
            print(explained.to_frame().to_string(index=False))
        # Explicit bounded local diagnostics for one customer, using the same reference.
        local = ModelExplainer(
            # Estimator or supported algorithm.
            model=trained,  # Required: fitted model or artifact. No default.
            # Representative reference rows with ordered input features. Type:
            # DataFrame.
            df_reference=df_train.select(*feature_cols),  # Required. No default.
            # Unique predictor names in model input order.
            feature_cols=feature_cols,  # Optional: list[str] | None. Default=None.
            # Identifier columns used for joining or grouping.
            key_cols=["customer_id", "month"],  # Required: list[str]. No default.
            # Optional fitted or manually specified LogisticCalibrator.
            calibrator=fitted,  # Optional: LogisticCalibrator. Default=None.
            # Target.
            target="calibrated_event_probability",  # Optional: str. Default='raw'.
            method="permutation",  # Optional: method (str). Default='optimized'.
            # Spark explanation mode: distributed or bounded local evaluation.
            execution="local",  # Optional: str. Default='distributed'.
            # Maximum number of rows permitted for the bounded operation.
            max_rows=1,  # Optional: int. Default=1000.
            # Maximum number of sampled reference rows.
            max_background=10,  # Optional: int. Default=100.
            # Evaluation budget for each explanation.
            max_evals=15,  # Optional: int. Default=501.
            # Identifier recorded for the explanation reference dataset. Type: str |
            # None.
            reference_id="synthetic-credit-training-v1",  # Optional. Default=None.
        )
        print(
            local.explain(
                df=df_test.select("customer_id", "month", *feature_cols).where(
                    "customer_id = 650"
                ),  # Required: input rows for this operation (DataFrame). No default.
            ).summary()
        )
        fitted.save(
            # Artifact location.
            path=output / "calibration.json",  # Required: str | Path. No default.
        )
        aligner.save(
            # Artifact location.
            path=output / "scoring.json",  # Required: str | Path. No default.
        )
        restored = LogisticCalibrator.load(
            # Artifact location.
            path=output / "calibration.json",  # Required: str | Path. No default.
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
