"""Run: python examples/journey/spark_workflow.py [--save-dir PATH]."""

import argparse
import os
import sys

from sample_data import make_rows

from brainmodelkit.cube_analysis.pyspark import calculate_metrics, calculate_ntile
from brainmodelkit.feature_selection.pyspark import variance_filter
from brainmodelkit.metrics.pyspark import auc_gini, ks_ntile, risk_table
from brainmodelkit.persistence import load_model
from brainmodelkit.pyspark import build_features
from brainmodelkit.training.pyspark import train_model


def main(save_dir=None):
    from pyspark.ml import PipelineModel
    from pyspark.ml.functions import vector_to_array
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.master("local[2]")
        .appName("ModelingJourney")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    try:
        base_rows, spine_rows = make_rows()
        df_base = spark.createDataFrame(
            base_rows,
            "account_id string, observation_date date, revenue double, balance double",
        )
        df_spine = spark.createDataFrame(
            spine_rows,
            "account_id string, reference_date date, segment string, target int",
        )
        enriched = build_features(
            # Dated measurement history.
            df_base=df_base,  # Required: DataFrame. No default.
            # Entities and reference dates to enrich.
            df_spine=df_spine,  # Required: DataFrame. No default.
            # Entity identifier column names.
            key_cols=["account_id"],  # Required: str | Sequence[str]. No default.
            # Numeric measurement names, including any requested computed columns. Type:
            # str | Sequence[str].
            value_cols=["revenue", "balance"],  # Required. No default.
            # Reference date column on the spine.
            reference_date_col="reference_date",  # Optional: str. Default='dt_ref'.
            # Positive lookback lengths in the configured period unit.
            windows=[3],  # Optional: Sequence[int]. Default=(3, 6, 9).
            # Positive offsets at which to look up earlier observations.
            lags=[1],  # Optional: Sequence[int]. Default=(1, 2, 8).
            # Window summaries: mean, median, max, min, std, sum or count. Type:
            # Sequence[str].
            aggregations=[
                "mean",
                "sum",
                "count",
                # Default=('mean', 'median', 'max', 'min', 'std', 'sum', 'count').
            ],  # Optional.
        )
        candidate_feature_cols = [
            c for c in enriched.columns if c not in df_spine.columns
        ]
        enriched = enriched.fillna(0, subset=candidate_feature_cols).cache()
        df_train = enriched.filter("reference_date < '2026-05-01'")
        df_validation = enriched.filter(
            "reference_date >= '2026-05-01' AND reference_date < '2026-06-01'"
        )
        df_oot = enriched.filter("reference_date >= '2026-06-01'")
        selected_feature_cols = variance_filter(
            # Input rows for this operation.
            df=df_train,  # Required: DataFrame. No default.
            # Unique predictor names in model input order. Type: Sequence[str] | None.
            feature_cols=candidate_feature_cols,  # Optional. Default=None.
        ).selected_features
        assert selected_feature_cols
        trials = []
        for reg in (0.01, 0.1):
            baseline = train_model(
                # Name for this training or selection run.
                run_name="development",  # Required: str. No default.
                # Binary label column (0/1 in these examples).
                target_col="target",  # Required: str. No default.
                # Unique predictor names in model input order. Type: sequence[str].
                feature_cols=selected_feature_cols,  # Required. No default.
                # Labeled rows used for fitting.
                df_train=df_train,  # Required: DataFrame. No default.
                # Held-out labeled evaluation rows.
                df_oot=df_validation,  # Required: DataFrame. No default.
                # Estimator or supported algorithm. Type: str or estimator.
                model="logistic_regression",  # Optional. Default='logistic_regression'.
                # Concrete estimator settings using backend-native names. Type: dict.
                model_params={
                    "regParam": reg,
                    "maxIter": 10,
                },  # Optional. Default=None.
                # Artifact destination (folder, mlflow or none). Type: Literal['folder',
                # 'mlflow', 'none'].
                save_model_to="none",  # Optional. Default="folder".
                # Number of ordered score groups.
                n_tiles=4,  # Optional: int. Default=10.
            )
            trials.append((baseline.metrics["oot_auc"], reg))
        best_reg = max(trials, key=lambda trial: trial[0])[1]
        df_development = df_train.unionByName(df_validation)
        result = train_model(
            # Name for this training or selection run.
            run_name="final_spark",  # Required: str. No default.
            # Binary label column (0/1 in these examples).
            target_col="target",  # Required: str. No default.
            # Unique predictor names in model input order.
            feature_cols=selected_feature_cols,  # Required: sequence[str]. No default.
            # Labeled rows used for fitting.
            df_train=df_development,  # Required: DataFrame. No default.
            # Held-out labeled evaluation rows.
            df_oot=df_oot,  # Required: DataFrame. No default.
            # Estimator or supported algorithm. Type: str or estimator.
            model="logistic_regression",  # Optional. Default='logistic_regression'.
            # Concrete estimator settings using backend-native names. Type: dict.
            model_params={
                "regParam": best_reg,
                "maxIter": 10,
            },  # Optional. Default=None.
            # Artifact destination (folder, mlflow or none). Type: Literal['folder',
            # 'mlflow', 'none'].
            save_model_to="folder"
            if save_dir
            else "none",  # Optional. Default="folder".
            # Parent directory for saved run artifacts. Type: str.
            output_dir=save_dir
            or "training_runs",  # Optional. Default='training_runs'.
            n_tiles=4,  # Optional: number of ordered score groups (int). Default=10.
        )
        df_predictions = result.oot_predictions.cache()
        print(result.metrics)
        ks_ntile(
            # Scored input rows.
            df=df_predictions,  # Required: DataFrame | None. Default=None.
            n_tiles=4,  # Optional: number of ordered score groups (int). Default=10.
        ).show()
        auc_gini(
            # Scored input rows.
            df=df_predictions,  # Required: DataFrame. Signature default=None.
            n_tiles=4,  # Optional: number of ordered score groups (int). Default=10.
        ).show()
        risk_table(
            # Scored input rows.
            df=df_predictions,  # Required: DataFrame. Signature default=None.
            n_tiles=4,  # Optional: number of ordered score groups (int). Default=10.
        ).show()
        calculate_metrics(
            # Input rows for this operation.
            df=df_predictions,  # Required: DataFrame. No default.
            # Columns defining reporting groups. Type: str | Sequence[str] | None.
            group_columns=["segment"],  # Optional. Default=None.
            n_tiles=4,  # Optional: number of ordered score groups (int). Default=10.
        ).show()
        calculate_ntile(
            # Input rows for this operation.
            df=df_predictions,  # Required: DataFrame. No default.
            # Columns defining reporting groups. Type: str | Sequence[str] | None.
            group_columns=["segment"],  # Optional. Default=None.
            n_tiles=4,  # Optional: number of ordered score groups (int). Default=10.
        ).show()
        fitted = (
            load_model(
                # Artifact or configuration location.
                path=result.model_uri,  # Required: str or Path. No default.
                # Explicit serialization format. Use the format written by the saving
                # operation.
                format="spark",  # Optional: str. Default='pickle'.
                # Native loader class.
                model_class=PipelineModel,  # Optional: type. Default=None.
            )
            if save_dir
            else result.model
        )
        df_scoring = df_oot.drop("target")
        scored = fitted.transform(df_scoring).withColumn(
            "score", vector_to_array("probability")[1]
        )
        assert scored.count() == 40
        assert (
            scored.filter(
                F.col("score").isNull() | ~F.col("score").between(0, 1)
            ).count()
            == 0
        )
        print("Spark journey passed; model URI:", result.model_uri)
        df_predictions.unpersist()
        enriched.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-dir")
    main(parser.parse_args().save_dir)
