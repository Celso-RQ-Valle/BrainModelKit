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
            df_base=df_base,  # Required (DataFrame): dated measurements.
            df_spine=df_spine,  # Required (DataFrame): entities and reference dates.
            key_cols=["account_id"],  # Required (list[str]): identifier columns.
            # Required (list[str]): measurements to summarize.
            value_cols=["revenue", "balance"],
            # Optional (str): as-of date column. Default="dt_ref".
            reference_date_col="reference_date",
            windows=[3],  # Optional (list[int]): lookback lengths. Default=(3, 6, 9).
            # Optional (list[int]): historical lookup offsets. Default=(1, 2, 8).
            lags=[1],
            # Window summaries: mean, median, max, min, std, sum or count. Type:
            # Sequence[str].
            # Optional (list[str]): window statistics. Default=('mean', 'median', 'max',
            # 'min', 'std', 'sum', 'count').
            aggregations=[
                "mean",
                "sum",
                "count",
            ],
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
            df=df_train,  # Required (DataFrame): training population.
            # Required (list[str]): candidate predictors.
            feature_cols=candidate_feature_cols,
        ).selected_features
        assert selected_feature_cols
        trials = []
        for reg in (0.01, 0.1):
            baseline = train_model(
                run_name="development",  # Required (str): training run identifier.
                target_col="target",  # Required (str): binary target column (0/1).
                # Required (list[str]): ordered predictors.
                feature_cols=selected_feature_cols,
                df_train=df_train,  # Required (DataFrame): training population.
                # Required (DataFrame): development validation rows.
                df_oot=df_validation,
                # Optional (str): classifier. Default="logistic_regression".
                model="logistic_regression",
                model_params={
                    "regParam": reg,
                    "maxIter": 10,
                },  # Optional (dict): estimator hyperparameters. Default=None.
                # Optional (str): folder, mlflow or none. Default="folder".
                save_model_to="none",
                n_tiles=4,  # Optional (int): number of score groups. Default=10.
            )
            trials.append((baseline.metrics["oot_auc"], reg))
        best_reg = max(trials, key=lambda trial: trial[0])[1]
        df_development = df_train.unionByName(df_validation)
        result = train_model(
            run_name="final_spark",  # Required (str): training run identifier.
            target_col="target",  # Required (str): binary target column (0/1).
            # Required (list[str]): ordered predictors.
            feature_cols=selected_feature_cols,
            df_train=df_development,  # Required (DataFrame): final fitting population.
            df_oot=df_oot,  # Required (DataFrame): independent OOT population.
            # Optional (str): classifier. Default="logistic_regression".
            model="logistic_regression",
            model_params={
                "regParam": best_reg,
                "maxIter": 10,
            },  # Optional (dict): estimator hyperparameters. Default=None.
            save_model_to="folder"
            if save_dir
            else "none",  # Optional (str): folder, mlflow or none. Default="folder".
            # Optional (str): artifact directory. Default="training_runs".
            output_dir=save_dir or "training_runs",
            n_tiles=4,  # Optional (int): number of score groups. Default=10.
        )
        df_predictions = result.oot_predictions.cache()
        print(result.metrics)
        ks_ntile(
            df=df_predictions,  # Required (DataFrame): scored observations.
            n_tiles=4,  # Optional (int): number of score groups. Default=10.
        ).show()
        auc_gini(
            df=df_predictions,  # Required (DataFrame): scored observations.
            n_tiles=4,  # Optional (int): number of score groups. Default=10.
        ).show()
        risk_table(
            df=df_predictions,  # Required (DataFrame): scored observations.
            n_tiles=4,  # Optional (int): number of score groups. Default=10.
        ).show()
        calculate_metrics(
            df=df_predictions,  # Required (DataFrame): scored observations.
            # Optional (list[str]): reporting groups. Default=None.
            group_columns=["segment"],
            n_tiles=4,  # Optional (int): number of score groups. Default=10.
        ).show()
        calculate_ntile(
            df=df_predictions,  # Required (DataFrame): scored observations.
            # Optional (list[str]): reporting groups. Default=None.
            group_columns=["segment"],
            n_tiles=4,  # Optional (int): number of score groups. Default=10.
        ).show()
        fitted = (
            load_model(
                path=result.model_uri,  # Required (str or Path): artifact location.
                format="spark",  # Optional (str): artifact format. Default="pickle".
                # Optional (type): class used to load the model. Default=None.
                model_class=PipelineModel,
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
