"""Native Spark filters and model selection; input rows remain distributed."""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from brainmodelkit.feature_selection.pyspark import (
    completeness,
    correlation_filter,
    feature_importance_selection,
    information_value,
    variance_filter,
)

spark = SparkSession.builder.appName("NativeFeatureSelection").getOrCreate()
try:
    df = spark.range(300).select(
        (F.col("id") % 2).cast("int").alias("target"),
        ((F.col("id") % 2) + F.rand(42)).alias("signal"),
        F.rand(7).alias("noise"),
        F.lit(1.0).alias("constant"),
    )
    candidate_feature_cols = ["signal", "noise", "constant"]
    candidate_feature_cols = completeness(
        df=df,  # Required (DataFrame): input rows.
        # Required (list[str]): candidate predictors.
        feature_cols=candidate_feature_cols,
    ).selected_features
    candidate_feature_cols = variance_filter(
        df=df,  # Required (DataFrame): input rows.
        # Required (list[str]): candidate predictors.
        feature_cols=candidate_feature_cols,
    ).selected_features
    candidate_feature_cols = correlation_filter(
        df=df,  # Required (DataFrame): input rows.
        # Required (list[str]): candidate predictors.
        feature_cols=candidate_feature_cols,
    ).selected_features
    iv = information_value(
        df=df,  # Required (DataFrame): input rows.
        target_col="target",  # Required (str): binary target column (0/1).
        # Required (list[str]): candidate predictors.
        feature_cols=candidate_feature_cols,
        # Optional (float): minimum information value for retention. Default=None.
        min_iv=0.02,
    )
    iv.bin_details.show(truncate=False)
    if not iv.selected_features:
        raise ValueError("No features passed the screening thresholds")
    result = feature_importance_selection(
        df_train=df,  # Required (DataFrame): training population.
        target_col="target",  # Required (str): binary target column (0/1).
        feature_cols=iv.selected_features,  # Required (list[str]): ordered predictors.
        model="random_forest",  # Optional (str): classifier. Default="random_forest".
        # Optional (dict): estimator hyperparameters. Default=None.
        model_params={"numTrees": 10},
        top_k=1,  # Optional (int): feature limit. Default=None.
    )
    print(result.selected_features)
finally:
    spark.stop()
