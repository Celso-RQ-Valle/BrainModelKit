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
        df=df,  # Required: input rows for this operation (DataFrame). No default.
        # Ordered candidate predictor names. Type: Sequence[str] | None.
        feature_cols=candidate_feature_cols,  # Required, default=None.
    ).selected_features
    candidate_feature_cols = variance_filter(
        df=df,  # Required: input rows for this operation (DataFrame). No default.
        # Ordered candidate predictor names. Type: Sequence[str] | None.
        feature_cols=candidate_feature_cols,  # Required, default=None.
    ).selected_features
    candidate_feature_cols = correlation_filter(
        df=df,  # Required: input rows for this operation (DataFrame). No default.
        # Ordered candidate predictor names. Type: Sequence[str] | None.
        feature_cols=candidate_feature_cols,  # Required, default=None.
    ).selected_features
    iv = information_value(
        df=df,  # Required: input rows for this operation (DataFrame). No default.
        # Label column. Type: str.
        target_col="target",  # Required, default=None.
        # Ordered candidate predictor names. Type: Sequence[str] | None.
        feature_cols=candidate_feature_cols,  # Required, default=None.
        # Minimum information value for retention.
        min_iv=0.02,  # Optional: float | None. Default=None.
    )
    iv.bin_details.show(truncate=False)
    if not iv.selected_features:
        raise ValueError("No features passed the screening thresholds")
    result = feature_importance_selection(
        df_train=df,  # Required: labeled rows used for fitting (DataFrame). No default.
        # Label column. Type: str.
        target_col="target",  # Required, default=None.
        # Ordered candidate predictor names. Type: Sequence[str] | None.
        feature_cols=iv.selected_features,  # Required for this selector. Default=None.
        # Estimator or supported algorithm.
        model="random_forest",  # Optional: str or estimator. Default='random_forest'.
        # Concrete estimator settings using backend-native names.
        model_params={"numTrees": 10},  # Optional: dict | None. Default=None.
        # Maximum number of highest-ranked predictors.
        top_k=1,  # Optional: int | None. Default=None.
    )
    print(result.selected_features)
finally:
    spark.stop()
