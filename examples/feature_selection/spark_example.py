"""Execute Spark RFE with a generated binary dataset."""

from pyspark.sql import SparkSession

from brainmodelkit.feature_selection.pyspark import rfe
from brainmodelkit.pyspark import simulate_credit_data

spark = SparkSession.builder.master("local[2]").appName("SparkRFE").getOrCreate()
try:
    data, candidate_feature_cols = simulate_credit_data(
        # Existing Spark session. Omission obtains or creates a local session.
        spark_session=spark,  # Optional: SparkSession | None. Default=None.
        # Number of synthetic credit records.
        row_count=1000,  # Optional: int. Default=10000.
        # Number of numeric predictors to generate.
        feature_count=6,  # Optional: int. Default=20.
    )
    df_train, df_validation = data.randomSplit([0.75, 0.25], seed=42)
    selection = rfe(
        # Name for this training or selection run.
        run_name="spark_random_forest_rfe",  # Required: str. No default.
        # Binary label column (0/1 in these examples).
        target_col="default_flag",  # Required: str. No default.
        # Labeled rows used for fitting.
        df_train=df_train,  # Required: DataFrame. No default.
        # Random validation holdout for selection.
        df_oot=df_validation,  # Required: DataFrame. No default.
        # Unique predictor names in model input order.
        feature_cols=candidate_feature_cols,  # Optional: sequence[str]. Default=None.
        # Estimator or supported algorithm. Type: str or estimator.
        model="random_forest",  # Optional. Default='logistic_regression'.
        # Concrete estimator settings using backend-native names. Type: dict.
        model_params={
            "numTrees": 20,
            "maxDepth": 5,
            "seed": 42,
        },  # Optional. Default=None.
        # Number of predictors removed per elimination round.
        step=2,  # Optional: int. Default=1.
        n_feat_final=3,  # Optional: number of predictors to retain (int). Default=1.
    )
    print(selection.selected_features)
    print(selection.training_result.metrics)
    print(selection.output_dir)
finally:
    spark.stop()
