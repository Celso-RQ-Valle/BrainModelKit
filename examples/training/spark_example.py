"""Run with a working local Spark/Java installation and .[pyspark]."""

from pyspark.sql import SparkSession

from brainmodelkit.pyspark import simulate_credit_data
from brainmodelkit.training.pyspark import train_model

spark = SparkSession.builder.master("local[2]").appName("TrainingExample").getOrCreate()
try:
    data, feature_cols = simulate_credit_data(
        # Existing Spark session. Omission obtains or creates a local session.
        spark_session=spark,  # Optional: SparkSession | None. Default=None.
        # Number of synthetic credit records.
        row_count=1000,  # Optional: int. Default=10000.
        # Number of numeric predictors to generate.
        feature_count=6,  # Optional: int. Default=20.
    )
    df_train, df_test = data.randomSplit([0.75, 0.25], seed=42)
    result = train_model(
        # Name for this training or selection run.
        run_name="random_forest_demo",  # Required: str. No default.
        # Binary label column (0/1 in these examples).
        target_col="default_flag",  # Required: str. No default.
        # Unique predictor names in model input order.
        feature_cols=feature_cols,  # Required: sequence[str]. No default.
        # Labeled rows used for fitting.
        df_train=df_train,  # Required: DataFrame. No default.
        # Random test rows for evaluation.
        df_oot=df_test,  # Required: DataFrame. No default.
        # Estimator or supported algorithm. Type: str or estimator.
        model="random_forest",  # Optional. Default='logistic_regression'.
        # Concrete estimator settings using backend-native names. Type: dict.
        model_params={
            "numTrees": 20,
            "maxDepth": 5,
            "seed": 42,
        },  # Optional. Default=None.
        # Rows with all predictors, label optional.
        df_scoring=df_test.drop("default_flag"),  # Optional: DataFrame. Default=None.
        # Artifact destination (folder, mlflow or none). Type: Literal['folder',
        # 'mlflow', 'none'].
        save_model_to="none",  # Optional. Default="folder".
    )
    print(result.metrics)
    print(result.output_dir)
    result.scoring_predictions.show(5)
finally:
    spark.stop()
