"""Run with a working local Spark/Java installation and .[pyspark]."""

from pyspark.sql import SparkSession

from brainmodelkit.pyspark import simulate_credit_data
from brainmodelkit.training.pyspark import train_model

spark = SparkSession.builder.master("local[2]").appName("TrainingExample").getOrCreate()
try:
    data, feature_cols = simulate_credit_data(
        # Optional (SparkSession): session for generating rows. Default=None.
        spark_session=spark,
        row_count=1000,  # Optional (int): number of synthetic rows. Default=10000.
        feature_count=6,  # Optional (int): number of synthetic predictors. Default=20.
    )
    df_train, df_test = data.randomSplit([0.75, 0.25], seed=42)
    result = train_model(
        run_name="random_forest_demo",  # Required (str): training run identifier.
        target_col="default_flag",  # Required (str): binary target column (0/1).
        feature_cols=feature_cols,  # Required (list[str]): ordered predictors.
        df_train=df_train,  # Required (DataFrame): training population.
        df_oot=df_test,  # Required (DataFrame): held-out evaluation.
        # Optional (str): classifier. Default="logistic_regression".
        model="random_forest",
        model_params={
            "numTrees": 20,
            "maxDepth": 5,
            "seed": 42,
        },  # Optional (dict): estimator hyperparameters. Default=None.
        # Optional (DataFrame): rows to score. Default=None.
        df_scoring=df_test.drop("default_flag"),
        # Optional (str): folder, mlflow or none. Default="folder".
        save_model_to="none",
    )
    print(result.metrics)
    print(result.output_dir)
    result.scoring_predictions.show(5)
finally:
    spark.stop()
