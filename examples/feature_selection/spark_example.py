"""Execute Spark RFE with a generated binary dataset."""

from pyspark.sql import SparkSession

from brainmodelkit.feature_selection.pyspark import rfe
from brainmodelkit.pyspark import simulate_credit_data

spark = SparkSession.builder.master("local[2]").appName("SparkRFE").getOrCreate()
try:
    data, candidate_feature_cols = simulate_credit_data(
        # Optional (SparkSession): session for generating rows. Default=None.
        spark_session=spark,
        row_count=1000,  # Optional (int): number of synthetic rows. Default=10000.
        feature_count=6,  # Optional (int): number of synthetic predictors. Default=20.
    )
    df_train, df_validation = data.randomSplit([0.75, 0.25], seed=42)
    selection = rfe(
        run_name="spark_random_forest_rfe",  # Required (str): training run identifier.
        target_col="default_flag",  # Required (str): binary target column (0/1).
        df_train=df_train,  # Required (DataFrame): training population.
        df_oot=df_validation,  # Required (DataFrame): development validation rows.
        # Optional (list[str]): candidate predictors. Default=None.
        feature_cols=candidate_feature_cols,
        # Optional (str): classifier. Default="logistic_regression".
        model="random_forest",
        model_params={
            "numTrees": 20,
            "maxDepth": 5,
            "seed": 42,
        },  # Optional (dict): estimator hyperparameters. Default=None.
        step=2,  # Optional (int): predictors removed per round. Default=1.
        n_feat_final=3,  # Optional (int): predictors to retain. Default=1.
    )
    print(selection.selected_features)
    print(selection.training_result.metrics)
    print(selection.output_dir)
finally:
    spark.stop()
