"""Small native Spark CV example."""

from pyspark.sql import SparkSession

from brainmodelkit.model_selection.pyspark import cross_validate

spark = SparkSession.builder.getOrCreate()
df = spark.createDataFrame([(float(i), i % 2) for i in range(20)], ["x", "target"])
result = cross_validate(
    df=df,  # Required (DataFrame): input rows.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=["x"],  # Required (list[str]): ordered predictors.
    model="logistic_regression",  # Required (str): classifier.
    cv=2,  # Optional (int): cross-validation folds. Default=5.
    n_tiles=2,  # Optional (int): number of score groups. Default=10.
)
print(result.fold_metrics)
print(result.summary)
