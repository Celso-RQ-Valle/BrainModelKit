"""Small native Spark CV example."""

from pyspark.sql import SparkSession

from brainmodelkit.model_selection.pyspark import cross_validate

spark = SparkSession.builder.getOrCreate()
df = spark.createDataFrame([(float(i), i % 2) for i in range(20)], ["x", "target"])
result = cross_validate(
    df=df,  # Required: input rows for this operation (DataFrame). No default.
    # Binary label column (0/1 in these examples).
    target_col="target",  # Required: str. No default.
    # Unique predictor names in model input order.
    feature_cols=["x"],  # Required: Sequence[str]. No default.
    # Estimator or supported algorithm.
    model="logistic_regression",  # Required: str or estimator. No default.
    cv=2,  # Optional: number of validation folds (int). Default=5.
    n_tiles=2,  # Optional: number of ordered score groups (int). Default=10.
)
print(result.fold_metrics)
print(result.summary)
