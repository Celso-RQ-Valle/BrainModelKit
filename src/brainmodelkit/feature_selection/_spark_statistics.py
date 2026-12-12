"""Spark ML statistics; dataset rows never leave Spark.

Usage, method algorithms, parameters, and examples:
https://github.com/Celso-RQ-Valle/BrainModelKit/blob/main/docs/feature_selection.md
"""

import math
from collections.abc import Sequence

from pyspark.ml.feature import VectorAssembler
from pyspark.ml.stat import ChiSquareTest, Correlation
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import BooleanType, NumericType

from ._selection import (
    SelectionResult,
    columns,
    correlation_result,
    integer,
    number,
    ranked,
)
from ._spark_quality import col, numeric, present


def supervised(
    df: DataFrame,
    target_col: str,
    feature_cols: Sequence[str],
    *,
    numeric_features: bool = True,
) -> list[str]:
    features = columns(df, feature_cols, target_col)
    if not isinstance(df.schema[target_col].dataType, (NumericType, BooleanType)):
        raise ValueError("Target must be numeric binary 0/1, not string labels")
    if (
        df.filter(~present(df, target_col) | ~col(target_col).isin(0, 1))
        .limit(1)
        .count()
    ):
        raise ValueError("Target must contain non-null binary 0/1 values")
    if df.select(col(target_col)).distinct().count() != 2:
        raise ValueError("Target must contain both binary classes")
    if numeric_features:
        numeric(df, features)
    return features


def vector_frame(
    df: DataFrame, features: list[str], target_col: str | None = None
) -> DataFrame:
    # Isolate native ML column names from user columns and avoid dot-name ambiguity.
    frame = df.select(
        *[col(f).cast("double").alias(f"x{i}") for i, f in enumerate(features)],
        *([col(target_col).cast("double").alias("label")] if target_col else []),
    )
    return VectorAssembler(
        inputCols=[f"x{i}" for i in range(len(features))], outputCol="features"
    ).transform(frame)


def correlation_filter(
    df: DataFrame,
    feature_cols: Sequence[str] | None = None,
    *,
    threshold: float = 0.9,
    method: str = "pearson",
    max_features: int = 256,
) -> SelectionResult:
    """Run native Spark Pearson or Spearman correlation filtering.

    Usage
    -----
    Use df (pyspark.sql.DataFrame) with columns 'income', 'age'.
    Import `brainmodelkit.feature_selection.pyspark` as `fs`, then call:

        result = fs.correlation_filter(
            df=df,  # Required: input rows for this operation (DataFrame). No default.
            # Ordered candidate names. Type: sequence[str].
            feature_cols=["income", "age"],  # Required, default=None.
            # Selection cutoff for the method-specific statistic.
            threshold=0.9,  # Optional: float. Default=0.9.
        )
        print(result.selected_features)

    Parameters, return fields, algorithm, assumptions, and complete examples:
    https://github.com/Celso-RQ-Valle/BrainModelKit/blob/main/docs/feature_selection/correlation_filter.md
    """
    features = columns(df, feature_cols)
    number(threshold, "threshold", maximum=1)
    integer(max_features, "max_features")
    if len(features) > max_features:
        raise ValueError(
            "Correlation exceeds max_features; prefilter or explicitly "
            "raise the matrix budget"
        )
    if method not in ("pearson", "spearman"):
        raise ValueError("method must be pearson or spearman")
    numeric(df, features)
    if df.limit(2).count() < 2:
        raise ValueError("Correlation requires at least two rows")
    frame = vector_frame(df, features)
    matrix = Correlation.corr(frame, "features", method).first()[0].toArray()
    return correlation_result(features, matrix, threshold, method)


def chi_square(
    df: DataFrame,
    target_col: str | None = None,
    feature_cols: Sequence[str] | None = None,
    *,
    max_p_value: float | None = 0.05,
    top_k: int | None = None,
    max_categories: int = 1000,
) -> SelectionResult:
    """Run Spark categorical independence tests on integer category codes.

    Unlike sklearn count-based chi2, Spark treats each distinct code as a category.

    Usage
    -----
    Use df (pyspark.sql.DataFrame) with columns 'count', 'indicator'. Include a non-
    null target column named target with both 0 and 1.
    Import `brainmodelkit.feature_selection.pyspark` as `fs`, then call:

        result = fs.chi_square(
            df=df,  # Required: input rows for this operation (DataFrame). No default.
            # Label column. Type: str.
            target_col="target",  # Required, default=None.
            # Ordered candidate names. Type: sequence[str].
            feature_cols=["count", "indicator"],  # Required, default=None.
            # Inclusive p-value cutoff.
            max_p_value=0.05,  # Optional: float | None. Default=0.05.
        )
        print(result.selected_features)

    Parameters, return fields, algorithm, assumptions, and complete examples:
    https://github.com/Celso-RQ-Valle/BrainModelKit/blob/main/docs/feature_selection/chi_square.md
    """
    features = supervised(df, target_col, feature_cols)
    integer(max_categories, "max_categories", 2)
    if max_p_value is not None:
        number(max_p_value, "max_p_value", maximum=1)
    counts = df.agg(
        *[F.countDistinct(col(f)).alias(f"v{i}") for i, f in enumerate(features)]
    ).first()
    if any(v > max_categories for v in counts):
        raise ValueError(
            "Chi-Square feature exceeds max_categories; bin/encode explicitly"
        )
    for f in features:
        if df.filter((col(f) < 0) | (col(f) != F.floor(col(f)))).limit(1).count():
            raise ValueError("Chi-Square requires nonnegative integer category codes")
    summary = ChiSquareTest.test(
        vector_frame(df, features, target_col), "features", "label"
    ).first()
    rows = [
        {
            "feature": f,
            "statistic": float(summary.statistics[i]),
            "p_value": float(summary.pValues[i]),
        }
        for i, f in enumerate(features)
    ]
    result = ranked(rows, "statistic", "chi_square", top_k=top_k)
    for i, row in enumerate(rows):
        row["selected"] = bool(
            row["selected"]
            and counts[i] > 1
            and math.isfinite(row["p_value"])
            and (max_p_value is None or row["p_value"] <= max_p_value)
        )
    result.metadata.update(max_p_value=max_p_value, input_semantics="categorical_codes")
    return result
