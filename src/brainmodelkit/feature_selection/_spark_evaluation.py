"""Native Spark validation for optional final-model OOT evaluation.

Usage, method algorithms, parameters, and examples:
https://github.com/Celso-RQ-Valle/BrainModelKit/blob/main/docs/feature_selection.md
"""

from collections.abc import Sequence

from pyspark.sql import DataFrame

from brainmodelkit.training._common import validate_columns

from ._spark_quality import col, numeric, present
from ._spark_statistics import supervised


def validate_evaluation(
    df_train: DataFrame,
    df_oot: DataFrame | None,
    df_scoring: DataFrame | None,
    target_col: str,
    feature_cols: Sequence[str],
) -> None:
    if df_oot is None:
        return
    features = supervised(df_train, target_col, feature_cols)
    validate_columns(features, target_col, [(df_oot, True), (df_scoring, False)])
    if (
        df_oot.filter(~present(df_oot, target_col) | ~col(target_col).isin(0, 1))
        .limit(1)
        .count()
    ):
        raise ValueError("OOT targets must be non-null binary 0/1 values")
    for frame in (df_oot, df_scoring):
        if frame is not None:
            numeric(frame, features)
