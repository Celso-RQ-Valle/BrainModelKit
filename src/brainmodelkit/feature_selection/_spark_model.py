"""Native Spark ML importance and L1 selection.

Usage, method algorithms, parameters, and examples:
https://github.com/Celso-RQ-Valle/BrainModelKit/blob/main/docs/feature_selection.md
"""

import math
from collections.abc import Sequence
from typing import Any

from pyspark.ml.classification import (
    DecisionTreeClassifier,
    GBTClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.sql import DataFrame

from brainmodelkit.training._common import importance_records
from brainmodelkit.training.pyspark import train_model

from ._evaluation import finalize_selection, validate_scoring_frame
from ._selection import SelectionResult, number, ranked
from ._spark_evaluation import validate_evaluation
from ._spark_statistics import supervised, vector_frame


def feature_importance_selection(
    df_train: DataFrame,
    target_col: str | None = None,
    feature_cols: Sequence[str] | None = None,
    *,
    df_oot: DataFrame | None = None,
    df_scoring: DataFrame | None = None,
    run_name: str = "feature_selection",
    n_tiles: int = 10,
    model: Any = "random_forest",
    model_params: dict | None = None,
    threshold: float | None = None,
    top_k: int | None = None,
    random_state: int = 42,
) -> SelectionResult:
    """Fit a Spark classifier and rank its native importance vector.

    Usage
    -----
    Use df_train (pyspark.sql.DataFrame) with columns 'income', 'age'. Include a
    non-null target column named target with both 0 and 1.
    Import `brainmodelkit.feature_selection.pyspark` as `fs`, then call:

        result = fs.feature_importance_selection(
            # Labeled rows used for fitting.
            df_train=df_train,  # Required: DataFrame. No default.
            # Label column. Type: str.
            target_col="target",  # Required, default=None.
            # Ordered candidate names. Type: sequence[str].
            feature_cols=["income", "age"],  # Required, default=None.
            # Maximum number of highest-ranked features.
            top_k=1,  # Optional: int | None. Default=None.
        )
        print(result.selected_features)

    Parameters, return fields, algorithm, assumptions, and complete examples:
    https://github.com/Celso-RQ-Valle/BrainModelKit/blob/main/docs/feature_selection/feature_importance_selection.md
    """
    validate_scoring_frame(df_oot, df_scoring)
    validate_evaluation(df_train, df_oot, df_scoring, target_col, feature_cols)
    features = supervised(df_train, target_col, feature_cols)
    choices = {
        "logistic_regression": LogisticRegression,
        "decision_tree": DecisionTreeClassifier,
        "random_forest": RandomForestClassifier,
        "gradient_boosting": GBTClassifier,
    }
    if isinstance(model, str):
        if model == "lightgbm":
            try:
                from synapse.ml.lightgbm import LightGBMClassifier
            except ImportError as exc:
                raise ImportError(
                    "Spark LightGBM requires SynapseML. Install BrainModelKit with "
                    "'brainmodelkit[synapseml]' and attach the matching SynapseML "
                    "JVM package before starting Spark."
                ) from exc
            choices[model] = LightGBMClassifier
        if model not in choices:
            raise ValueError(f"Unknown model: {model}")
        fitted_estimator = choices[model]()
    else:
        fitted_estimator = model.copy({})
    if fitted_estimator.hasParam("seed"):
        fitted_estimator.set(fitted_estimator.getParam("seed"), random_state)
    fitted_estimator.setParams(**(model_params or {}))
    fitted_estimator.set(fitted_estimator.getParam("featuresCol"), "features")
    fitted_estimator.set(fitted_estimator.getParam("labelCol"), "label")
    fitted = fitted_estimator.fit(vector_frame(df_train, features, target_col))
    values = getattr(fitted, "featureImportances", None)
    coefficients = getattr(fitted, "coefficients", None)
    if values is None:
        values = coefficients
    if values is None and hasattr(fitted, "getFeatureImportances"):
        values = fitted.getFeatureImportances()
    if (
        values is None
        or len(values) != len(features)
        or any(not math.isfinite(v) for v in values)
    ):
        raise ValueError("model must expose one finite native importance per feature")
    records = {r["feature"]: r for r in importance_records(features, values)}
    rows = [records[f] for f in features]
    if coefficients is not None:
        for i, row in enumerate(rows):
            row["coefficients"] = [float(coefficients[i])]
    result = ranked(
        rows, "importance", "feature_importance", threshold, top_k, absolute=True
    )
    result.model = fitted
    return finalize_selection(
        result,
        train_model,
        df_train=df_train,
        df_oot=df_oot,
        target_col=target_col,
        feature_cols=features,
        model=fitted_estimator,
        df_scoring=df_scoring,
        run_name=run_name,
        n_tiles=n_tiles,
    )


def l1_selection(
    df_train: DataFrame,
    target_col: str | None = None,
    feature_cols: Sequence[str] | None = None,
    *,
    df_oot: DataFrame | None = None,
    df_scoring: DataFrame | None = None,
    run_name: str = "feature_selection",
    n_tiles: int = 10,
    reg_param: float = 0.1,
    coefficient_tolerance: float = 1e-8,
    max_iter: int = 100,
) -> SelectionResult:
    """Select non-zero coefficients from native Spark L1 logistic regression.

    Usage
    -----
    Use df_train (pyspark.sql.DataFrame) with columns 'income', 'age'. Include a
    non-null target column named target with both 0 and 1.
    Import `brainmodelkit.feature_selection.pyspark` as `fs`, then call:

        result = fs.l1_selection(
            # Labeled rows used for fitting.
            df_train=df_train,  # Required: DataFrame. No default.
            # Label column. Type: str.
            target_col="target",  # Required, default=None.
            # Ordered candidate names. Type: sequence[str].
            feature_cols=["income", "age"],  # Required, default=None.
        )
        print(result.selected_features)

    Parameters, return fields, algorithm, assumptions, and complete examples:
    https://github.com/Celso-RQ-Valle/BrainModelKit/blob/main/docs/feature_selection/l1_selection.md
    """
    validate_scoring_frame(df_oot, df_scoring)
    validate_evaluation(df_train, df_oot, df_scoring, target_col, feature_cols)
    number(reg_param, "reg_param")
    number(coefficient_tolerance, "coefficient_tolerance")
    result = feature_importance_selection(
        df_train,
        target_col,
        feature_cols,
        model="logistic_regression",
        model_params={
            "elasticNetParam": 1.0,
            "regParam": reg_param,
            "maxIter": max_iter,
        },
    )
    result.method = "l1"
    result.metadata.update(
        reg_param=reg_param, coefficient_tolerance=coefficient_tolerance
    )
    for row in result.feature_table:
        row["selected"] = abs(row["importance"]) > coefficient_tolerance
    return finalize_selection(
        result,
        train_model,
        df_train=df_train,
        df_oot=df_oot,
        target_col=target_col,
        feature_cols=feature_cols,
        model=LogisticRegression(
            elasticNetParam=1.0, regParam=reg_param, maxIter=max_iter
        ),
        df_scoring=df_scoring,
        run_name=run_name,
        n_tiles=n_tiles,
    )
