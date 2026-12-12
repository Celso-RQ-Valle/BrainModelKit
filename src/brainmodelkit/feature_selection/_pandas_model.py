"""Estimator-based Pandas selection, without training persistence side effects.

Usage, method algorithms, parameters, and examples:
https://github.com/Celso-RQ-Valle/BrainModelKit/blob/main/docs/feature_selection.md
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from brainmodelkit.training._common import importance_records, require_lightgbm
from brainmodelkit.training.pandas import train_model

from ._evaluation import finalize_selection, validate_scoring_frame
from ._pandas_evaluation import validate_evaluation
from ._pandas_statistics import supervised
from ._selection import SelectionResult, number, ranked


def estimator(
    model: Any, model_params: dict | None = None, random_state: int = 42
) -> Any:
    if not isinstance(model, str):
        return clone(model).set_params(**(model_params or {}))
    choices = {
        "logistic_regression": LogisticRegression,
        "decision_tree": DecisionTreeClassifier,
        "random_forest": RandomForestClassifier,
        "gradient_boosting": GradientBoostingClassifier,
    }
    if model == "lightgbm":
        choices[model] = require_lightgbm().LGBMClassifier
    if model not in choices:
        raise ValueError(f"Unknown model: {model}")
    return choices[model](**{"random_state": random_state, **(model_params or {})})


def feature_importance_selection(
    df_train: pd.DataFrame,
    target_col: str | None = None,
    feature_cols: Sequence[str] | None = None,
    *,
    df_oot: pd.DataFrame | None = None,
    df_scoring: pd.DataFrame | None = None,
    run_name: str = "feature_selection",
    model: Any = "random_forest",
    model_params: dict | None = None,
    threshold: float | None = None,
    top_k: int | None = None,
    random_state: int = 42,
) -> SelectionResult:
    """Fit a classifier and rank native importance magnitudes.

    Usage
    -----
    Use df_train (pandas.DataFrame) with columns 'income', 'age'. Include a non-null
    target column named target with both 0 and 1.
    Import `brainmodelkit.feature_selection.pandas` as `fs`, then call:

        result = fs.feature_importance_selection(
            # Labeled rows used for fitting.
            df_train=df_train,  # Required: pd.DataFrame. No default.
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
    fitted = estimator(model, model_params, random_state).fit(
        df_train[features], df_train[target_col]
    )
    values = getattr(fitted, "feature_importances_", None)
    coefficients = getattr(fitted, "coef_", None)
    if values is None and coefficients is not None:
        coefficients = np.asarray(coefficients)
        values = (
            coefficients[0]
            if coefficients.shape[0] == 1
            else np.linalg.norm(coefficients, axis=0)
        )
    if values is None or len(values) != len(features) or not np.isfinite(values).all():
        raise ValueError("model must expose one finite native importance per feature")
    # Reuse training/RFE importance records, then restore input order.
    records = {r["feature"]: r for r in importance_records(features, values)}
    rows = [records[f] for f in features]
    if coefficients is not None:
        for i, row in enumerate(rows):
            row["coefficients"] = coefficients[:, i].tolist()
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
        model=fitted,
        df_scoring=df_scoring,
        run_name=run_name,
    )


def l1_selection(
    df_train: pd.DataFrame,
    target_col: str | None = None,
    feature_cols: Sequence[str] | None = None,
    *,
    df_oot: pd.DataFrame | None = None,
    df_scoring: pd.DataFrame | None = None,
    run_name: str = "feature_selection",
    C: float = 1.0,
    coefficient_tolerance: float = 1e-8,
    random_state: int = 42,
    max_iter: int = 1000,
) -> SelectionResult:
    """Select non-zero L1 logistic coefficients; scale features first.

    Usage
    -----
    Use df_train (pandas.DataFrame) with columns 'income', 'age'. Include a non-null
    target column named target with both 0 and 1.
    Import `brainmodelkit.feature_selection.pandas` as `fs`, then call:

        result = fs.l1_selection(
            # Labeled rows used for fitting.
            df_train=df_train,  # Required: pd.DataFrame. No default.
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
    number(C, "C")
    number(coefficient_tolerance, "coefficient_tolerance")
    if C == 0:
        raise ValueError("C must be > 0")
    supervised(df_train, target_col, feature_cols, binary=True)
    result = feature_importance_selection(
        df_train,
        target_col,
        feature_cols,
        model=LogisticRegression(
            penalty="l1",
            solver="liblinear",
            C=C,
            max_iter=max_iter,
            random_state=random_state,
        ),
    )
    result.method = "l1"
    result.metadata.update(C=C, coefficient_tolerance=coefficient_tolerance)
    for row in result.feature_table:
        row["selected"] = abs(row["importance"]) > coefficient_tolerance
    return finalize_selection(
        result,
        train_model,
        df_train=df_train,
        df_oot=df_oot,
        target_col=target_col,
        feature_cols=feature_cols,
        model=result.model,
        df_scoring=df_scoring,
        run_name=run_name,
    )


def permutation_importance_selection(
    model: Any,
    df: pd.DataFrame,
    target_col: str,
    feature_cols: Sequence[str],
    *,
    scoring: str = "roc_auc",
    n_repeats: int = 5,
    random_state: int = 42,
    threshold: float | None = None,
    top_k: int | None = None,
    n_jobs: int | None = None,
) -> SelectionResult:
    """Evaluate a fitted model by repeatedly permuting each feature.

    Usage
    -----
    Use df_validation (pandas.DataFrame) with columns 'income', 'age'. Include a
    non-null target column named target with both 0 and 1. Use held-out development
    rows for df_validation.
    Import `brainmodelkit.feature_selection.pandas` as `fs`, then call:

        result = fs.permutation_importance_selection(
            # Fit on training rows using the same ordered predictors.
            model=model,  # Required: fitted estimator. No default.
            # Input rows for this operation.
            df=df_validation,  # Required: pd.DataFrame. No default.
            # Binary label column (0/1 in these examples).
            target_col="target",  # Required: str. No default.
            # Unique predictor names in model input order.
            feature_cols=["income", "age"],  # Required: Sequence[str]. No default.
        )
        print(result.selected_features)

    Parameters, return fields, algorithm, assumptions, and complete examples:
    https://github.com/Celso-RQ-Valle/BrainModelKit/blob/main/docs/feature_selection/permutation_importance_selection.md
    """
    features = supervised(df, target_col, feature_cols)
    values = permutation_importance(
        model,
        df[features],
        df[target_col],
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    rows = [
        {"feature": f, "importance_mean": float(mean), "importance_std": float(std)}
        for f, mean, std in zip(
            features, values.importances_mean, values.importances_std, strict=True
        )
    ]
    return ranked(rows, "importance_mean", "permutation_importance", threshold, top_k)
