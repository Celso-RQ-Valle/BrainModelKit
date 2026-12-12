"""Train probability-producing scikit-learn compatible binary classifiers."""

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from pandas import DataFrame
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from brainmodelkit.cube_analysis.pandas import calculate_metrics as calculate_cube
from brainmodelkit.metrics.pandas import _calculate_auc_gini, calculate_ks

from ._common import (
    DEFAULT_DESTINATION,
    TrainingResult,
    finalize_run,
    importance_records,
    require_lightgbm,
    resolve_execution,
    validate_columns,
)


def train_model(
    run_name: str,
    target_col: str,
    feature_cols: Sequence[str],
    df_train: DataFrame,
    df_oot: DataFrame,
    model="logistic_regression",
    *,
    model_params: dict[str, Any] | None = None,
    df_scoring: DataFrame | None = None,
    output_dir="training_runs",
    save_model_to: Literal["folder", "mlflow", "none"] = DEFAULT_DESTINATION,
    run_as: str | None = None,
    runs_as: str | None = None,
    model_format: str | None = None,
    mlflow_logging=None,
    signature=False,
    save_path: str | None = None,
    save_format: str | None = None,
    save_metadata: bool = True,
    analysis_cube=None,
) -> TrainingResult:
    """Fit a fresh estimator and return OOT KS/AUC/Gini and class-1 scores.

    ``model`` is logistic_regression, random_forest, gradient_boosting,
    lightgbm, or a cloneable estimator exposing predict_proba. Labels must be
    0/1, with both classes in training. Inputs are not modified. Preprocess
    features before calling, or pass a scikit-learn Pipeline. Signature applies
    to MLflow's native predict output (class labels), not the added score column.
    df_train and df_oot must contain target_col and every name in feature_cols.
    Supply an ordered list or tuple of unique predictors. Labels must be non-null
    0/1 and training needs both classes. df_scoring needs only the predictors.
    model_params contains concrete estimator keyword values; None supplies no
    overrides. Use the returned TrainingResult.model, .metrics and .oot_predictions
    to inspect the fitted estimator, evaluation metrics and class-1 scores.
    save_model_to selects folder (default), mlflow, or none. Folder runs save
    the model and reports under output_dir. model_format independently selects
    folder serialization (pickle for Pandas, spark for PySpark by default).
    run_as and runs_as are deprecated aliases for save_model_to.
    signature is used only with MLflow; folder options are ignored elsewhere.
    Legacy save_path, save_format and mlflow_logging are deprecated.
    save_metadata controls only legacy external model sidecars.
    """
    save_model_to, model_format = resolve_execution(
        "sklearn",
        save_model_to,
        model_format,
        mlflow_logging,
        save_path,
        save_format,
        signature,
        run_as=run_as,
        runs_as=runs_as,
    )
    features = validate_columns(
        feature_cols,
        target_col,
        [(df_train, True), (df_oot, True), (df_scoring, False)],
    )
    for frame in (df_train, df_oot):
        if not frame[target_col].isin([0, 1]).all():
            raise ValueError("Targets must be non-null binary 0/1 values")
    if df_train[target_col].nunique() != 2:
        raise ValueError("Training requires both target classes")
    if isinstance(model, str):
        choices = {
            "logistic_regression": LogisticRegression,
            "random_forest": RandomForestClassifier,
            "gradient_boosting": GradientBoostingClassifier,
        }
        if model == "lightgbm":
            choices[model] = require_lightgbm().LGBMClassifier
        if model not in choices:
            raise ValueError(f"Unknown model: {model}")
        estimator = choices[model](**(model_params or {}))
    else:
        estimator = clone(model).set_params(**(model_params or {}))
    if not hasattr(estimator, "predict_proba"):
        raise TypeError("model must implement predict_proba")
    fitted = estimator.fit(df_train[features], df_train[target_col])
    positive = list(fitted.classes_).index(1)

    def score(frame):
        if frame is None:
            return None
        result = frame.copy()
        result["score"] = (
            fitted.predict_proba(frame[features])[:, positive]
            if len(frame)
            else np.array([], dtype=float)
        )
        return result

    oot = score(df_oot)
    auc, gini = _calculate_auc_gini(oot[target_col], oot["score"])
    metrics = {
        "oot_ks": calculate_ks(oot[target_col], oot["score"]),
        "oot_auc": auc,
        "oot_gini": gini,
    }
    cube = (
        calculate_cube(
            df=oot,
            group_columns=analysis_cube,
            target_column=target_col,
        )
        if analysis_cube is not None
        else None
    )
    values = getattr(fitted, "feature_importances_", None)
    if values is None and hasattr(fitted, "coef_"):
        values = fitted.coef_[0]
    result = TrainingResult(
        fitted,
        oot,
        score(df_scoring),
        metrics,
        importance_records(features, values),
        None,
        analysis_cube=cube,
    )
    return finalize_run(
        result,
        run_name,
        "sklearn",
        features,
        target_col,
        fitted.get_params(deep=False),
        output_dir,
        save_model_to,
        model_format,
        signature,
        df_train,
        save_path=save_path,
        save_metadata=save_metadata,
    )
