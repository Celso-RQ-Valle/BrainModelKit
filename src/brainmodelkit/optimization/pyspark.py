"""Optuna optimization using native Spark ML and distributed data."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pyspark.sql import DataFrame

from brainmodelkit.metrics.pyspark import auc_gini, ks_ntile
from brainmodelkit.model_selection.pyspark import _pipeline, cross_validate
from brainmodelkit.training._spark_estimators import validate_backend

from . import OptimizationResult, destination, require_optuna, suggest_parameters
from ._common import (
    make_study,
    metric_values,
    record_trial,
    save_trial_records,
    select_trial,
    trial_records,
    validate_features,
    validate_options,
    validate_trials_path,
)


def _validate(df, target, features, label):
    missing = sorted(set([*features, target]) - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns in {label}: {missing}")
    from pyspark.sql import functions as F

    labels = {row[0] for row in df.select(F.col(target)).distinct().limit(3).collect()}
    if labels != {0, 1}:
        raise ValueError(f"{label}.{target} must contain both binary values 0 and 1.")


def _metrics(scored, target, names, n_tiles):
    values = {}
    if "ks" in names:
        values["ks"] = float(
            ks_ntile(df=scored, target=target, n_tiles=n_tiles).first()["KS"]
        )
    if "auc" in names or "gini" in names:
        row = auc_gini(df=scored, target_column=target, n_tiles=n_tiles).first()
        if "auc" in names:
            values["auc"] = float(row["auc"])
        if "gini" in names:
            values["gini"] = float(row["gini"])
    return values


def optimize(
    df_train: DataFrame,
    df_oot: DataFrame,
    target_col: str,
    feature_cols: Sequence[str],
    model: Any,
    search_space: dict[str, Any],
    objective_metric: str = "ks",
    direction: str = "maximize",
    n_trials: int = 50,
    cv: int = 5,
    metrics: Sequence[str] = ("ks", "auc", "gini"),
    save_as: str | None = None,
    save_path: str | None = None,
    study_name: str | None = None,
    random_state: int = 42,
    n_tiles: int = 10,
    target_metric: str | None = None,
    target_limit: float | None = None,
    target_operator: str | None = None,
    lgbm_backend: str = "default",
    save_trials_path: str | None = None,
) -> OptimizationResult:
    """Tune with CV/train/OOT metrics; OOT used for selection is validation data.

    Pass labeled training rows as df_train and separate tuning validation rows
    as df_oot. Both need the ordered feature_cols and a binary 0/1 target_col.
    Keep a separate final out-of-time population for evaluation after tuning.
    Feature names stay fixed across trials. Each search_space entry accepts a
    numeric interval list, singleton list, boolean pair, typed specification
    dictionary or callable taking an Optuna trial. OptimizationResult.best_params
    maps parameter names to chosen estimator values for train_model. Optionally
    save parameters and metrics for every trial to a local CSV using
    save_trials_path, independently of model persistence. Existing files are
    overwritten; the path is returned as result.trials_path.
    """
    trials_path = validate_trials_path(save_trials_path)
    validate_backend(lgbm_backend)
    optuna = require_optuna("pyspark")
    from brainmodelkit.training.pyspark import train_model

    save_model_to = destination(save_as, save_path)
    features = validate_features(feature_cols, target_col, cv)
    _validate(df_train, target_col, features, "df_train")
    _validate(df_oot, target_col, features, "df_oot")
    requested, objective_metric, target_metric = validate_options(
        metrics,
        objective_metric,
        direction,
        n_trials,
        target_metric,
        target_limit,
        target_operator,
        search_space,
    )

    from pyspark.ml.functions import vector_to_array

    def objective(trial):
        params = suggest_parameters(trial, search_space)
        trial.set_user_attr("parameters", params)
        cv_result = cross_validate(
            df_train,
            target_col,
            features,
            model,
            model_params=params,
            cv=cv,
            metrics=requested,
            random_state=random_state,
            n_tiles=n_tiles,
            lgbm_backend=lgbm_backend,
        )
        cv_values = {
            row["metric"].lower(): float(row["mean"]) for row in cv_result.summary
        }
        fitted = _pipeline(
            features, target_col, model, params, random_state, lgbm_backend
        ).fit(df_train)
        scored = fitted.transform(df_oot).withColumn(
            "score", vector_to_array("probability")[1]
        )
        oot_values = _metrics(scored, target_col, requested, n_tiles)
        train_scored = fitted.transform(df_train).withColumn(
            "score", vector_to_array("probability")[1]
        )
        train_values = _metrics(train_scored, target_col, requested, n_tiles)
        values = metric_values(train_values, cv_values, oot_values)
        record_trial(
            trial, values, params, target_metric, target_limit, target_operator
        )
        return values[objective_metric]

    study = make_study(
        optuna, study_name, direction, random_state, target_metric is not None
    )
    study.set_user_attr("objective_metric", objective_metric)
    if target_metric is not None:
        study.set_user_attr(
            "constraint",
            {
                "metric": target_metric,
                "limit": target_limit,
                "operator": target_operator,
            },
        )
    study.optimize(objective, n_trials=n_trials)
    selected = select_trial(study, direction, target_metric is not None)
    selected_params = dict(selected.user_attrs["parameters"])
    rows = trial_records(study)
    saved_trials_path = save_trial_records(rows, trials_path)
    final = train_model(
        study_name or "optimization",
        target_col,
        features,
        df_train,
        df_oot,
        model=model,
        model_params=selected_params,
        save_model_to=save_model_to,
        save_path=save_path,
        n_tiles=n_tiles,
        lgbm_backend=lgbm_backend,
        random_state=random_state,
    )
    return OptimizationResult(
        study,
        selected_params,
        float(selected.value),
        rows,
        final.model,
        trials_path=saved_trials_path,
        selected_trial_number=selected.number,
        constraint_satisfied=selected.user_attrs["feasible"] if target_metric else None,
    )


__all__ = ["optimize"]
