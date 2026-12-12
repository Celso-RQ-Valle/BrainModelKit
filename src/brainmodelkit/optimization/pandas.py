"""Optuna optimization using Pandas and scikit-learn only."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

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


def _metric_values(target, score, names):
    import numpy as np

    from brainmodelkit.metrics.pandas import _calculate_auc_gini, calculate_ks

    if not np.isfinite(score).all():
        raise ValueError("Model returned non-finite class-1 probabilities")
    values = {}
    if "ks" in names:
        values["ks"] = calculate_ks(target, score)
    if "auc" in names or "gini" in names:
        values["auc"], values["gini"] = _calculate_auc_gini(target, score)
    return {name: float(values[name]) for name in names}


def _validate(df, target, features, label):
    import pandas as pd

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{label} must be a pandas DataFrame")
    missing = sorted(set([*features, target]) - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns in {label}: {missing}")
    if df[target].isna().any() or not df[target].isin([0, 1]).all():
        raise ValueError(f"`{target}` must contain only binary values 0 and 1.")
    if df[target].nunique() != 2:
        raise ValueError(f"{label} must contain both target classes")


def optimize(
    df_train: pd.DataFrame,
    df_oot: pd.DataFrame,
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
    target_metric: str | None = None,
    target_limit: float | None = None,
    target_operator: str | None = None,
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
    optuna = require_optuna("pandas")
    import numpy as np
    import pandas as pd

    from brainmodelkit.model_selection.pandas import _estimator, cross_validate
    from brainmodelkit.training.pandas import train_model

    save_model_to = destination(save_as, save_path)
    features = validate_features(feature_cols, target_col, cv)
    _validate(df_train, target_col, features, "df_train")
    if df_train[target_col].value_counts().min() < cv:
        raise ValueError("df_train requires at least cv samples of each class")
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
        )
        if (
            not np.isfinite(cv_result.fold_metrics[[m.upper() for m in requested]])
            .all()
            .all()
        ):
            raise ValueError("Cross-validation returned non-finite fold metrics")
        cv_values = {
            row["metric"].lower(): float(row["mean"])
            for _, row in cv_result.summary.iterrows()
        }
        fitted = _estimator(model, params, random_state).fit(
            df_train[features], df_train[target_col]
        )
        positive = list(fitted.classes_).index(1)
        score = fitted.predict_proba(df_oot[features])[:, positive]
        oot_values = _metric_values(df_oot[target_col], score, requested)
        train_score = fitted.predict_proba(df_train[features])[:, positive]
        train_values = _metric_values(df_train[target_col], train_score, requested)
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
        model=_estimator(model, selected_params, random_state),
        model_params=None,
        save_model_to=save_model_to,
        save_path=save_path,
    )
    return OptimizationResult(
        study,
        selected_params,
        float(selected.value),
        pd.DataFrame(rows),
        final.model,
        trials_path=saved_trials_path,
        selected_trial_number=selected.number,
        constraint_satisfied=selected.user_attrs["feasible"] if target_metric else None,
    )


__all__ = ["optimize"]
