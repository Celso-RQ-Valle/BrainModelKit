"""Shared metric naming, constrained sampling, and final trial selection."""

import csv
import json
import math
import warnings
from pathlib import Path

from . import _ALIASES, normalize_search_space, resolve_metric


def metric_values(train, cv, oot):
    """Signed shifts retain the historical OOT minus reference convention."""
    if not train or set(train) != set(cv) or set(cv) != set(oot):
        raise ValueError(
            "Missing metrics: train, CV, and OOT must expose the same metrics"
        )
    values = {}
    for metric in cv:
        for prefix, source in (("train", train), ("cv", cv), ("oot", oot)):
            try:
                value = float(source[metric])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Missing or non-finite metric: {prefix}_{metric}"
                ) from exc
            if not math.isfinite(value):
                raise ValueError(f"Missing or non-finite metric: {prefix}_{metric}")
            values[f"{metric}_{prefix}"] = value
        for reference in ("train", "cv"):
            shift = values[f"{metric}_oot"] - values[f"{metric}_{reference}"]
            values[f"shift_{metric}_{reference}_oot"] = shift
            values[f"abs_shift_{metric}_{reference}_oot"] = abs(shift)
    # Preserve direct access to historical Optuna trial.user_attrs keys.
    values.update({old: values[new] for old, new in _ALIASES.items() if new in values})
    return values


def validate_features(feature_cols, target_col, cv):
    if not isinstance(cv, int) or isinstance(cv, bool) or cv < 2:
        raise ValueError("cv must be an integer >= 2")
    if isinstance(feature_cols, (str, bytes)) or feature_cols is None:
        raise ValueError("feature_cols must be a sequence of column names")
    try:
        features = list(feature_cols)
    except TypeError as exc:
        raise ValueError("feature_cols must be a sequence of column names") from exc
    if any(not isinstance(name, str) or not name for name in features):
        raise ValueError("feature_cols must contain non-empty column names")
    if not features or len(set(features)) != len(features) or target_col in features:
        raise ValueError(
            "feature_cols must be unique, non-empty, and exclude target_col"
        )
    return features


def validate_options(
    metrics,
    objective_metric,
    direction,
    n_trials,
    target_metric,
    target_limit,
    target_operator,
    search_space,
):
    requested = tuple(str(m).lower() for m in metrics)
    if not requested or any(m not in {"ks", "auc", "gini"} for m in requested):
        raise ValueError("metrics must contain only ks, auc, and gini")
    available = metric_values(*[{m: 0.0 for m in requested}] * 3)
    if not isinstance(objective_metric, str):
        raise ValueError("objective_metric must be a metric name")
    objective_metric = resolve_metric(objective_metric)
    if objective_metric not in available:
        raise ValueError("objective_metric must name a metric included in metrics")
    supplied = (
        target_metric is not None,
        target_limit is not None,
        target_operator is not None,
    )
    if any(supplied) and not all(supplied):
        raise ValueError(
            "Supply target_metric, target_limit, and target_operator together"
        )
    if target_metric is not None:
        if not isinstance(target_metric, str):
            raise ValueError("target_metric must be a metric name")
        target_metric = resolve_metric(target_metric)
        if target_metric not in available:
            raise ValueError("target_metric must name a metric included in metrics")
        if target_operator not in {"<=", ">="}:
            raise ValueError("target_operator must be <= or >=")
        if (
            isinstance(target_limit, bool)
            or not isinstance(target_limit, (int, float))
            or not math.isfinite(target_limit)
        ):
            raise ValueError("target_limit must be a finite number in decimal units")
    if direction not in {"maximize", "minimize"}:
        raise ValueError("direction must be maximize or minimize")
    if not isinstance(n_trials, int) or isinstance(n_trials, bool) or n_trials < 1:
        raise ValueError("n_trials must be an integer >= 1")
    if not isinstance(search_space, dict) or not search_space:
        raise ValueError("search_space must be a non-empty dictionary")
    if "lgbm_backend" in search_space:
        raise ValueError("lgbm_backend is a backend selector, not a search parameter")
    normalize_search_space(search_space)
    return requested, objective_metric, target_metric


def record_trial(trial, values, params, target_metric, limit, operator):
    for name, value in values.items():
        trial.set_user_attr(name, value)
    residual = 0.0
    phase = "objective"
    observed = None
    if target_metric is not None:
        observed = values[target_metric]
        residual = observed - limit
        if operator == ">=":
            residual = -residual
        if hasattr(trial, "set_constraint"):
            trial.set_constraint(resolve_metric(target_metric), residual)
        if "first_feasible_trial_number" not in trial.study.user_attrs:
            phase = "startup" if trial.number == 0 else "feasibility"
            if residual <= 0:
                trial.study.set_user_attr("first_feasible_trial_number", trial.number)
        else:
            phase = "constrained_objective"
    trial.set_user_attr("search_phase", phase)
    trial.set_user_attr("constraint_observed", observed)
    trial.set_user_attr(
        "constraint_metric", resolve_metric(target_metric) if target_metric else None
    )
    trial.set_user_attr("constraint_operator", operator)
    trial.set_user_attr("constraint_limit", limit)
    trial.set_user_attr("constraint_residual", residual)
    trial.set_user_attr("constraint_violation", max(0.0, residual))
    trial.set_user_attr("feasible", residual <= 0)
    trial.set_user_attr("parameters", params)


def constraint_values(trial):
    return (trial.user_attrs.get("constraint_residual", float("inf")),)


def make_study(optuna, name, direction, seed, constrained):
    options = {"seed": seed}
    if constrained:
        options["n_startup_trials"] = 1
    if constrained and not hasattr(optuna.trial.Trial, "set_constraint"):
        options["constraints_func"] = constraint_values
    return optuna.create_study(
        study_name=name,
        direction=direction,
        sampler=optuna.samplers.TPESampler(**options),
    )


def select_trial(study, direction, constrained):
    completed = [
        t
        for t in study.trials
        if t.state.name == "COMPLETE" and t.value is not None and math.isfinite(t.value)
    ]
    if not completed:
        raise ValueError(
            "Optimization produced no completed trials with finite metrics"
        )

    def rank(trial):
        violation = trial.user_attrs.get("constraint_violation", 0.0)
        objective = trial.value if direction == "minimize" else -trial.value
        return (violation > 0, violation, objective, trial.number)

    selected = min(completed, key=rank)
    feasible = selected.user_attrs["feasible"]
    if constrained and not feasible:
        attrs = selected.user_attrs
        metric = attrs["constraint_metric"]
        gap = ""
        if metric.startswith("abs_shift_") and attrs["constraint_operator"] == "<=":
            gap = (
                f" Observed gap {100 * attrs[metric]:.2f} percentage points, "
                f"limit {100 * attrs['constraint_limit']:.2f}, remaining violation "
                f"{100 * attrs['constraint_violation']:.2f} percentage points."
            )
        warnings.warn(
            f"No feasible trial: target was not achieved. Selecting least-violating "
            f"trial {selected.number} ({metric} "
            f"{attrs['constraint_operator']} {attrs['constraint_limit']}, "
            f"observed={attrs[metric]:.6g}, violation="
            f"{attrs['constraint_violation']:.6g}).{gap}",
            RuntimeWarning,
            stacklevel=2,
        )
    study.set_user_attr("selected_trial_number", selected.number)
    study.set_user_attr("constraint_satisfied", feasible if constrained else None)
    return selected


def trial_records(study):
    return [
        dict(
            trial=t.number,
            params=t.user_attrs.get("parameters", t.params),
            objective_value=t.value,
            objective_metric=study.user_attrs["objective_metric"],
            direction=study.direction.name.lower(),
            status=t.state.name,
            **{k: v for k, v in t.user_attrs.items() if resolve_metric(k) == k},
            **{
                f"param_{name}": value
                for name, value in t.user_attrs.get("parameters", t.params).items()
            },
            selected=t.number == study.user_attrs.get("selected_trial_number"),
        )
        for t in study.trials
    ]


def validate_trials_path(path):
    """Accept a local CSV destination independently of model persistence."""
    if path is None:
        return None
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("save_trials_path must name a local .csv file")
    if path.is_dir():
        raise ValueError("save_trials_path must name a file, not a directory")
    return path


def save_trial_records(rows, path):
    """Write the small trial summary on the driver, without collecting data rows."""
    if path is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(
            {
                key: json.dumps(value) if isinstance(value, (dict, list)) else value
                for key, value in row.items()
            }
            for row in rows
        )
    return str(path)
