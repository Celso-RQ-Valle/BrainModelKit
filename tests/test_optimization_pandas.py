"""Focused Optuna optimization contracts for the Pandas backend."""

import pandas as pd
import pytest
from sklearn.datasets import make_classification

from brainmodelkit.optimization.pandas import optimize

optuna = pytest.importorskip("optuna")


@pytest.fixture
def frames():
    x, y = make_classification(
        n_samples=50, n_features=2, n_informative=2, n_redundant=0, random_state=3
    )
    frame = pd.DataFrame(x, columns=["x1", "x2"])
    frame["target"] = y
    return frame.iloc[:35].copy(), frame.iloc[35:].copy()


def test_fit_budget_and_final_refit_exclude_validation(frames, monkeypatch):
    from sklearn.tree import DecisionTreeClassifier

    train, validation = frames
    fitted_rows = []
    original_fit = DecisionTreeClassifier.fit

    def track_fit(estimator, x, y, **kwargs):
        fitted_rows.append(set(x.index))
        return original_fit(estimator, x, y, **kwargs)

    monkeypatch.setattr(DecisionTreeClassifier, "fit", track_fit)
    optimize(
        train,
        validation,
        "target",
        ["x1"],
        "decision_tree",
        {"max_depth": [2]},
        n_trials=2,
        cv=3,
    )
    assert len(fitted_rows) == 2 * (3 + 1) + 1
    assert all(rows.isdisjoint(validation.index) for rows in fitted_rows)
    assert fitted_rows[-1] == set(train.index)


@pytest.mark.parametrize(
    "space",
    [
        {"C": {"type": "float", "low": 0.1, "high": 1.0}},
        {"C": [0.1, 1.0], "max_iter": [1000]},
    ],
)
def test_optimization_uses_cv_and_returns_diagnostics(frames, space):
    train, oot = frames
    result = optimize(
        train,
        oot,
        "target",
        ["x1", "x2"],
        "logistic_regression",
        space,
        n_trials=2,
        cv=2,
        save_as="none",
        study_name="test-study",
    )
    assert result.trials_path is None
    assert result.constraint_satisfied is None
    assert set(result.trials.search_phase) == {"objective"}
    assert result.best_model is not None
    assert len(result.trials) == 2
    assert {"ks_cv", "ks_oot", "shift_ks_cv_oot", "params"}.issubset(result.trials)
    assert result.best_value == result.study.best_value
    assert all("cv_ks" in trial.user_attrs for trial in result.study.trials)
    if isinstance(space["C"], list):
        assert all(0.1 <= trial.params["C"] <= 1.0 for trial in result.study.trials)
        assert any(0.1 < trial.params["C"] < 1.0 for trial in result.study.trials)
        assert result.best_params["max_iter"] == 1000
        assert result.best_model.max_iter == 1000
        assert result.best_params["C"] == result.best_model.C


def test_intervals_sample_interior_values_and_preserve_types():
    from brainmodelkit.optimization import suggest_parameters

    trial = optuna.trial.FixedTrial(
        {"leaf": 537, "depth": None, "rate": 0.2, "fixed": 100, "mixed": 1.5}
    )
    params = suggest_parameters(
        trial,
        {
            "leaf": [200, 1000],
            "depth": {"type": "categorical", "choices": [None, 3]},
            "fixed": [100],
            "mixed": [1, 2.0],
            "rate": [0.1, 0.3],
        },
    )
    assert params == {
        "leaf": 537,
        "depth": None,
        "rate": 0.2,
        "fixed": 100,
        "mixed": 1.5,
    }
    assert isinstance(trial.distributions["leaf"], optuna.distributions.IntDistribution)
    assert isinstance(
        trial.distributions["rate"], optuna.distributions.FloatDistribution
    )
    assert isinstance(
        trial.distributions["mixed"], optuna.distributions.FloatDistribution
    )


@pytest.mark.parametrize(
    "choices",
    [
        [],
        [float("inf")],
        [float("nan")],
        [15, 31, 63],
        [1000, 200],
        [True, 2],
        [False, 1],
        [0, True],
        [False, True, False],
        [None, 3],
        ["a", "b"],
        [0, float("inf")],
        [float("nan"), 1],
        [[200, 1000]],
        [{"low": 200}],
    ],
)
def test_invalid_intervals(choices):
    from brainmodelkit.optimization import suggest_parameters

    with pytest.raises(ValueError, match="Interval"):
        suggest_parameters(optuna.trial.FixedTrial({}), {"leaf": choices})


@pytest.mark.parametrize("value", [100, 0.1, "gini", True, False, None])
def test_fixed_singletons_are_recorded_and_preserve_types(value):
    from brainmodelkit.optimization import suggest_parameters

    study = optuna.create_study()
    trial = study.ask()
    params = suggest_parameters(trial, {"setting": [value]})
    study.tell(trial, 1.0)
    assert params == {"setting": value}
    assert type(params["setting"]) is type(value)
    assert study.trials[0].params == params


def test_equal_bounds_remain_backward_compatible():
    from brainmodelkit.optimization import suggest_parameters

    assert suggest_parameters(
        optuna.trial.FixedTrial({"size": 100}), {"size": [100, 100]}
    ) == {"size": 100}


@pytest.mark.parametrize("choices", [[False, True], [True, False]])
@pytest.mark.parametrize("value", [False, True])
def test_boolean_choices_preserve_type_and_distribution(choices, value):
    from brainmodelkit.optimization import suggest_parameters

    trial = optuna.trial.FixedTrial({"fit_intercept": value})
    params = suggest_parameters(trial, {"fit_intercept": choices})
    assert params["fit_intercept"] is value
    distribution = trial.distributions["fit_intercept"]
    assert isinstance(distribution, optuna.distributions.CategoricalDistribution)
    assert distribution.choices == tuple(choices)


def test_boolean_choices_reach_fitted_model(frames):
    train, validation = frames
    result = optimize(
        train,
        validation,
        "target",
        ["x1", "x2"],
        "logistic_regression",
        {"fit_intercept": [False, True]},
        n_trials=2,
        cv=2,
        save_as="none",
    )
    assert type(result.best_params["fit_intercept"]) is bool
    assert result.best_model.fit_intercept is result.best_params["fit_intercept"]
    assert all(type(t.params["fit_intercept"]) is bool for t in result.study.trials)


def test_optimization_rejects_oot_schema(frames):
    train, oot = frames
    with pytest.raises(ValueError, match="oot_df"):
        optimize(
            train,
            oot.drop(columns="target"),
            "target",
            ["x1", "x2"],
            "logistic_regression",
            {"C": {"type": "float", "low": 0.1, "high": 1.0}},
            n_trials=1,
            save_as="none",
        )


@pytest.mark.parametrize("constrained", [False, True])
def test_save_trials_csv_with_parameters_and_metrics(frames, tmp_path, constrained):
    import json

    train, validation = frames
    path = tmp_path / "reports" / "trials.csv"
    options = (
        {
            "target_metric": "train_oot_ks_abs_shift",
            "target_limit": 1.0,
            "target_operator": "<=",
        }
        if constrained
        else {}
    )
    result = optimize(
        train,
        validation,
        "target",
        ["x1", "x2"],
        "logistic_regression",
        {"C": [0.1, 1.0], "max_iter": [1000]},
        n_trials=3,
        cv=2,
        save_as="none",
        save_trials_path=path,
        **options,
    )
    saved = pd.read_csv(path)
    assert result.trials_path == str(path)
    assert len(saved) == 3
    assert saved.selected.sum() == 1
    chosen = saved.loc[saved.selected].iloc[0]
    assert chosen.trial == result.selected_trial_number
    assert json.loads(chosen.params) == result.best_params
    assert set(saved.status) == {"COMPLETE"}
    assert saved.param_C.between(0.1, 1.0).all()
    assert saved.param_max_iter.eq(1000).all()
    for metric in [
        "auc_train",
        "auc_cv",
        "auc_oot",
        "abs_shift_ks_train_oot",
        "constraint_violation",
        "objective_value",
    ]:
        assert saved[metric].tolist() == pytest.approx(result.trials[metric].tolist())
    assert saved.feasible.all()


def test_invalid_export_path_fails_before_trials(frames, monkeypatch):

    def forbidden(*args, **kwargs):
        raise AssertionError("Should validate the destination before fitting")

    monkeypatch.setattr(
        "brainmodelkit.model_selection.pandas.cross_validate", forbidden
    )
    train, validation = frames
    with pytest.raises(ValueError, match=r"\.csv"):
        optimize(
            train,
            validation,
            "target",
            ["x1", "x2"],
            "logistic_regression",
            {"C": [0.1, 1.0]},
            save_trials_path="report.txt",
        )


@pytest.mark.parametrize(
    "model,parameter,value",
    [
        ("logistic_regression", "max_iter", 20),
        ("decision_tree", "max_depth", 2),
        ("random_forest", "n_estimators", 2),
        ("gradient_boosting", "n_estimators", 2),
        ("lightgbm", "n_estimators", 2),
        ("pipeline", "clf__max_depth", 2),
        ("xgb_object", "n_estimators", 2),
        ("cat_object", "iterations", 2),
    ],
)
def test_real_estimator_lifecycle(frames, tmp_path, model, parameter, value):
    import json

    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    from brainmodelkit.persistence import load_model

    train, valid = frames
    if model == "pipeline":
        model = Pipeline(
            [("scale", StandardScaler()), ("clf", DecisionTreeClassifier())]
        )
    elif model == "xgb_object":
        model = pytest.importorskip("xgboost").XGBClassifier(n_jobs=1)
    elif model == "cat_object":
        model = pytest.importorskip("catboost").CatBoostClassifier(
            thread_count=1, verbose=False, allow_writing_files=False
        )
    path = tmp_path / "selected.pkl"
    with pytest.warns(RuntimeWarning, match="No feasible trial"):
        result = optimize(
            train,
            valid,
            "target",
            ["x1", "x2"],
            model,
            {parameter: [value]},
            cv=2,
            n_trials=2,
            objective_metric="ks_shift",
            direction="minimize",
            target_metric="abs_shift_ks_train_oot",
            target_limit=-1,
            target_operator="<=",
            save_path=str(path),
            save_trials_path=tmp_path / "trials.csv",
        )
    row = result.selected_record
    assert row["objective_metric"] == "shift_ks_cv_oot"
    assert result.constraint_satisfied is False
    assert row["constraint_violation"] >= 1
    assert "ks" not in row and "value" not in row
    saved = pd.read_csv(result.trials_path)
    selected = saved.loc[saved.selected].iloc[0]
    assert saved.search_phase.tolist() == ["startup", "feasibility"]
    assert selected.constraint_observed == pytest.approx(row["abs_shift_ks_train_oot"])
    assert selected.trial == result.selected_trial_number
    assert selected.objective_value == pytest.approx(result.best_objective_value)
    assert json.loads(selected.params) == result.best_params
    loaded = load_model(str(path), "pickle", trusted=True)
    assert loaded.get_params()[parameter] == value
    x = valid[["x1", "x2"]]
    assert loaded.predict_proba(x) == pytest.approx(result.best_model.predict_proba(x))


@pytest.mark.parametrize("target", [[], [0], [1, None], [0, 2]])
def test_invalid_validation_labels(frames, target):
    train, valid = frames
    valid = valid.iloc[: len(target)].assign(target=target)
    with pytest.raises(ValueError, match=r"both target classes|binary"):
        optimize(train, valid, "target", ["x1"], "decision_tree", {"max_depth": [2]})


@pytest.mark.parametrize("backend", ["pandas", "pyspark"])
def test_optional_optimizer_import(backend):
    import subprocess
    import sys

    code = f"""
import sys
for name in ('optuna', 'pyspark', 'pandas', 'numpy', 'sklearn'):
    sys.modules[name] = None
from brainmodelkit.optimization.{backend} import optimize
try:
    optimize(None, None, 'y', ['x'], 'decision_tree', {{'depth': [1]}})
except ImportError as exc:
    assert 'python -m pip install "brainmodelkit[{backend},optimization]"' in str(exc)
else:
    raise AssertionError('missing Optuna should fail at call time')
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("operator", ["<=", ">="])
def test_equality_and_ties_use_first_trial(frames, operator):
    train, validation = frames
    train.index = [0] * len(train)
    result = optimize(
        train,
        validation,
        "target",
        ["x1"],
        "decision_tree",
        {"max_depth": [1]},
        cv=2,
        n_trials=2,
        target_metric="ks_train",
        target_limit=1 if operator == "<=" else 0,
        target_operator=operator,
    )
    assert result.selected_trial_number == 0
    observed = result.selected_record["ks_train"]
    boundary = optimize(
        train,
        validation,
        "target",
        ["x1"],
        "decision_tree",
        {"max_depth": [1]},
        cv=2,
        n_trials=1,
        target_metric="ks_train",
        target_limit=observed,
        target_operator=operator,
    )
    assert boundary.constraint_satisfied is True
    assert boundary.selected_record["constraint_residual"] == 0


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf")])
def test_feature_contract_is_estimator_specific(frames, bad):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    train, valid = frames
    train.iloc[0, 0] = bad
    args = train, valid, "target", ["x1"]
    with pytest.raises(ValueError, match=r"NaN|infinity|finite"):
        optimize(*args, "logistic_regression", {"C": [1]}, cv=2, n_trials=1)
    if bad != float("inf"):
        result = optimize(
            *args,
            make_pipeline(SimpleImputer(), LogisticRegression()),
            {"logisticregression__C": [1]},
            cv=2,
            n_trials=1,
        )
        assert result.best_model.predict_proba(valid[["x1"]]).shape[1] == 2


@pytest.mark.parametrize(
    "features", [[], ["x1", "x1"], ["target"], "x1", 3, ["missing"]]
)
def test_invalid_feature_lists(frames, features):
    with pytest.raises(ValueError, match=r"feature_cols|Missing columns"):
        optimize(*frames, "target", features, "decision_tree", {"max_depth": [2]})


@pytest.mark.parametrize("cv", [1, True, 99, 2.5])
def test_invalid_or_insufficient_folds(frames, cv):
    with pytest.raises(ValueError, match="cv"):
        optimize(*frames, "target", ["x1"], "decision_tree", {"max_depth": [2]}, cv=cv)


def test_native_library_loader_failure(monkeypatch):
    import builtins

    from brainmodelkit.training._common import require_lightgbm

    original = builtins.__import__

    def broken(name, *args, **kwargs):
        if name == "lightgbm":
            raise OSError("native library load failed")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken)
    with pytest.raises(ImportError, match="native LightGBM library") as caught:
        require_lightgbm()
    assert isinstance(caught.value.__cause__, OSError)
