"""Regression fixtures for subset scoring, explicit splits and discrete IV bins."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.metrics import get_scorer
from sklearn.model_selection import PredefinedSplit, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from brainmodelkit.feature_selection import pandas as fs

METHODS = [fs.rfecv, fs.sequential_selection]


@pytest.fixture
def metric_data():
    x, y = make_classification(
        n_samples=180,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        weights=[0.8, 0.2],
        flip_y=0.08,
        class_sep=0.7,
        random_state=15,
    )
    return pd.DataFrame(x, columns=["m0", "m1", "m2", "m3"]).assign(y=y)


@pytest.fixture
def signal_data():
    i = np.arange(240)
    return pd.DataFrame(
        dict(noise=(i // 2) % 10, signal=(i % 2).astype(float), constant=1.0, y=i % 2)
    )


@pytest.mark.parametrize(
    ("metric", "winner"),
    [
        ("roc_auc", "m1"),
        ("average_precision", "m3"),
        ("accuracy", "m2"),
        ("neg_log_loss", None),
    ],
)
def test_requested_metric(metric_data, metric, winner):
    x = metric_data.drop(columns="y")
    y = metric_data.y
    cv = StratifiedKFold(3, shuffle=True, random_state=42)
    model = DecisionTreeClassifier(max_depth=2, random_state=42)
    expected = cross_val_score(model, x, y, scoring=metric, cv=cv)
    scores = [
        cross_val_score(model, x[[name]], y, scoring=metric, cv=cv).mean() for name in x
    ]
    kwargs = dict(model=model, scoring=metric, cv=cv)
    r = fs.rfecv(metric_data, "y", list(x), **kwargs)
    assert r.cv_results["mean_test_score"][0] == pytest.approx(expected.mean())
    assert r.cv_results["std_test_score"][0] == pytest.approx(expected.std())
    selected = fs.sequential_selection(
        metric_data, "y", list(x), **kwargs
    ).selected_features
    assert selected == [x.columns[np.argmax(scores)]]
    if winner:
        assert selected == [winner]
    assert not hasattr(model, "tree_")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", ["splitter", "list", "generator"])
def test_explicit_folds_and_parallelism(metric_data, method, kind):
    x = metric_data.drop(columns="y")
    test_fold = np.arange(len(x)) % 3
    cv = PredefinedSplit(test_fold)
    splits = list(cv.split())

    def score(estimator, frame, y):
        assert any(np.array_equal(frame.index, valid) for _, valid in splits)
        assert list(estimator.feature_names_in_) == list(frame)
        return 0.123

    serial = method(
        metric_data, "y", list(x), model="decision_tree", cv=cv, scoring=score, n_jobs=1
    )
    explicit = {"splitter": cv, "list": splits, "generator": iter(splits)}[kind]
    parallel = method(
        metric_data,
        "y",
        list(x),
        model="decision_tree",
        cv=explicit,
        scoring=score,
        n_jobs=2,
    )
    assert serial.selected_features == parallel.selected_features
    if method is fs.rfecv:
        assert parallel.cv_results["mean_test_score"] == pytest.approx([0.123] * 4)
    else:
        assert parallel.selected_features == ["m0"]


@pytest.mark.parametrize("method", METHODS)
def test_invalid_splits_before_fit(signal_data, method, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("fitted a candidate before validating all splits")

    monkeypatch.setattr(DecisionTreeClassifier, "fit", forbidden)
    call = dict(model="decision_tree")
    for train, valid, msg in [
        ([], [0, 1], "training is empty"),
        ([0, 1], [], "validation is empty"),
        ([0, 1], [1, 2], "overlap"),
        ([0, 240], [2, 3], "training"),
        ([0, 1], [-1, 2], "validation"),
        ([0.0, 1.0], [2, 3], "training"),
        ([0, 2], [3, 4], "training"),
        ([0, 1], [2, 4], "validation"),
    ]:
        with pytest.raises(ValueError, match="Fold 1 .*" + msg):
            method(
                signal_data,
                "y",
                ["signal", "noise"],
                cv=[([0, 1], [2, 3]), (train, valid)],
                scoring=get_scorer("average_precision"),
                **call,
            )
    rare = signal_data.assign(y=np.arange(240) == 0)
    with pytest.raises(ValueError, match=r"Fold .* (training|validation)"):
        method(rare, "y", ["signal", "noise"], cv=3, **call)
    with pytest.raises(ValueError):
        method(signal_data, "y", ["signal", "noise"], scoring="nonexistent", **call)
    for value in [0, True, 1.5]:
        with pytest.raises(ValueError, match="n_jobs"):
            method(signal_data, "y", ["signal", "noise"], n_jobs=value, **call)
    with pytest.raises(ValueError, match="cv"):
        method(signal_data, "y", ["signal", "noise"], cv=2.5, **call)


@pytest.mark.parametrize("method", METHODS)
def test_multiclass_and_nonfinite_score(signal_data, method):
    df = signal_data.assign(y=np.arange(240) % 3)
    r = method(
        df,
        "y",
        ["noise", "signal"],
        scoring=get_scorer("accuracy"),
        cv=3,
        model="logistic_regression",
    )
    assert r.selected_features
    with pytest.raises(ValueError, match="Fold 0 validation score must be finite"):
        method(df, "y", ["noise", "signal"], scoring=lambda *args: np.nan, cv=3)


@pytest.mark.parametrize("oot", [False, True])
def test_prediction_column_order(signal_data, oot):
    result = fs.sequential_selection(
        signal_data,
        "y",
        ["noise", "signal", "constant"],
        n_features_to_select=2,
        cv=3,
        model="decision_tree",
        df_oot=signal_data.iloc[:8].copy() if oot else None,
    )
    assert result.selected_features == ["noise", "signal"]
    for model in [result.model] + ([result.selection_model] if oot else []):
        assert list(model.feature_names_in_) == result.selected_features
        np.testing.assert_array_equal(
            model.predict(signal_data[result.selected_features]), signal_data.y
        )


@pytest.mark.parametrize("n", [0, -1, True, False, 1.5, 3, 4])
def test_invalid_count(signal_data, n):
    with pytest.raises(ValueError, match="n_features_to_select"):
        fs.sequential_selection(
            signal_data, "y", ["signal", "noise", "constant"], n_features_to_select=n
        )


@pytest.mark.parametrize("alpha", [-0.1, 0, 1, 1.1])
def test_alpha_before_delegation(signal_data, alpha, monkeypatch):
    from brainmodelkit.feature_selection import _pandas_wrappers

    monkeypatch.setattr(
        _pandas_wrappers.importlib, "import_module", lambda *a: pytest.fail("delegated")
    )
    with pytest.raises(ValueError, match="alpha"):
        fs.boruta(signal_data, "y", ["signal", "noise"], alpha=alpha)


@pytest.mark.parametrize("bins", [2, 5, 10])
@pytest.mark.parametrize("smoothing", [0.5, 1.0])
def test_discrete_iv_counts(signal_data, bins, smoothing):
    df = signal_data.assign(empty=np.nan)
    df.loc[:1, "signal"] = np.nan
    r = fs.information_value(
        df,
        "y",
        ["signal", "constant", "empty"],
        n_bins=bins,
        smoothing=smoothing,
        min_iv=0.01,
    )
    rows = r.bin_details.query("feature == 'signal'").sort_values("bin")
    assert rows[["event_count", "non_event_count"]].values.tolist() == [
        [1, 1],
        [0, 119],
        [119, 0],
    ]
    assert rows.is_missing.tolist() == [True, False, False]
    assert len(r.bin_details) == 5
    p = (119 + smoothing) / (120 + 3 * smoothing)
    q = smoothing / (120 + 3 * smoothing)
    assert r.feature_table[0]["iv"] == pytest.approx(2 * (p - q) * np.log(p / q))
    assert r.selected_features == ["signal"]
    assert r.bin_details.query("feature == 'empty'").is_missing.item()


def test_context_parallelizes_folds_and_limits_estimator_workers(metric_data):
    import threading

    from joblib import parallel_backend
    from sklearn.ensemble import RandomForestClassifier

    def worker_score(estimator, x, y):
        assert estimator.n_jobs == 1
        return float(threading.current_thread() is not threading.main_thread())

    model = RandomForestClassifier(n_estimators=3, n_jobs=2, random_state=42)
    with parallel_backend("threading", n_jobs=2):
        result = fs.rfecv(
            metric_data,
            "y",
            ["m0", "m1"],
            model=model,
            cv=3,
            scoring=worker_score,
            n_jobs=None,
        )
    assert result.cv_results["mean_test_score"] == [1, 1]
    assert model.n_jobs == 2


@pytest.mark.parametrize("method", METHODS)
def test_accuracy_accepts_single_class_validation(signal_data, method):
    valid = np.flatnonzero(signal_data.y.to_numpy() == 0)[:10]
    train = np.setdiff1d(np.arange(len(signal_data)), valid)
    result = method(
        signal_data,
        "y",
        ["signal", "noise"],
        model="decision_tree",
        scoring="accuracy",
        cv=[(train, valid)],
    )
    assert "signal" in result.selected_features


def test_quantile_edges_at_upper_extreme_and_no_missing(signal_data):
    # All interior quantiles equal the maximum, including with 5 requested bins.
    df = signal_data.assign(x=1.0)
    df.loc[0, "x"] = 0.0
    r = fs.information_value(df, "y", ["x"], n_bins=5)
    assert r.metadata["bin_edges"]["x"] == [0.0]
    assert r.bin_details[["event_count", "non_event_count"]].values.tolist() == [
        [0, 1],
        [120, 119],
    ]
    r = fs.information_value(signal_data, "y", ["signal"], n_bins=5, min_iv=0.01)
    assert r.selected_features == ["signal"]
    assert r.feature_table[0]["iv"] == pytest.approx(2 * 120 / 121 * np.log(241))


@pytest.mark.parametrize("method", METHODS)
def test_declared_split_count_before_fit(signal_data, method, monkeypatch):
    class MissingFold:
        def split(self, x, y):
            yield [0, 1], [2, 3]

        def get_n_splits(self, x, y):
            return 2

    def forbidden(*args, **kwargs):
        pytest.fail("fitted before checking fold count")

    monkeypatch.setattr(DecisionTreeClassifier, "fit", forbidden)
    with pytest.raises(ValueError, match="declared 2 folds but yielded 1"):
        method(
            signal_data,
            "y",
            ["signal", "noise"],
            cv=MissingFold(),
            model="decision_tree",
        )
