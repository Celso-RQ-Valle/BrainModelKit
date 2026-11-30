"""Run the same independently calculated PSI contracts on native frames."""

import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

from brainmodelkit.feature_selection import pandas as pandas_fs
from brainmodelkit.feature_selection import pyspark as spark_fs


@pytest.fixture(scope="module")
def spark():
    from pyspark.sql import SparkSession

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    session = (
        SparkSession.builder.master("local[2]")
        .appName("DistributionPSI")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    yield session
    session.stop()


@pytest.fixture(params=["pandas", "spark"])
def backend(request):
    if request.param == "pandas":

        def make(rows, schema):
            fields = [c.strip().split() for c in schema.split(",")]
            frame = pd.DataFrame(rows, columns=[f for f, _ in fields])
            return frame.astype({f: "float64" for f, t in fields if t == "double"})

        return pandas_fs.distribution_stability, make
    session = request.getfixturevalue("spark")
    return spark_fs.distribution_stability, session.createDataFrame


def records(table):
    if isinstance(table, pd.DataFrame):
        return table.to_dict("records")
    return [r.asDict() for r in table.collect()]


def expected(ref, cmp, s=0.5):
    p = [(x + s) / (sum(ref) + len(ref) * s) for x in ref]
    q = [(x + s) / (sum(cmp) + len(cmp) * s) for x in cmp]
    return sum((b - a) * math.log(b / a) for a, b in zip(p, q, strict=True))


def test_manual_counts_bins_and_threshold(backend):
    method, make = backend
    schema = "x double, cat string"
    train = make([(0.0, "a"), (0.0, "a"), (1.0, "b"), (1.0, None)], schema)
    oot = make(
        [(-9.0, "a"), (0.0, "new"), (3.0, "new"), (None, None), (float("nan"), None)],
        schema,
    )
    r = method(train, oot, ["cat", "x"], max_psi=0)
    assert r.selected_features == []
    assert r.rejected_features == ["cat", "x"]
    assert r.metadata["bin_definitions"]["x"]["cuts"] == [0.0]
    predictions = {"cat": ([2, 1, 0, 1], [1, 0, 2, 2]), "x": ([2, 2, 0], [2, 1, 2])}
    details = records(r.bin_details)
    for row in r.feature_table:
        f = row["feature"]
        ref, cmp = predictions[f]
        bins = sorted((b for b in details if b["feature"] == f), key=lambda b: b["bin"])
        assert [b["reference_count"] for b in bins] == ref
        assert [b["comparison_count"] for b in bins] == cmp
        assert [b["reference_proportion"] for b in bins] == pytest.approx(
            [(n + 0.5) / (4 + len(ref) * 0.5) for n in ref]
        )
        assert [b["comparison_proportion"] for b in bins] == pytest.approx(
            [(n + 0.5) / (5 + len(cmp) * 0.5) for n in cmp]
        )
        assert row["psi"] == pytest.approx(expected(ref, cmp))
        assert sum(b["contribution"] for b in bins) == pytest.approx(row["psi"])
        assert row["missing_rate_oot"] == pytest.approx(2 / 5)
        assert row["effective_n_bins"] == len(bins)
        assert row["requested_n_bins"] == 10
        assert bins[-1]["is_missing"]
    assert [b["comparison_count"] for b in details if b["is_unseen"]] == [2]
    assert method(
        train, oot, ["x"], max_psi=r.feature_table[1]["psi"]
    ).selected_features == ["x"]
    same = method(train, train, ["x", "cat"], max_psi=0)
    assert same.selected_features == ["x", "cat"]
    assert same.metadata["bin_definitions"] == r.metadata["bin_definitions"]


def test_degenerate_reference(backend):
    method, make = backend
    train = make([(1.0, None), (1.0, None)], "c double, m double")
    oot = make([(0.0, 5.0), (2.0, None)], "c double, m double")
    r = method(train, oot, ["c", "m"], max_psi=0)
    assert not r.selected_features
    assert [b["status"] for b in r.feature_table] == [
        "constant_reference",
        "all_missing_reference",
    ]
    assert [b["psi"] for b in r.feature_table] == pytest.approx(
        [expected([0, 2, 0, 0], [1, 0, 1, 0]), expected([0, 2], [1, 1])]
    )
    assert method(train, train, ["m", "c"], max_psi=0).selected_features == ["m", "c"]


@pytest.mark.parametrize(
    "keys", [["region"], ["region", "channel"], ["region", "channel", "month"]]
)
def test_fixed_baseline_including_null_groups(backend, keys):
    method, make = backend
    train = make([(0.0,)] * 4 + [(1.0,)] * 4, "x double")
    oot = make(
        [(0.0, None, "web", 1)] * 4 + [(1.0, "B", "desk", 2)] * 4,
        "x double, region string, channel string, month int",
    )
    r = method(train, oot, ["x"], group_by=keys, max_psi=0)
    assert r.selected_features == ["x"]
    groups = records(r.grouped_table)
    assert len(groups) == 2
    assert any(pd.isna(row["region"]) for row in groups)
    assert [g["psi"] for g in groups] == pytest.approx(
        [expected([4, 4, 0], [4, 0, 0])] * 2
    )
    assert all(not g["group_pass"] for g in groups)
    strict = method(
        train, oot, ["x"], group_by=keys, require_all_groups=True, max_psi=0
    )
    assert strict.selected_features == []
    assert strict.feature_table[0]["global_pass"]
    assert not strict.feature_table[0]["all_groups_pass"]


def test_invalid_inputs(backend):
    method, make = backend
    df = make([(0.0, 1)], "x double, g int")
    for features, opts in [
        (None, {}),
        ([], {}),
        (["x", "x"], {}),
        (["unknown"], {}),
        (["x"], {"group_by": ["g", "g"]}),
        (["x"], {"group_by": "unknown"}),
        (["x"], {"require_all_groups": True}),
        (["x"], {"require_all_groups": 1}),
        (["x"], {"max_psi": -1}),
        (["x"], {"max_psi": np.nan}),
        (["x"], {"n_bins": 1}),
        (["x"], {"n_bins": True}),
        (["x"], {"smoothing": 0}),
        (["x"], {"smoothing": np.inf}),
    ]:
        with pytest.raises(ValueError):
            method(df, df, features, **opts)
    for a, b in [
        (df, make([], "x double")),
        (make([], "x double"), df),
        (df, make([("1",)], "x string")),
        (df, make([(float("inf"),)], "x double")),
        (make([(-float("inf"),)], "x double"), df),
    ]:
        with pytest.raises(ValueError):
            method(a, b, ["x"])
    collision = make([(1.0, 1)], "x double, psi int")
    with pytest.raises(ValueError, match="diagnostic"):
        method(df, collision, ["x"], group_by="psi")
    duplicate = (
        df.rename(columns={"g": "x"})
        if isinstance(df, pd.DataFrame)
        else df.toDF("x", "x")
    )
    with pytest.raises(ValueError, match="unique"):
        method(df, duplicate, ["x"])
    cats = make([(str(i),) for i in range(101)], "x string")
    with pytest.raises(ValueError, match="cardinality"):
        method(cats, cats, ["x"])


def test_pandas_inputs_immutable():
    train = pd.DataFrame({"x": pd.array([1, None, 2], dtype="Int64")}, index=[0, 0, 0])
    oot = train.assign(group=pd.Categorical(["a", None, "a"]))
    a, b = train.copy(deep=True), oot.copy(deep=True)
    pandas_fs.distribution_stability(train, oot, ["x"], group_by="group")
    pd.testing.assert_frame_equal(train, a)
    pd.testing.assert_frame_equal(oot, b)


def test_spark_collection_bounds_and_quantile_error(spark, monkeypatch):
    from pyspark.sql import functions as F

    df = spark.range(1000).selectExpr("id%2 as x", "id as segment")
    for value in [-0.1, 1.1, np.nan]:
        with pytest.raises(ValueError, match="relative_error"):
            spark_fs.distribution_stability(df, df, ["x"], relative_error=value)
    cls = type(df)
    collect = cls.collect

    def bounded(frame):
        assert "segment" not in frame.columns and "x" not in frame.columns
        rows = collect(frame)
        assert len(rows) <= 1
        return rows

    monkeypatch.setattr(cls, "collect", bounded)
    monkeypatch.setattr(
        cls, "toPandas", lambda *a: pytest.fail("collected observations")
    )
    df.cache()
    try:
        r = spark_fs.distribution_stability(
            df,
            df.withColumn("segment", F.col("segment") % 100),
            ["x"],
            relative_error=1.0,
            group_by="segment",
            require_all_groups=True,
        )
        assert r.metadata["bin_definitions"]["x"]["cuts"] == [0.0]
        assert r.grouped_table.count() == 100
        assert df.is_cached
    finally:
        df.unpersist()


def test_unequal_sizes_same_raw_proportions(backend):
    method, make = backend
    train = make([(0.0,), (1.0,), (1.0,), (1.0,)], "x double")
    oot = make([(0.0,), (1.0,), (1.0,), (1.0,)] * 5, "x double")
    r = method(train, oot, ["x"], smoothing=2.0)
    assert r.feature_table[0]["psi"] == pytest.approx(
        expected([1, 3, 0], [5, 15, 0], 2.0)
    )
    assert r.feature_table[0]["psi"] > 0


def test_booleans_are_categorical(backend):
    method, make = backend
    reference = make([(True,), (None,)], "x boolean")
    comparison = make([(False,), (True,)], "x boolean")
    r = method(reference, comparison, ["x"])
    bins = sorted(records(r.bin_details), key=lambda row: row["bin"])
    assert [(row["kind"], row["comparison_count"]) for row in bins] == [
        ("category", 1),
        ("unseen", 1),
        ("missing", 0),
    ]
    assert bins[0]["label"] == "true"


def test_unsupported_types_and_large_integer(backend):
    method, make = backend
    df = make([(2**53 + 1,)], "x long")
    with pytest.raises(ValueError, match=r"integer|Integer"):
        method(df, df, ["x"])
    if isinstance(df, pd.DataFrame):
        frame = pd.DataFrame({"x": [[1], [2]]})
    else:
        frame = make([([1],), ([2],)], "x array<int>")
    with pytest.raises(ValueError, match="Unsupported"):
        method(frame, frame, ["x"])
