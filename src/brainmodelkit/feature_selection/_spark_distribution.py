"""Native Spark feature PSI, with bounded definitions and distributed diagnostics."""

from collections.abc import Sequence

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T

from ._distribution import CATEGORY_LIMIT, Bins, compatible, inputs, result
from ._selection import SelectionResult, number
from ._spark_quality import col


def _kind(dtype):
    if isinstance(dtype, (T.IntegralType, T.FloatType, T.DoubleType)):
        return "numeric"
    if isinstance(dtype, T.StringType):
        return "string"
    if isinstance(dtype, T.BooleanType):
        return "boolean"
    if isinstance(dtype, T.NullType):
        return "null"
    raise ValueError(f"Unsupported feature type: {dtype.simpleString()}")


def _check_frame(df, kinds, *, reference=False):
    checks = [F.count("*")]
    for feature, kind in kinds.items():
        if kind == "numeric":
            value = col(feature)
            invalid = value.cast("double").isin(float("inf"), -float("inf"))
            if isinstance(df.schema[feature].dataType, T.IntegralType):
                invalid = invalid | (value < -(2**53)) | (value > 2**53)
            checks.append(F.max(invalid.cast("int")))
    numeric = [f for f, kind in kinds.items() if kind == "numeric"]
    if reference:
        for f in numeric:
            valid = F.nanvl(col(f).cast("double"), F.lit(None).cast("double"))
            checks.extend([F.min(valid), F.max(valid)])
    row = df.agg(*checks).first()
    if not row[0]:
        raise ValueError("Both populations must contain at least one row")
    if any(row[1 : 1 + len(numeric)]):
        raise ValueError(
            "Numeric features must be finite or missing; integer range is +/-2**53"
        )
    bounds = {}
    if reference:
        values = row[1 + len(numeric) :]
        bounds = dict(
            zip(numeric, zip(values[::2], values[1::2], strict=True), strict=True)
        )
    return row[0], bounds


def _fit(df, kinds, n_bins, error, bounds):
    numeric = [f for f, k in kinds.items() if k == "numeric"]
    definitions = {}
    if numeric:
        names = [f"v{i}" for i in range(len(numeric))]
        frame = df.select(
            *[
                F.nanvl(col(f).cast("double"), F.lit(None).cast("double")).alias(name)
                for f, name in zip(numeric, names, strict=True)
            ]
        )
        quantiles = frame.approxQuantile(
            names, [i / n_bins for i in range(1, n_bins)], error
        )
        for f, qs in zip(numeric, quantiles, strict=True):
            definitions[f] = Bins.numeric(*bounds[f], qs)
    for f, kind in kinds.items():
        if kind != "numeric":
            values = df.where(col(f).isNotNull()).select(col(f).cast("string"))
            labels = [
                r[0] for r in values.distinct().limit(CATEGORY_LIMIT + 1).collect()
            ]
            definitions[f] = Bins.categorical(kind, labels)
    return {f: definitions[f] for f in kinds}


def _bin(feature, bins):
    value = col(feature)
    missing = value.isNull()
    if bins.kind == "numeric":
        value = value.cast("double")
        missing = missing | F.isnan(value)
        if bins.constant is not None:
            code = (
                F.when(value < bins.constant, 0)
                .when(value == bins.constant, 1)
                .otherwise(2)
            )
        elif bins.cuts:
            code = F.when(value <= bins.cuts[0], 0)
            for i, cut in enumerate(bins.cuts[1:], 1):
                code = code.when(value <= cut, i)
            code = code.otherwise(len(bins.cuts))
        else:
            code = F.lit(0)
    else:
        code = F.lit(len(bins.categories))
        if bins.categories:
            lookup = F.create_map(
                *[
                    item
                    for i, v in enumerate(bins.categories)
                    for item in (F.lit(v), F.lit(i))
                ]
            )
            code = F.coalesce(F.element_at(lookup, value.cast("string")), code)
    return F.when(missing, len(bins.labels()) - 1).otherwise(code)


def _histograms(df, bins, keys):
    entries = [
        F.struct(F.lit(f).alias("feature"), _bin(f, b).alias("bin"))
        for f, b in bins.items()
    ]
    key_cols = [col(k) for k in keys]
    long = df.select(
        *key_cols, F.explode(F.array(*entries)).alias("__bmk_entry")
    ).select(*key_cols, "__bmk_entry.*")
    counts = long.groupBy(*key_cols, "feature", "bin").count()
    return counts.groupBy(*key_cols, "feature").agg(
        F.sum("count").alias("__bmk_total"),
        F.map_from_entries(F.collect_list(F.struct("bin", "count"))).alias(
            "__bmk_counts"
        ),
    )


def _align(histograms, universe, side, smoothing):
    joined = histograms.join(F.broadcast(universe), "feature")
    count = F.coalesce(F.element_at("__bmk_counts", F.col("bin")), F.lit(0))
    scale = max(1.0, smoothing)
    mass = count / scale + smoothing / scale
    total = F.col("__bmk_total") / scale + (smoothing / scale) * F.col("__bmk_k")
    return (
        joined.withColumn(side + "_count", count)
        .withColumn(side + "_proportion", mass / total)
        .withColumn("__bmk_log_" + side, F.log(mass) - F.log(total))
        .withColumnRenamed("__bmk_total", side + "_total")
        .drop("__bmk_counts")
    )


def _compare(oot, definitions, keys, reference, smoothing):
    # Reference has one bounded row per aligned feature/bin. Each observed group
    # joins that entire universe, including absent bins, without joining null keys.
    aligned = _align(
        _histograms(oot, definitions, keys), reference, "comparison", smoothing
    )
    return aligned.withColumn(
        "contribution",
        (F.col("comparison_proportion") - F.col("reference_proportion"))
        * (F.col("__bmk_log_comparison") - F.col("__bmk_log_reference")),
    )


def distribution_stability(
    df_train: DataFrame,
    df_oot: DataFrame,
    feature_cols: Sequence[str] | None = None,
    *,
    n_bins: int = 10,
    max_psi: float = 0.10,
    smoothing: float = 0.5,
    group_by: str | Sequence[str] | None = None,
    require_all_groups: bool = False,
    relative_error: float = 0.001,
) -> SelectionResult:
    """Measure feature PSI in OOT against reference-fitted training bins.

    Select when global PSI is at most max_psi. In strict mode each observed
    OOT group must also pass against the same global reference. Using OOT for
    selection makes it development data. See the binning contract and examples:
    https://github.com/Celso-RQ-Valle/BrainModelKit/blob/main/docs/feature_selection/distribution_stability.md
    """
    features, keys = inputs(
        df_train,
        df_oot,
        feature_cols,
        n_bins,
        max_psi,
        smoothing,
        group_by,
        require_all_groups,
    )
    number(relative_error, "relative_error", maximum=1)
    if df_train.sparkSession.conf.get("spark.sql.caseSensitive", "false") == "false":
        for df in (df_train, df_oot):
            if len({c.lower() for c in df.columns}) != len(df.columns):
                raise ValueError(
                    "DataFrame column names must be unique under Spark case resolution"
                )
    for k in keys:
        if isinstance(
            df_oot.schema[k].dataType, (T.ArrayType, T.MapType, T.StructType)
        ):
            raise ValueError("group_by keys must be scalar")
    kinds = {
        f: compatible(
            _kind(df_train.schema[f].dataType), _kind(df_oot.schema[f].dataType), f
        )
        for f in features
    }
    train_size, bounds = _check_frame(df_train, kinds, reference=True)
    oot_size, _ = _check_frame(df_oot, kinds)
    bins = _fit(df_train, kinds, n_bins, relative_error, bounds)
    labels = []
    for feature, definition in bins.items():
        rows = definition.details(feature)
        labels.extend({**row, "__bmk_k": len(rows)} for row in rows)
    universe = df_train.sparkSession.createDataFrame(
        labels,
        "feature string, bin int, kind string, lower double, upper double, "
        "label string, is_missing boolean, is_unseen boolean, __bmk_k int",
    )
    reference = _align(
        _histograms(df_train, bins, []), universe, "reference", smoothing
    )
    details = _compare(df_oot, bins, [], reference, smoothing)
    summary = details.groupBy("feature").agg(
        F.sum("contribution").alias("psi"),
        (
            F.sum(F.when(F.col("is_missing"), F.col("reference_count")).otherwise(0))
            / train_size
        ).alias("missing_rate_train"),
        (
            F.sum(F.when(F.col("is_missing"), F.col("comparison_count")).otherwise(0))
            / oot_size
        ).alias("missing_rate_oot"),
    )
    grouped = None
    if keys:
        grouped = (
            _compare(df_oot, bins, keys, reference, smoothing)
            .groupBy(*[col(k) for k in keys], "feature")
            .agg(
                F.sum("contribution").alias("psi"),
                F.max("comparison_total").alias("comparison_total"),
            )
            .withColumn("group_pass", F.col("psi") <= max_psi)
        )
        if require_all_groups:
            summary = summary.join(
                grouped.groupBy("feature").agg(
                    F.min("group_pass").alias("all_groups_pass")
                ),
                "feature",
            )
    if "all_groups_pass" not in summary.columns:
        summary = summary.withColumn("all_groups_pass", F.lit(None).cast("boolean"))
    summaries = {r.feature: r.asDict() for r in summary.collect()}
    return result(
        bins,
        summaries,
        grouped,
        details.drop("__bmk_k", "__bmk_log_reference", "__bmk_log_comparison"),
        n_bins,
        max_psi,
        smoothing,
        keys,
        require_all_groups,
        relative_error=relative_error,
    )
