# Numeric time-series features and bureau simulation

[Documentation home](README.md) ? [Backend journeys](../README.md)

Both `brainmodelkit.pyspark` and `brainmodelkit.pandas` export
`simulate_bureau_history` and `build_features`. Existing APIs,
including `temporal_features`, remain available unchanged.
Install the corresponding backend extra. The root package does not import either
backend dependency.

**Spark**

Use Spark DataFrames with `brainmodelkit.pyspark.simulate_bureau_history` and `brainmodelkit.pyspark.build_features`. See the [Spark history simulation](standalone-examples.md#spark-history-simulation) and [Spark feature-building example](standalone-examples.md#create-features-with-pyspark) for complete calls.

**pandas**

```python
import pandas as pd
from brainmodelkit.pandas import (
    build_features,
    simulate_bureau_history,
)

customers = pd.DataFrame({"cnpj": ["00000000000001", "00000000000002"]})
df_base = simulate_bureau_history(
    df_customers=customers,  # Required: customers (pd.DataFrame). No default.
    entity_cols="cnpj",  # Required: entity key or ordered composite key (str | Sequence[str]). No default.
    initial_date="2025-01-01",  # Required: inclusive beginning of the simulated history (str | date). No default.
    final_date="2026-10-13",  # Required: inclusive end of the simulated history (str | date). No default.
    frequency="monthly",  # Optional: observation schedule: daily, weekly or monthly (str). Default='monthly'.
    seed=42,  # Optional: seed for the randomized operation (int). Default=42.
    late_entry_fraction=0.1,  # Optional: fraction of entities whose history starts late (float). Default=0.1.
    missing_customer_fraction=0.1,  # Optional: fraction of entities omitted from the history (float). Default=0.1.
    observation_col="bureau_date",  # Optional: historical observation date column (str). Default='observation_date'.
    score_col="score",  # Optional: numeric score column name (str). Default='bureau_score'.
)
df_spine = customers.merge(
    pd.DataFrame({"dt_ref": pd.to_datetime(["2026-09-13", "2026-10-13"])}),
    how="cross",
)
enriched = build_features(
    df_base=df_base,  # Required: dated measurement history (pd.DataFrame). No default.
    df_spine=df_spine,  # Required: entities and reference dates to enrich (pd.DataFrame). No default.
    key_cols=[
        "cnpj"
    ],  # Required: entity identifier column names (str | Sequence[str]). No default.
    date_col="bureau_date",  # Optional: name of the date column in the input frame (str). Default='observation_date'.
    reference_date_col="dt_ref",  # Optional: reference date column on the spine (str). Default='dt_ref'.
    value_cols=[
        "score"
    ],  # Required: numeric measurement names, including any requested computed columns (str | Sequence[str]). No default.
    period_unit="months",  # Optional: unit used to interpret windows and lags (str). Default='months'.
    windows=[
        3,
        6,
        9,
    ],  # Optional: positive lookback lengths in the configured period unit (Sequence[int]). Default=(3, 6, 9).
    lags=[
        1,
        2,
        8,
    ],  # Optional: positive offsets at which to look up earlier observations (Sequence[int]). Default=(1, 2, 8).
    aggregations=[
        "mean",
        "median",
        "max",
        "min",
        "std",
        "sum",
        "count",
    ],  # Optional: window summaries: mean, median, max, min, std, sum or count (Sequence[str]). Default=('mean', 'median', 'max', 'min', 'std', 'sum', 'count').
    max_staleness_days=None,  # Optional: maximum age in days of a historical observation used for an as-of lookup (int | None). Default=None.
)
print(
    enriched[
        [
            "cnpj",
            "dt_ref",
            "score_current",
            "score_current_date_diff_days",
            "score_lag_1_months",
            "score_mean_3_months",
        ]
    ]
)
```

Both APIs accept a single key name or a sequence of key names.
Composite identifiers and string identifiers with leading zeros are retained;
the simulator deduplicates customers by their keys. Keys and dates cannot be null.
Use matching key types in the spine and history. Dates are calendar dates: ISO
`YYYY-MM-DD` strings, date objects, or timezone-naive midnight timestamps.
Normalize timestamps/timezones before calling these APIs; Spark timestamps use
the session timezone. Pandas preserves the spine index and order; Spark has no
implicit row ordering. Both preserve spine columns, duplicate rows, and cardinality.

## Feature inputs

`build_features(df_base, df_spine, ...)` takes the historical source
**first** and the rows to enrich **second**:

- `df_base`: historical source, containing `key_cols`, observation dates in
  `date_col`, and numeric `value_cols`. All calculated feature values come from
  this table.
- `df_spine`: rows to enrich, containing `key_cols` and reference dates in
  `reference_date_col`. Any other columns, including existing score values, are
  preserved but are never used as source values for the features.

For each spine row, match all `key_cols` against the base and use that row's
reference date to determine the lookups and rolling windows. Multiple reference
dates for one customer and duplicate spine rows are supported. For composite
entities, pass e.g. `key_cols=["cnpj", "branch"]` on both backends.

`key_cols` and `value_cols` are required: select any numeric measures, such as
revenue, balances, credit limits, transaction amounts, or scores. Values are not
clipped or normalized. Defaults are `date_col="observation_date"`,
`reference_date_col="dt_ref"`, and `period_unit="months"`.
Lists and single strings are accepted for column names.

<a id="public-signature-pandas-and-spark"></a>

### Public signature (Spark and pandas)

```python
def build_features(
    df_base,
    df_spine,
    *,
    key_cols,
    date_col="observation_date",
    reference_date_col="dt_ref",
    value_cols,
    period_unit="months",
    windows=(3, 6, 9),
    lags=(1, 2, 8),
    aggregations=("mean", "median", "max", "min", "std", "sum", "count"),
    max_staleness_days=None,
    relative_historico=False,
    create_cols=None,
    nullable=True,
): ...
```

Prefer `key_cols=["account_id"]` or `key_cols=["customer_id", "account_id"]`.
The full key is used for grouping, lookups, joins, and alignment. Lists must be
nonempty and contain unique nonempty string names present in both DataFrames.
A legacy string is normalized to a one-element list.

### Custom row-level arithmetic

Use `create_cols` for explicit numerical calculations on each historical row,
before its temporal features are computed. `None` and `{}` disable creation.
Dictionary keys are exact custom series names; every one must also be explicitly
listed in `value_cols`. Source operands need only exist in the original `df_base`;
they need not be in `value_cols`. No input columns are overwritten or renamed.
Like other source series, custom series receive temporal outputs rather than
being copied directly into the spine.

Each expression is exactly one of `{"col": "name"}`, `{"lit": 100}`, or
`{"op": "sum", "args": [...]}`. `sum` and `multiply` require at least two
operands; `subtract` and `divide` require exactly two. Operands can be nested
expressions. `sum` is horizontal addition, not a temporal sum. Literals must be
finite real numbers (not booleans); operands must have numeric column types.
Expressions use floating-point native backend arithmetic. Unknown operations,
extra expression fields, missing/nonnumeric columns, invalid arity, and name
conflicts raise `ValueError`. References to newly declared custom columns are
rejected, including self-references; repeat or nest the original expression
instead. Results therefore do not depend on dictionary order.

```python
create_cols = {
    "total_balance": {
        "op": "sum",
        "args": [{"col": "used_balance"}, {"col": "overdue_balance"}],
    },
    "total_utilization": {
        "op": "divide",
        "args": [
            {
                "op": "sum",
                "args": [
                    {"col": "used_balance"},
                    {"col": "overdue_balance"},
                ],
            },
            {"col": "credit_limit"},
        ],
    },
}
feature_options = dict(windows=[3, 6], lags=[1, 2], period_unit="months")
enriched = build_features(
    df_base=df_base,  # Required: dated measurement history (pd.DataFrame). No default.
    df_spine=df_spine,  # Required: entities and reference dates to enrich (pd.DataFrame). No default.
    key_cols=[
        "customer_id",
        "account_id",
    ],  # Required: entity identifier column names (str | Sequence[str]). No default.
    value_cols=[
        "used_balance",
        "credit_limit",
        "total_balance",
        "total_utilization",
    ],  # Required: numeric measurement names, including any requested computed columns (str | Sequence[str]). No default.
    create_cols=create_cols,  # Optional: map a new measurement name to a row-level arithmetic expression over source columns (dict | None). Default=None.
    nullable=False,  # Optional: missing-value policy for temporal feature construction. See the temporal guide (bool). Default=True.
    relative_historico=True,  # Optional: include derived differences, ratios and other relationship features (bool). Default=False.
    **feature_options,
)
default = build_features(
    df_base=df_base,  # Required: dated measurement history (pd.DataFrame). No default.
    df_spine=df_spine,  # Required: entities and reference dates to enrich (pd.DataFrame). No default.
    key_cols=[
        "customer_id",
        "account_id",
    ],  # Required: entity identifier column names (str | Sequence[str]). No default.
    value_cols=[
        "used_balance",
        "credit_limit",
    ],  # Required: numeric measurement names, including any requested computed columns (str | Sequence[str]). No default.
    create_cols=None,  # Optional: map a new measurement name to a row-level arithmetic expression over source columns (dict | None). Default=None.
    nullable=True,  # Optional: missing-value policy for temporal feature construction. See the temporal guide (bool). Default=True.
    **feature_options,
)
```

Run the complete, self-contained example (including data) with
`python examples/temporal/custom_columns.py`. For Spark use the same dictionaries
with Spark DataFrames and `brainmodelkit.pyspark.build_features`.

`create_cols` defines custom row-level arithmetic. `relative_historico` compares
selected series to their own past, including custom series. Cross-column
relationships are never inferred. Custom ratios are ordinary numeric series;
percentage-point differences are not generated automatically.

### Null observations and absent history

With `nullable=True` (default), row-level arithmetic propagates any null/NaN
operand, even for horizontal `sum`. Division by zero yields null, including in
Spark ANSI mode. Temporal aggregations retain the existing behavior: ignore
null observations and use the latest non-null current/lag value.

With `nullable=False`, only numerical inputs used in calculations are zero-filled
before custom arithmetic. Null custom results (including division by zero) and
reference-ratio results become zero before entering the temporal engine. Keys,
dates, unrelated columns, and the original input DataFrames remain untouched.
An observed null now contributes a zero to the mean, count, sum, min, max, median,
and sample std. This can change these metrics in different directions; it does
not necessarily reduce them. For `[10, null, 20]`, the mean changes from 15 to 10
and the count from 2 to 3. An all-null window with actual observations becomes
an all-zero window: mean/sum/min/max are zero and count is the observation count.
Sample std is zero for two or more such rows, but null for a single row.

Neither mode creates missing daily/monthly rows. Empty windows still have null
statistics (including sum) and count zero. Missing or stale lag/current lookups
remain null. Lags are as-of lookups: an absent exact period can still use an older
eligible observation. Under `nullable=False`, an actual null observation becomes
a valid zero and can replace an older current/lag value. No final-output blanket
fill is applied: standardized deviation with zero std and coefficient of variation
with zero mean remain null, as do comparisons to unavailable history.

### Migration

`ref_col` was removed from both public `build_features` APIs. Update calls such
as `ref_col="credit_limit"` to explicit `create_cols` divide expressions (above),
and include each custom series name in `value_cols`. No automatic cross-column
ratios or ratio-specific `_diff_pp` features remain. Multiply an ordinary ratio
difference by 100 explicitly downstream if percentage points are needed.


**Compatibility change:** `build_features` generated names now use single
underscores, e.g. `used_balance_over_credit_limit_standardized_deviation_6_months`
instead of `used_balance__over__credit_limit__standardized_deviation_6_months`.
Update downstream feature lists and persisted model input schemas. Runs of
underscores are collapsed only in generated names; original source/key/spine
columns and declared custom series names are preserved. If normalization makes
two outputs identical, or an output conflicts with a base/spine column, the call
raises `ValueError`. Legacy `temporal_features` and `build_autoregressive_features`
retain their original double-underscore naming. Default temporal values are
unchanged.

`build_autoregressive_features` remains available on both backends and emits a
`DeprecationWarning` at the caller. It preserves its original defaults:
`key_cols=("cnpj",)`, `date_col="bureau_date"`, `value_cols=("score",)`.
Replace its name with `build_features` and pass these three arguments explicitly
to preserve a call that previously relied on defaults. All other defaults and
temporal semantics are unchanged. The legacy APIs retain lookup-date columns;
`build_features` replaces them with numeric `_date_diff_days` columns measured
from the observation date to the spine reference date (including for lags).
`simulate_bureau_history` remains a separate domain-specific data generator.

The original `temporal_features(df_spine, df_history, entity_cols, score_cols, ...)`
continues to work with its original argument order and defaults. The new API
delegates to that same backend implementation, mapping `df_base` to `df_history`,
using the same `df_spine`, `key_cols` to `entity_cols`, `value_cols` to `score_cols`,
`date_col` to `observation_col`, `reference_date_col` to `reference_col`, and
`period_unit` to `unit`. Temporal values and window semantics are identical;
lookup dates become latency features in `build_features`.

## Simulation

`frequency` is `daily`, `weekly`, or `monthly`. Daily and weekly dates start on
`initial_date`, advancing by one or seven days. Monthly dates are calendar month
ends. Only dates inside the inclusive initial/final range are emitted: January 1
through December 31, 2025 produces 12 observations for complete customers;
January 15 through February 15 produces January 31 only. Ranges without an aligned
date produce empty history.

Default output columns are `observation_date` and `bureau_score`; customize them
with `observation_col` and `score_col`. Bounds default to 0 and 1000. Each customer
has a beta-distributed baseline and an AR(1) path reverting toward that baseline:
`baseline + persistence * (previous - baseline) + normal_noise`, clipped to bounds.
`persistence=0.85` and `noise_std=25` are configurable, including zero noise.

Customers are assigned reproducibly to disjoint cohorts: `late_entry_fraction`
(default 0.1) enters at a uniformly selected period after the first;
`missing_customer_fraction` (default 0.1) can miss each period with
`missing_period_probability` (default 0.15). Remaining customers have full history.
The first two fractions must sum to less than 0.5, so a majority is complete in
expectation; realized proportions fluctuate, especially for small samples.
A single-period range cannot have late entrants. Missing-period customers can
have no records. The latent score path evolves even during missing periods.
Set both cohort fractions to zero to guarantee complete histories.

Seeded per-key generators make results independent of input ordering and Spark
partitioning, with backend parity for equivalent scalar key values/types. Preserve
identifier types rather than casting identifiers to numbers. The seed must be an
integer, fractions/persistence must be in [0, 1], bounds finite and increasing,
and noise finite and nonnegative.

## Temporal semantics

`period_unit` (`unit` in the original API) is `days`, `weeks` (seven days), or
`months` (calendar subtraction, clipping
to the last valid day). Window lengths and lag offsets must be unique positive
integers; empty lists are allowed. With default `nullable=True`, for **each numeric
value separately**:

- Current: latest non-null score at or before the reference date.
- Lag k: latest non-null score at or before reference minus k periods.
- Window k: all non-null scores in `(reference minus k periods, reference]`.
- `current_minus_mean`: current score **minus** the window mean, even if mean
  is not among the requested aggregation outputs.

Every boundary is anchored to the spine reference date, never to the current
observation date. Future observations are excluded. For October 13, 2026, a latest
October 5 observation is current. Monthly lags 1, 2, and 8 use September 13,
August 13, and February 13 cutoffs. The eight-month window includes every
observation after February 13 through October 13, not just lag snapshots.
March 31 minus one month is February 28 (29 in a leap year).

Generated names use single underscores between components:
`score_current`, `score_current_date_diff_days`, `score_lag_2_months`,
`score_lag_2_months_date_diff_days`, `score_mean_6_months`,
`score_current_minus_mean_6_months`. Existing spine column collisions fail.

Supported aggregations (also the defaults) are `mean`, exact `median`, `max`,
`min`, `std`, `sum`, and `count`. With `nullable=True`, NaN/null scores are ignored. Empty windows have
null statistics, including sum, and count zero. Standard deviation is the sample
standard deviation (`ddof=1`), null with fewer than two observations. Unavailable
lookups and their latency indicators are null. `max_staleness_days`, when supplied,
is a nonnegative integer: each current/lag observation must be no more than that
many calendar days before **its own lookup cutoff**, inclusive. It does not filter
rolling windows. Latency indicators measure `reference_date - observation_date`
in calendar days,
including for lag lookups; they do not use the lag cutoff. Same-day observations
have latency zero. No generated lookup dates are returned by `build_features`;
original spine columns, including the reference date, remain unchanged.

Duplicate history entity/date records always raise `ValueError`, including exact
duplicates and duplicates with disjoint non-null scores. Aggregate or resolve
duplicates using an explicit business rule before calling. The APIs never choose
an arbitrary record. Duplicate spine entity/reference rows are fully preserved.

## Optional relationship families

`relative_historico: bool = False` enables own-history comparisons on both
backends. It preserves window boundaries, as-of lookups and staleness rules.
By default, current/lag values, observation ages, requested window statistics,
and current-minus-mean features are generated for each selected series.

### Own-history comparisons

Let `C` be the latest valid current value, `H` the requested lag or window
statistic, and `M`, `S`, `lo`, `hi` the window mean, sample std, minimum, maximum.
For every requested lag and every **enabled** level aggregation (`mean`, `median`,
`min`, `max`), the historical relationships are:

| Formula | Example name for `balance`, three-month mean or one-month lag |
| --- | --- |
| `C - H` | `balance_current_vs_lag_1_months_diff` |
| `C - M` | `balance_current_minus_mean_3_months` (existing name, no duplicate `_diff`) |
| `C / H` | `balance_current_vs_mean_3_months_ratio` |
| `100 * (C - H) / H` | `balance_current_vs_lag_1_months_pct_change` |
| `hi - lo`, if both `min`, `max` enabled | `balance_range_3_months` |
| `(C - M) / S`, if both `mean`, `std` enabled | `balance_standardized_deviation_3_months` |
| `S / abs(M)`, if both `mean`, `std` enabled | `balance_coefficient_of_variation_3_months` |

For median/min/max differences, use e.g.
`balance_current_vs_median_3_months_diff`. Names use the requested period unit,
including `days` and `weeks`. Only the requested lags/windows are considered;
there are no automatic comparisons between pairs of windows.

`aggregations=["mean"]` adds no median, range, standardized-deviation, or
coefficient-of-variation calculations. `sum`, `count`, and `std` remain ordinary
aggregations and are not treated as historical levels for difference/ratio/change
comparisons. The existing `current_minus_mean` is always retained, even when
`mean` is not selected; its internal mean calculation is the backward-compatible
exception to the selected-statistics rule. It does not enable other mean-based
relationships unless `mean` is requested.

### Explicit cross-column relationships

Define ratios through `create_cols` and include their names in `value_cols`:

```python
create_cols = {
    "utilization": {
        "op": "divide",
        "args": [{"col": "used_balance"}, {"col": "credit_limit"}],
    }
}
```

The expression is evaluated on each historical observation before temporal
aggregation. A mean of ratios is not a ratio of means. All selected custom
series receive the usual temporal features and, when enabled, own-history
comparisons. Identical arithmetic is supported on Spark and pandas.

### Missing values and validation

The following describes the default `nullable=True` behavior; see the null-policy
section above for observation-level zero replacement.

A zero, NaN, or null denominator produces a null ratio; a missing numerator also
produces null. Spark division is guarded before evaluation, including with ANSI
mode enabled. With the default `nullable=True`, nulls are not filled with zero. Derived-series current/lag
values use the latest **valid ratio**, not the latest numerator or denominator
individually, and their observation age refers to that actual historical row.
A more recent invalid ratio does not hide an earlier valid ratio; staleness still
applies from each lookup cutoff. Future observations are excluded.

Windows count only valid ratios. Empty-window statistics, including sum, are
null with count zero. Sample std is null with fewer than two valid observations.
Standardized deviation is null for zero std, and coefficient of variation is
null for zero mean. Comparisons with a missing current, lag, or statistic are null.

Missing/non-numeric expression operands fail with a `ValueError`. Duplicate
entity/date records remain errors even if one row has an invalid ratio. Generated
series names cannot collide with existing base or spine columns; generated output
names cannot collide with spine columns or one another. Original spine columns,
rows, and duplicates are retained; pandas also preserves its index/order.

For an executable example on the project's simulated credit export, run
`python examples/temporal/feature_relationships.py simulated_credit.csv` from a
checkout. The [README](modeling-journeys.md#spark-prepare-data) generates the CSV.

## Execution and scale

Pandas sorts history once, groups non-null values by entity and source column,
uses binary searches for lookup/window boundaries, and caches each distinct
entity/reference result. Window statistics use native pandas reductions;
it is intended for in-memory datasets. Spark validates with distributed actions,
deduplicates reference queries, performs an entity equality join with an as-of
date predicate, aggregates, and joins features back to the original spine. With
a staleness limit, the join also excludes history older than every requested
lookup and window. It
never converts to pandas or collects history/customer records to the driver.
Spark simulation uses a Python UDF on workers, generating one period array per
customer; memory per row grows with the requested number of periods.

The feature join can still produce many pairs for entities with long histories
and many reference dates. All earlier history is eligible for unlimited-staleness
lookups; exact median also has group-size memory costs. Partition by entity and
process bounded spine batches for large workloads. Validation adds scans/shuffles.
Spark output order is unspecified; use `orderBy` explicitly when needed.

Custom expressions are projected once before the temporal engine. Spark uses native
expressions and includes all original/derived series in the existing history join
and grouped aggregation; it does not collect historical records or call
`toPandas()`. Historical relationships are a final projection over computed
features, with no additional history joins or window aggregations. pandas uses
native Series arithmetic and shares the same feature configuration/naming rules.
Only enabled relationship families are constructed. The unchanged legacy mean
needed for `current_minus_mean` remains the sole implicit window statistic.
