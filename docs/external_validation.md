# External-provider dataframe validation

Use `from brainmodelkit.pyspark import validate_external_dataframe` to compare a
provider's return with the original submission and inspect score stability.
Install the `pyspark` extra; install `matplotlib` for figures and `IPython` for
notebook display. Without plotting dependencies the metrics still work and the
report includes a warning. In notebooks the sections display automatically;
in scripts, use the returned dictionary and figures.

## Parameters

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df_sent` | pyspark.sql.DataFrame | Yes | No default | Original submission containing every key. | `df_sent` |
| `df_received` | pyspark.sql.DataFrame | Yes | No default | Provider return with every key, date and score. A target is unnecessary. All received rows participate in score diagnostics. | `df_received` |
| `key_cols` | list[str] | Yes | No default | Nonempty list of unique key names shared by the two frames. Corresponding types must match. | `["customer_id", "reference_date"]` |
| `date_col` | str | Yes | No default | Received date, timestamp, or strict YYYY-MM-DD string. Timestamp months follow the Spark session timezone. | `"reference_date"` |
| `score_col` | str | Yes | No default | Received numeric score. Diagnostics separately count missing, invalid and out-of-range values. | `"bureau_score"` |
| `baseline` | str or None | No | `None` | Reference month in YYYYMM format. Omission uses the earliest valid received month. | `"202601"` |

Malformed baseline arguments raise `ValueError`. A nonexistent cohort or a
baseline without finite in-range scores makes stability unavailable, while
the other sections remain usable. The default never skips an early month with no scores.
Missing required columns, duplicate column names and incompatible types raise
`ValueError` before analysis.

## Return structure and report order

The return value is a dictionary. Tables are lists of dictionaries, figures are
Matplotlib `Figure` objects, counts are integers, and percentages use 0–100.
Zero-denominator percentages are `None`, not zero.

1. `matching`: `submitted` and `received` summaries, matched distinct keys,
   missing submitted keys, unexpected received keys, and match percentages.
2. `scores`: missing, invalid, valid, below-range and above-range counts plus
   `missing_percentage`, `below_range_percentage`, and `above_range_percentage`
   over **all received rows**. `valid` retains the finite-score count;
   `valid_in_range` counts finite scores in [0, 1000].
3. `monthly_volume`: chronological `cohort`, `count` table; `dates` separately
   reports `missing_dates` and `invalid_dates`.
4. `baseline`, `cutoffs`, `band_definitions`: selected cohort, nine frozen
   percentile cutoffs, and band limits/inclusivity.
5. `monthly_bands`: chronological `cohort`, `band`, `count`, `percentage` table.
   `stability_status` is `"available"` or an explanation of unavailability.
6. `histogram`: ten rows with `lower`, `upper`, `upper_inclusive`, `count`,
   `percentage`, and `density`.
7. `warnings`: data-quality and optional plotting dependency messages.

`figures` contains `monthly_volume`, `monthly_bands`, and `histogram` when
Matplotlib is installed. After assigning the dictionary returned by `validate_external_dataframe` to `report`, save its histogram with:

```python
report["figures"]["histogram"].savefig("provider-density.png", dpi=150)
```

## Matching and data quality

Coverage uses an inner join of distinct **valid** keys. Any SQL-null key
component invalidates the key. Submitted match percentage divides matched keys
by distinct valid submitted keys; received match percentage uses distinct valid
received keys. Missing/unexpected counts also concern valid keys only.

Each dataset summary includes `rows`, `distinct_keys` (including null-containing
combinations), `valid_distinct_keys`, `null_key_rows`, `duplicate_key_groups`,
and `duplicate_key_rows`. Duplicate groups have more than one row; duplicate
rows count excess rows beyond the first per group, including null-key groups.
These categories may overlap. No row is removed from score analyses: unmatched
records, duplicate records and null-key rows all contribute.

SQL null and numeric NaN are missing scores. Negative infinity counts as
`below_range`; positive infinity counts as `above_range`. Both also retain the
existing `invalid` nonfinite diagnostic, so these counts overlap. Out-of-range
scores are never clipped or assigned to Missing or a decile.

Immediately after the score-quality summary, a **bold red HTML warning** shows
both range counts, including zero, before any charts. Without IPython or rich
warning rendering, a clearly labeled `SCORE RANGE WARNING` is printed instead.
When both counts are zero, a normal `SCORE RANGE OK` status appears.
`range_status` and `range_warning` return this message and its severity.

SQL-null dates and invalid dates are counted separately. Unsupported strings,
impossible dates and empty strings are invalid. These rows remain in overall
score/matching metrics and the histogram but cannot enter monthly analyses.

## Chart interpretation

The volume columns count every received row with a valid monthly date. Changes
may reflect provider coverage as well as changes in the submitted population.

The stability chart is a 100% stacked column per month, ordered `Missing`,
`D1`, ..., `D10`, using fixed colors. Its denominator includes every received
row in that month, including missing and out-of-range scores.
When any received score is out of range, additional `Below 0` and `Above 1000`
quality categories appear in orange and red with legend entries; they are not
deciles. Each monthly column still sums to 100%. Missing scores have their own band.
The baseline's finite, nonmissing scores within [0, 1000] determine p10 through
p90 using Spark `percentile_approx` with accuracy 10000 (relative rank error 1/10000).
Thresholds are calculated once and reused for every cohort:

- D1: `[0, p10]`.
- D2 through D9: `(previous cutoff, current cutoff]`.
- D10: `(p90, 1000]`.

Cutoff equality belongs to the first eligible band. Repeated cutoffs create
empty bands; identical scores are never split. All ten labels remain in the
table, even for tiny or constant baselines. Ties can prevent baseline bands from
containing exactly 10% each. A constant baseline puts all baseline scores in D1.
A shift toward higher bands indicates higher scores relative to the same
baseline thresholds; this alone does not establish improved model quality.

The density histogram uses `[0,100)`, `[100,200)`, ..., `[900,1000]`.
Exactly 100 belongs to the second bin; exactly 1000 belongs to the last bin.
Density is `count / (in-range count * 100)`, so total bar area is one. Bin
percentages use only finite in-range scores. Missing, invalid and out-of-range
scores are never clipped into bins. The report explicitly displays the excluded
below-range and above-range counts. An empty state explains when no in-range
scores exist; counts remain zero and percentages/densities are `None`.

## Example and scale

Run [the simulated example](../examples/external_validation.py) with
`python examples/external_validation.py`. It includes three months, missing and
unexpected keys, duplicate keys, missing scores and a visible upward score shift.
The README shows both default and explicit baseline calls.

Joins, key counts, date derivation, quantiles, score-band assignment and
aggregations execute in Spark SQL/DataFrame APIs, compatible with Spark 3.5+.
Only scalar summaries, monthly aggregates, band aggregates and ten histogram
bins reach the driver; no raw rows, RDDs, SparkContext or `toPandas()` are used.
Driver memory scales with the number of months, not customer rows. Multiple
Spark actions and shuffles are required; users may cache inputs when reused.
The function does not persist inputs or write local files.
