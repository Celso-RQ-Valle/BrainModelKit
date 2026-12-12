# Stability Selection (VDI / Feature PSI)

Use `distribution_stability` to keep features whose distributions change little between two populations. In BrainModelKit, **VDI** means computing the population stability index (PSI) separately for each feature. This definition is specific to this selector. A feature can have low PSI and little predictive value. PSI alone does not establish causality or explain a shift.

[Stability Selection (Bootstrap)](stability_selection.md) measures how often a base selector chooses a feature across resamples. Its public function remains `stability_selection`. Distribution stability uses no target, resampling, or model fits.

## Signatures and parameters

| Backend | Signature |
| --- | --- |
| pandas | `distribution_stability(df_train, df_oot, feature_cols=None, *, n_bins=10, max_psi=0.10, smoothing=0.5, group_by=None, require_all_groups=False)` |
| PySpark | `distribution_stability(df_train, df_oot, feature_cols=None, *, n_bins=10, max_psi=0.10, smoothing=0.5, group_by=None, require_all_groups=False, relative_error=0.001)` |

| Parameter | Meaning |
| --- | --- |
| `df_train` | Nonempty reference population. All cut points, constants, and known categories are fitted here. |
| `df_oot` | Nonempty comparison population. Using this population to choose features makes it development data, even when unlabeled. Retain a separate final holdout. |
| `feature_cols` | Explicit, ordered sequence of unique column names present in both frames. Both frames must have unique column names. |
| `n_bins` | Integer of at least two. The default requests reference deciles for numeric features. |
| `max_psi` | Finite nonnegative upper limit. Equality passes. The default of 0.10 is configurable and has no universal statistical acceptance interpretation. |
| `smoothing` | Finite positive pseudocount added to every aligned bin in each population. |
| `group_by` | Optional comparison-frame column name or list of unique scalar grouping keys. Null keys form observed groups. Avoid diagnostic names and the reserved `__bmk_` prefix. |
| `require_all_groups` | With `False`, select on global PSI. With `True`, require global PSI and every group PSI to pass. Strict mode requires grouping keys. |
| `relative_error` | Spark quantile rank error in [0, 1]. Zero requests exact quantiles and can cost more. |

## How it works

1. Fit bins once using nonmissing reference values. Numeric features use the requested interior quantiles. pandas takes the lower observed order statistic. Spark uses native approximate quantiles and exact extrema. The resulting cut points can differ.
2. Apply the same definitions to reference rows, comparison rows, and every comparison group. Numeric intervals are open on the left and closed on the right, so a value equal to a cut enters the lower bin. The first and last intervals extend without bound. Duplicate cuts merge. A minimum cut can separate a binary predictor; a maximum cut is discarded. If every cut equals the maximum of a nonconstant reference, split at the observed minimum.
3. Align counts over the entire bin universe, including empty bins. For each bin `i`, let `r[i]` and `c[i]` be its counts, `R` and `C` the population totals, `s` the smoothing parameter, and `K` the aligned bin count.

   ```text
   p_reference[i]  = (r[i] + s) / (R + s*K)
   p_comparison[i] = (c[i] + s) / (C + s*K)
   PSI = sum((p_comparison[i] - p_reference[i]) * log(p_comparison[i] / p_reference[i]))
   ```

   The logarithm is natural. Each contribution is nonnegative apart from numerical roundoff. Lower PSI indicates less shift. Smoothing and sample size affect PSI: even equal raw proportions can give different smoothed proportions when population sizes differ. This matters especially in small groups.

### Types and special bins

- Integer and floating numeric features share a numeric comparison domain. Numeric codes follow numeric binning. Integers must be within the inclusive range from `-2**53` to `2**53` for double-precision binning. Infinity is rejected. Nulls and numeric NaNs use a dedicated missing bin, so missingness changes contribute.
- A constant numeric reference gets separate below, equal, above, and missing bins. A shift entirely away from the constant remains observable. An entirely missing numeric reference has an open-ended observed-value bin and a missing bin. Location shift within that observed bin cannot be estimated from the reference.
- Strings and booleans use the reference's observed categories, an unseen-category bin, and a separate missing bin. Boolean and string domains remain distinct. String labels such as `"missing"` are ordinary categories. The reference limit is 100 observed categories per feature; excess cardinality raises an error. Empty and constant categorical references retain the unseen and missing bins.
- pandas also accepts string/boolean categorical and object columns containing a single supported type. An untyped all-null column can match the other frame's type. Datetimes, complex/nested values and decimal features require explicit preprocessing.

### Global and grouped decisions

Only the comparison population is grouped. Every group uses the same global reference counts, cut points, and categories. The grouping columns can be absent from training. Different population composition alone can yield high segment PSI against the global baseline, even without temporal deterioration. Inspect group sizes and bin contributions before interpreting a threshold crossing.

## Results

`SelectionResult.selected_features` and `rejected_features` preserve input order. An empty selected list is valid.

| Field | Contents |
| --- | --- |
| `feature_table` | One row per feature with global `psi`, unsmoothed `missing_rate_train` and `missing_rate_oot`, `requested_n_bins`, `effective_n_bins` (all aligned bins including missing/unseen), `global_pass`, `all_groups_pass` (strict mode), and final `selected`. `status` flags a constant or all-missing reference. |
| `bin_details` | Global counts, smoothed proportions and PSI `contribution`. Each bin has a feature, integer bin ID, kind, bounds or category label, and missing/unseen indicators. A null bound denotes an open end for an interval. |
| `grouped_table` | When requested, one row per observed key combination and feature, with comparison row count, group `psi` and `group_pass`. |
| `metadata` | Selection parameters and fitted `bin_definitions`, including numeric cuts, constant values or ordered category labels. |

## Runnable examples

Both examples have identical global populations and two different segments. The null region is retained. The global rule keeps `balance`; the strict rule rejects it.

### pandas

```python
import pandas as pd

from brainmodelkit.feature_selection.pandas import distribution_stability

df_train = pd.DataFrame({"balance": [0.0, 0.0, 1.0, 1.0]})
df_validation = df_train.assign(
    region=[None, None, "B", "B"], channel=["web"] * 4, month=[1] * 4
)
for strict in (False, True):
    result = distribution_stability(
        df_train=df_train,  # Required: reference rows for deriving bins; label unnecessary (pd.DataFrame). No default.
        df_oot=df_validation,  # Required: comparison rows; label unnecessary (pd.DataFrame). No default.
        feature_cols=[
            "balance"
        ],  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
        max_psi=0.0,  # Optional: inclusive upper bound on feature PSI (float). Default=0.1.
        group_by=[
            "region",
            "channel",
            "month",
        ],  # Optional: grouping column name or ordered list of keys (str | Sequence[str] | None). Default=None.
        require_all_groups=strict,  # Optional: require the cutoff in every observed group as well as overall (bool). Default=False.
    )
    print(result.selected_features)
    print(result.grouped_table)
```

### PySpark

```python
from pyspark.sql import SparkSession

from brainmodelkit.feature_selection.pyspark import distribution_stability

spark = SparkSession.builder.master("local[2]").getOrCreate()
df_train = spark.createDataFrame([(0.0,), (0.0,), (1.0,), (1.0,)], "balance double")
df_validation = spark.createDataFrame(
    [(0.0, None, "web", 1), (1.0, "B", "web", 1)] * 2,
    "balance double, region string, channel string, month int",
)
for strict in (False, True):
    result = distribution_stability(
        df_train=df_train,  # Required: reference rows for deriving bins; label unnecessary (DataFrame). No default.
        df_oot=df_validation,  # Required: comparison rows; label unnecessary (DataFrame). No default.
        feature_cols=[
            "balance"
        ],  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
        max_psi=0.0,  # Optional: inclusive upper bound on feature PSI (float). Default=0.1.
        group_by=[
            "region",
            "channel",
            "month",
        ],  # Optional: grouping column name or ordered list of keys (str | Sequence[str] | None). Default=None.
        require_all_groups=strict,  # Optional: require the cutoff in every observed group as well as overall (bool). Default=False.
    )
    print(result.selected_features)
    result.grouped_table.show()
```

The repository example also runs with `python examples/feature_selection/method_example.py --backend pandas --method distribution_stability` or `--backend spark`.

## Computational cost and practical limits

The typical tier is **moderate**, comparable to information value. Completeness needs availability counts, and cardinality needs distinct counts. Feature PSI also estimates reference quantiles, bins two populations, and aggregates aligned counts. Grouping adds comparison histograms and work proportional to observed groups times aligned bins. Many groups, wide frames, or exact Spark quantiles can raise the cost substantially. Stability Selection (Bootstrap) additionally pays for repeated selector fits.

Spark computes numeric quantiles together, bounds category definitions, and aggregates feature/bin counts on executors. Global bin details and segment tables remain distributed. Collecting them in application code can be costly. The selector does not persist frames or change caller-owned caches. These cost tiers describe the operations, without a timing benchmark.
