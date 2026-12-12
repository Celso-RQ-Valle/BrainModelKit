# Feature selection examples

Create the sample data once using the [PySpark setup](spark.md#example-data) or [pandas setup](setup.md). Then choose a selector below and run its example to get the selected column names in `result.selected_features`.

## Find a selector by goal

The relative cost tiers apply to both backends. Runtime depends on data size, estimator, and the number of fits or repeats. See the [backend cost comparison](../selection-costs.md) for the main cost drivers.

| Goal | Method and examples | Relative cost |
| --- | --- | --- |
| Remove columns with too many missing values | [`completeness`](#completeness) | Low |
| Drop constant or low-variance columns | [`variance_filter`](#variance_filter) | Low |
| Screen columns by distinct value count | [`cardinality`](#cardinality) | Low to moderate |
| Find numeric features whose class means differ | [`anova`](#anova) | Low to moderate |
| Test counts or category codes for association with the target | [`chi_square`](#chi_square) | Low to moderate |
| Compare event and non-event distributions across bins | [`information_value`](#information_value) | Moderate |
| Compare feature distributions across populations | [Stability Selection (VDI / Feature PSI)](#distribution_stability) | Moderate |
| Detect nonlinear dependence on the target | [`mutual_information`](#mutual_information) | Moderate |
| Remove highly correlated features | [`correlation_filter`](#correlation_filter) | Moderate to high |
| Select a sparse set of logistic regression coefficients | [`l1_selection`](#l1_selection) | Moderate to high |
| Rank features by fitted model importance | [`feature_importance_selection`](#feature_importance_selection) | Moderate to high |
| Measure how much a fitted model relies on each feature | [`permutation_importance_selection`](#permutation_importance_selection) | High |
| Remove the least important features until a chosen size | [`rfe`](#rfe) | High |
| Find features repeatedly selected across samples | [Stability Selection (Bootstrap)](#stability_selection) | High to very high |
| Choose the elimination subset size by cross-validation | [`rfecv`](#rfecv) | Very high |
| Build a subset by adding or removing one feature at a time | [`sequential_selection`](#sequential_selection) | Very high |
| Identify all relevant features using shuffled shadow features | [`boruta`](#boruta) | Very high |

Each selector call shows every parameter for that backend. Single-frame selectors take `df`. Selectors with OOT evaluation take `df_train` and `df_oot`. Each method link explains its parameters and selection rules.

For completeness and Stability Selection (Bootstrap), pass grouping columns as a list, even for one column. Use `None` for the whole training frame. With two or more columns, each distinct combination of their values defines a group.

<a id="distribution_stability"></a>

## Stability Selection (VDI / Feature PSI)

Run the data setup for your backend. Both frames participate in feature selection; keep a separate final holdout. The [method guide](distribution_stability.md#runnable-examples) also shows three grouping columns with null keys.

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import distribution_stability

result = distribution_stability(
    df_train=df_train,  # Required: reference rows for deriving bins; no label needed (DataFrame). No default.
    df_oot=df_validation,  # Required: comparison rows; no label needed (DataFrame). No default.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    max_psi=0.10,  # Optional: inclusive upper bound on feature PSI (float). Default=0.1.
)
result.bin_details.show()
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import distribution_stability

result = distribution_stability(
    df_train=df_train,  # Required: reference rows for deriving bins; no label needed (pd.DataFrame). No default.
    df_oot=df_validation,  # Required: comparison rows; no label needed (pd.DataFrame). No default.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    max_psi=0.10,  # Optional: inclusive upper bound on feature PSI (float). Default=0.1.
)
print(result.selected_features)
```

## completeness

[How completeness works](completeness.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import completeness

result = completeness(
    df=df_train,  # Required: input rows for this operation (DataFrame). No default.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    min_completeness=0.95,  # Optional: minimum nonmissing fraction (float). Default=0.7.
    group_by=[
        "fold"
    ],  # Optional: grouping column name or ordered list of keys (str | Sequence[str] | None). Default=None.
    require_all_groups=False,  # Optional: require the cutoff in every observed group as well as overall (bool). Default=False.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import completeness

result = completeness(
    df=df_train,  # Required: input rows for this operation (pd.DataFrame). No default.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    min_completeness=0.95,  # Optional: minimum nonmissing fraction (float). Default=0.7.
    group_by=[
        "reference_date"
    ],  # Optional: grouping column name or ordered list of keys (str | Sequence[str] | None). Default=None.
    require_all_groups=False,  # Optional: require the cutoff in every observed group as well as overall (bool). Default=False.
)
print(result.selected_features)
```

## cardinality

[How cardinality works](cardinality.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import cardinality

result = cardinality(
    df=df_train,  # Required: input rows for this operation (DataFrame). No default.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    min_unique=2,  # Optional: inclusive lower bound on distinct nonmissing values (int). Default=2.
    max_unique=None,  # Optional: inclusive upper bound on distinct nonmissing values (int | None). Default=None.
    max_unique_ratio=None,  # Optional: maximum distinct count divided by total rows (float | None). Default=None.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import cardinality

result = cardinality(
    df=df_train,  # Required: input rows for this operation (pd.DataFrame). No default.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    min_unique=2,  # Optional: inclusive lower bound on distinct nonmissing values (int). Default=2.
    max_unique=None,  # Optional: inclusive upper bound on distinct nonmissing values (int | None). Default=None.
    max_unique_ratio=None,  # Optional: maximum distinct count divided by total rows (float | None). Default=None.
)
print(result.selected_features)
```

## variance_filter

[How variance_filter works](variance_filter.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import variance_filter

result = variance_filter(
    df=df_train,  # Required: input rows for this operation (DataFrame). No default.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    min_variance=0.0,  # Optional: strict lower bound for population variance (float). Default=0.0.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import variance_filter

result = variance_filter(
    df=df_train,  # Required: input rows for this operation (pd.DataFrame). No default.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    min_variance=0.0,  # Optional: strict lower bound for population variance (float). Default=0.0.
)
print(result.selected_features)
```

## correlation_filter

[How correlation_filter works](correlation_filter.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import correlation_filter

result = correlation_filter(
    df=df_train,  # Required: input rows for this operation (DataFrame). No default.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    threshold=0.9,  # Optional: selection cutoff for the method-specific statistic (float). Default=0.9.
    method="pearson",  # Optional: method (str). Default='pearson'.
    max_features=256,  # Optional: maximum candidate count allowed for the correlation matrix (int). Default=256.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import correlation_filter

result = correlation_filter(
    df=df_train,  # Required: input rows for this operation (pd.DataFrame). No default.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    threshold=0.9,  # Optional: selection cutoff for the method-specific statistic (float). Default=0.9.
    method="pearson",  # Optional: method (str). Default='pearson'.
)
print(result.selected_features)
```

## mutual_information

[How mutual_information works](mutual_information.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import mutual_information

result = mutual_information(
    df=df_train,  # Required: input rows for this operation (DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for selection: ordered candidate names (sequence[str]). Signature default=None.
    threshold=None,  # Optional: selection cutoff for the method-specific statistic (float or None). Default=None.
    top_k=1,  # Optional: maximum number of highest-ranked predictors (int). Default=None.
    discrete_features=False,  # Optional: discrete status for all predictors or one flag per predictor (bool). Default=False.
    n_bins=10,  # Optional: n bins (int). Default=10.
    relative_error=0.001,  # Optional: allowed rank error for Spark approximate quantiles (float). Default=0.001.
    max_categories=1000,  # Optional: upper bound on levels per categorical predictor (int). Default=1000.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import mutual_information

result = mutual_information(
    df=df_train,  # Required: input rows for this operation (pd.DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    threshold=None,  # Optional: selection cutoff for the method-specific statistic (float | None). Default=None.
    top_k=1,  # Optional: maximum number of highest-ranked predictors (int | None). Default=None.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
    discrete_features=False,  # Optional: discrete status for all predictors or one flag per predictor (bool | Sequence[bool]). Default=False.
    n_neighbors=3,  # Optional: neighbors used for continuous MI estimation (int). Default=3.
)
print(result.selected_features)
```

## chi_square

[How chi_square works](chi_square.md#how-it-works). Binary indicators satisfy the pandas count and Spark category-code requirements.

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import chi_square

counts = df_train.select(
    "target", *((F.col(c) > 0).cast("int").alias(c) for c in candidate_feature_cols)
)
result = chi_square(
    df=counts,  # Required: input rows for this operation (DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    max_p_value=0.05,  # Optional: inclusive p-value cutoff (float | None). Default=0.05.
    top_k=None,  # Optional: maximum number of highest-ranked predictors (int | None). Default=None.
    max_categories=1000,  # Optional: upper bound on levels per categorical predictor (int). Default=1000.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import chi_square

counts = df_counts
result = chi_square(
    df=counts,  # Required: input rows for this operation (pd.DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    max_p_value=0.05,  # Optional: inclusive p-value cutoff (float | None). Default=0.05.
    top_k=None,  # Optional: maximum number of highest-ranked predictors (int | None). Default=None.
)
print(result.selected_features)
```

## anova

[How anova works](anova.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import anova

result = anova(
    df=df_train,  # Required: input rows for this operation (DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for selection: ordered candidate names (sequence[str]). Signature default=None.
    max_p_value=0.05,  # Optional: inclusive p-value cutoff (float). Default=0.05.
    top_k=None,  # Optional: maximum number of highest-ranked predictors (int or None). Default=None.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import anova

result = anova(
    df=df_train,  # Required: input rows for this operation (pd.DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    max_p_value=0.05,  # Optional: inclusive p-value cutoff (float | None). Default=0.05.
    top_k=None,  # Optional: maximum number of highest-ranked predictors (int | None). Default=None.
)
print(result.selected_features)
```

## information_value

[How information_value works](information_value.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import information_value

result = information_value(
    df=df_train,  # Required: input rows for this operation (DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    n_bins=10,  # Optional: n bins (int). Default=10.
    min_iv=0.02,  # Optional: minimum information value for retention (float | None). Default=None.
    smoothing=0.5,  # Optional: positive pseudocount per bin (float). Default=0.5.
    binning="quantile",  # Optional: binning (str). Default='quantile'.
    relative_error=0.001,  # Optional: allowed rank error for Spark approximate quantiles (float). Default=0.001.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import information_value

result = information_value(
    df=df_train,  # Required: input rows for this operation (pd.DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    n_bins=10,  # Optional: n bins (int). Default=10.
    min_iv=0.02,  # Optional: minimum information value for retention (float | None). Default=None.
    smoothing=0.5,  # Optional: positive pseudocount per bin (float). Default=0.5.
    binning="quantile",  # Optional: binning (str). Default='quantile'.
)
print(result.selected_features)
```

## feature_importance_selection

[How feature_importance_selection works](feature_importance_selection.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import feature_importance_selection

result = feature_importance_selection(
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    df_oot=None,  # Optional: held-out labeled evaluation rows (DataFrame | None). Default=None.
    df_scoring=None,  # Optional: rows with all predictors, label optional (DataFrame | None). Default=None.
    run_name="feature_selection",  # Optional: name for this training or selection run (str). Default='feature_selection'.
    n_tiles=10,  # Optional: number of ordered score groups (int). Default=10.
    model="decision_tree",  # Optional: estimator or supported algorithm (str or estimator). Default='random_forest'.
    model_params=None,  # Optional: concrete estimator settings using backend-native names (dict | None). Default=None.
    threshold=None,  # Optional: selection cutoff for the method-specific statistic (float | None). Default=None.
    top_k=1,  # Optional: maximum number of highest-ranked predictors (int | None). Default=None.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import feature_importance_selection

result = feature_importance_selection(
    df_train=df_train,  # Required: labeled rows used for fitting (pd.DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    df_oot=None,  # Optional: held-out labeled evaluation rows (pd.DataFrame | None). Default=None.
    df_scoring=None,  # Optional: rows with all predictors, label optional (pd.DataFrame | None). Default=None.
    run_name="feature_selection",  # Optional: name for this training or selection run (str). Default='feature_selection'.
    model="decision_tree",  # Optional: estimator or supported algorithm (str or estimator). Default='random_forest'.
    model_params=None,  # Optional: concrete estimator settings using backend-native names (dict | None). Default=None.
    threshold=None,  # Optional: selection cutoff for the method-specific statistic (float | None). Default=None.
    top_k=1,  # Optional: maximum number of highest-ranked predictors (int | None). Default=None.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
)
print(result.selected_features)
```

## l1_selection

[How l1_selection works](l1_selection.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import l1_selection

result = l1_selection(
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    df_oot=None,  # Optional: held-out labeled evaluation rows (DataFrame | None). Default=None.
    df_scoring=None,  # Optional: rows with all predictors, label optional (DataFrame | None). Default=None.
    run_name="feature_selection",  # Optional: name for this training or selection run (str). Default='feature_selection'.
    n_tiles=10,  # Optional: number of ordered score groups (int). Default=10.
    reg_param=0.1,  # Optional: l1 regularization strength (float). Default=0.1.
    coefficient_tolerance=1e-08,  # Optional: strict cutoff on absolute fitted coefficient (float). Default=1e-08.
    max_iter=100,  # Optional: optimizer iteration limit (int). Default=100.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import l1_selection

result = l1_selection(
    df_train=df_train,  # Required: labeled rows used for fitting (pd.DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    df_oot=None,  # Optional: held-out labeled evaluation rows (pd.DataFrame | None). Default=None.
    df_scoring=None,  # Optional: rows with all predictors, label optional (pd.DataFrame | None). Default=None.
    run_name="feature_selection",  # Optional: name for this training or selection run (str). Default='feature_selection'.
    C=1.0,  # Optional: positive inverse regularization strength (float). Default=1.0.
    coefficient_tolerance=1e-08,  # Optional: strict cutoff on absolute fitted coefficient (float). Default=1e-08.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
    max_iter=1000,  # Optional: optimizer iteration limit (int). Default=1000.
)
print(result.selected_features)
```

## permutation_importance_selection

[How permutation_importance_selection works](permutation_importance_selection.md#how-it-works). Fit on training rows and measure the score change on held-out validation rows.

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import (
    feature_importance_selection,
    permutation_importance_selection,
)

model = feature_importance_selection(
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    model="decision_tree",  # Optional: estimator or supported algorithm (str or estimator). Default='random_forest'.
).model
result = permutation_importance_selection(
    model=model,  # Required: fitted estimator expecting the supplied predictor order. No default.
    df=df_validation,  # Required: input rows for this operation (DataFrame). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=candidate_feature_cols,  # Required: unique predictor names in model input order (sequence[str]). No default.
    scoring="roc_auc",  # Optional: scoring (str). Default='roc_auc'.
    n_repeats=5,  # Optional: permutations per predictor (int). Default=5.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
    threshold=None,  # Optional: selection cutoff for the method-specific statistic (float or None). Default=None.
    top_k=1,  # Optional: maximum number of highest-ranked predictors (int). Default=None.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import (
    feature_importance_selection,
    permutation_importance_selection,
)

model = feature_importance_selection(
    df_train=df_train,  # Required: labeled rows used for fitting (pd.DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    model="decision_tree",  # Optional: estimator or supported algorithm (str or estimator). Default='random_forest'.
).model
result = permutation_importance_selection(
    model=model,  # Required: fitted estimator expecting the supplied predictor order. No default.
    df=df_validation,  # Required: input rows for this operation (pd.DataFrame). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    feature_cols=candidate_feature_cols,  # Required: unique predictor names in model input order (Sequence[str]). No default.
    scoring="roc_auc",  # Optional: scoring (str). Default='roc_auc'.
    n_repeats=5,  # Optional: permutations per predictor (int). Default=5.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
    threshold=None,  # Optional: selection cutoff for the method-specific statistic (float | None). Default=None.
    top_k=1,  # Optional: maximum number of highest-ranked predictors (int | None). Default=None.
    n_jobs=None,  # Optional: parallel sklearn workers (int | None). Default=None.
)
print(result.selected_features)
```

## rfe

[How rfe works](rfe.md#how-it-works). Both examples write iteration reports under `feature_selection_runs/`.

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import rfe

result = rfe(
    run_name="example",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_validation,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    feature_cols=candidate_feature_cols,  # Optional: ordered candidate names; inferred from feat_ columns when omitted (sequence[str]). Default=None.
    model="logistic_regression",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    step=1,  # Optional: number of predictors removed per elimination round (int). Default=1.
    n_feat_final=1,  # Optional: number of predictors to retain (int). Default=1.
    model_params=None,  # Optional: concrete estimator settings using backend-native names (dict). Default=None.
    output_dir="feature_selection_runs",  # Optional: parent directory for saved run artifacts (str). Default='feature_selection_runs'.
    df_scoring=None,  # Optional: rows with all predictors, label optional (DataFrame). Default=None.
    mlflow_logging=False,  # Optional: legacy MLflow logging switch (bool). Default=False.
    signature=False,  # Optional: infer an MLflow model signature (bool). Default=False.
    n_tiles=10,  # Optional: number of ordered score groups (int). Default=10.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import rfe

result = rfe(
    run_name="example",  # Required: name for this training or selection run (str). No default.
    target_col="target",  # Required: binary label column (0/1 in these examples) (str). No default.
    df_train=df_train,  # Required: labeled rows used for fitting (DataFrame). No default.
    df_oot=df_validation,  # Required: held-out labeled evaluation rows (DataFrame). No default.
    feature_cols=candidate_feature_cols,  # Optional: ordered candidate names; inferred from feat_ columns when omitted (sequence[str]). Default=None.
    model="logistic_regression",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    step=1,  # Optional: number of predictors removed per elimination round (int). Default=1.
    n_feat_final=1,  # Optional: number of predictors to retain (int). Default=1.
    model_params=None,  # Optional: concrete estimator settings using backend-native names (dict). Default=None.
    output_dir="feature_selection_runs",  # Optional: parent directory for saved run artifacts (str). Default='feature_selection_runs'.
    df_scoring=None,  # Optional: rows with all predictors, label optional (DataFrame). Default=None.
    mlflow_logging=False,  # Optional: legacy MLflow logging switch (bool). Default=False.
    signature=False,  # Optional: infer an MLflow model signature (bool). Default=False.
)
print(result.selected_features)
```

## rfecv

[How rfecv works](rfecv.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import rfecv

result = rfecv(
    df=df_train,  # Required: input rows for this operation (DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for selection: ordered candidate names (sequence[str]). Signature default=None.
    model="logistic_regression",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    model_params=None,  # Optional: concrete estimator settings using backend-native names (dict). Default=None.
    scoring="roc_auc",  # Optional: scoring (str). Default='roc_auc'.
    cv=3,  # Optional: number of validation folds (int). Default=5.
    fold_col="fold",  # Optional: existing Spark integer fold assignment from zero through cv minus one (str). Default=None.
    step=1,  # Optional: number of predictors removed per elimination round (int). Default=1.
    min_features_to_select=1,  # Optional: smallest subset evaluated (int). Default=1.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import rfecv

result = rfecv(
    df_train=df_train,  # Required: labeled rows used for fitting (pd.DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    df_oot=None,  # Optional: held-out labeled evaluation rows (pd.DataFrame | None). Default=None.
    df_scoring=None,  # Optional: rows with all predictors, label optional (pd.DataFrame | None). Default=None.
    run_name="feature_selection",  # Optional: name for this training or selection run (str). Default='feature_selection'.
    model="logistic_regression",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    model_params=None,  # Optional: concrete estimator settings using backend-native names (dict | None). Default=None.
    scoring="roc_auc",  # Optional: scoring (Any). Default='roc_auc'.
    cv=3,  # Optional: number of validation folds (Any). Default=5.
    step=1,  # Optional: number of predictors removed per elimination round (int). Default=1.
    min_features_to_select=1,  # Optional: smallest subset evaluated (int). Default=1.
    n_jobs=None,  # Optional: parallel sklearn workers (int | None). Default=None.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
)
print(result.selected_features)
```

## sequential_selection

[How sequential_selection works](sequential_selection.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import sequential_selection

result = sequential_selection(
    df=df_train,  # Required: input rows for this operation (DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for selection: ordered candidate names (sequence[str]). Signature default=None.
    model="logistic_regression",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    model_params=None,  # Optional: concrete estimator settings using backend-native names (dict). Default=None.
    direction="forward",  # Optional: direction (str). Default='forward'.
    n_features_to_select=1,  # Optional: requested subset size (int). Default=1.
    scoring="roc_auc",  # Optional: scoring (str). Default='roc_auc'.
    cv=3,  # Optional: number of validation folds (int). Default=5.
    fold_col="fold",  # Optional: existing Spark integer fold assignment from zero through cv minus one (str). Default=None.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import sequential_selection

result = sequential_selection(
    df_train=df_train,  # Required: labeled rows used for fitting (pd.DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    df_oot=None,  # Optional: held-out labeled evaluation rows (pd.DataFrame | None). Default=None.
    df_scoring=None,  # Optional: rows with all predictors, label optional (pd.DataFrame | None). Default=None.
    run_name="feature_selection",  # Optional: name for this training or selection run (str). Default='feature_selection'.
    model="logistic_regression",  # Optional: estimator or supported algorithm (str or estimator). Default='logistic_regression'.
    model_params=None,  # Optional: concrete estimator settings using backend-native names (dict | None). Default=None.
    direction="forward",  # Optional: direction (str). Default='forward'.
    n_features_to_select=1,  # Optional: requested subset size (int). Default=1.
    scoring="roc_auc",  # Optional: scoring (Any). Default='roc_auc'.
    cv=3,  # Optional: number of validation folds (Any). Default=5.
    n_jobs=None,  # Optional: parallel sklearn workers (int | None). Default=None.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
)
print(result.selected_features)
```

<a id="stability_selection"></a>

## Stability Selection (Bootstrap)

[How Stability Selection (Bootstrap) works](stability_selection.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import stability_selection

result = stability_selection(
    df=df_train,  # Required: input rows for this operation (DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for selection: ordered candidate names (sequence[str]). Signature default=None.
    method="feature_importance",  # Optional: method (str). Default='feature_importance'.
    n_iterations=20,  # Optional: bootstrap iterations per group (int). Default=20.
    sample_fraction=0.8,  # Optional: fraction of rows sampled per fit (float). Default=0.8.
    min_frequency=0.8,  # Optional: minimum fraction of fits selecting the predictor (float). Default=0.8.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
    group_by=[
        "fold"
    ],  # Optional: grouping column name or ordered list of keys (list). Default=None.
    selector_kwargs={
        "top_k": 1
    },  # Optional: parameter dictionary passed to the base selector (dict). Default=None.
    max_groups=100,  # Optional: cap on distinct groups considered (int). Default=100.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import stability_selection

result = stability_selection(
    df_train=df_train,  # Required: labeled rows used for fitting (pd.DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    df_oot=None,  # Optional: held-out labeled evaluation rows (pd.DataFrame | None). Default=None.
    df_scoring=None,  # Optional: rows with all predictors, label optional (pd.DataFrame | None). Default=None.
    run_name="feature_selection",  # Optional: name for this training or selection run (str). Default='feature_selection'.
    method="feature_importance",  # Optional: method (str). Default='feature_importance'.
    n_iterations=20,  # Optional: bootstrap iterations per group (int). Default=20.
    sample_fraction=0.8,  # Optional: fraction of rows sampled per fit (float). Default=0.8.
    min_frequency=0.8,  # Optional: minimum fraction of fits selecting the predictor (float). Default=0.8.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
    group_by=[
        "reference_date"
    ],  # Optional: grouping column name or ordered list of keys (str | Sequence[str] | None). Default=None.
    selector_kwargs={
        "top_k": 1
    },  # Optional: parameter dictionary passed to the base selector (dict | None). Default=None.
)
print(result.selected_features)
```

## boruta

[How boruta works](boruta.md#what-a-shadow-feature-is). Install the `boruta` extra for the pandas example.

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import boruta

result = boruta(
    df=df_train,  # Required: input rows for this operation (DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for selection: ordered candidate names (sequence[str]). Signature default=None.
    model="random_forest",  # Optional: estimator or supported algorithm (str or estimator). Default='random_forest'.
    model_params=None,  # Optional: concrete estimator settings using backend-native names (dict). Default=None.
    n_estimators=100,  # Optional: number of trees or supported automatic tree-count setting (int). Default=100.
    max_iter=30,  # Optional: optimizer iteration limit (int). Default=100.
    perc=100,  # Optional: percentile of shadow importances used as the threshold (int). Default=100.
    alpha=0.05,  # Optional: significance level for shadow-feature comparisons (float). Default=0.05.
    two_step=True,  # Optional: apply two-stage multiple-testing correction (bool). Default=True.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import boruta

result = boruta(
    df_train=df_train,  # Required: labeled rows used for fitting (pd.DataFrame). No default.
    target_col="target",  # Required for supervised selection: label column (str). Signature default=None.
    feature_cols=candidate_feature_cols,  # Required for this selector: ordered candidate predictor names (Sequence[str] | None). Default=None.
    df_oot=None,  # Optional: held-out labeled evaluation rows (pd.DataFrame | None). Default=None.
    df_scoring=None,  # Optional: rows with all predictors, label optional (pd.DataFrame | None). Default=None.
    run_name="feature_selection",  # Optional: name for this training or selection run (str). Default='feature_selection'.
    model="random_forest",  # Optional: estimator or supported algorithm (str or estimator). Default='random_forest'.
    model_params=None,  # Optional: concrete estimator settings using backend-native names (dict | None). Default=None.
    n_estimators="auto",  # Optional: number of trees or supported automatic tree-count setting (int | str). Default='auto'.
    max_iter=30,  # Optional: optimizer iteration limit (int). Default=100.
    perc=100,  # Optional: percentile of shadow importances used as the threshold (int). Default=100.
    alpha=0.05,  # Optional: significance level for shadow-feature comparisons (float). Default=0.05.
    random_state=42,  # Optional: reproducibility seed (int). Default=42.
)
print(result.selected_features)
```
