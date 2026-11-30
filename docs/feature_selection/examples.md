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

result = distribution_stability(df_train, df_oot, features, max_psi=0.10)
result.bin_details.show()
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import distribution_stability

result = distribution_stability(df_train, df_oot, features, max_psi=0.10)
print(result.selected_features)
```

## completeness

[How completeness works](completeness.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import completeness

result = completeness(
    df=df_train,  # Training rows used to fit the selector.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    min_completeness=0.95,  # Keep columns with observed values in at least this fraction of rows.
    group_by=["fold"],  # Report completeness for each observed group.
    require_all_groups=False,  # Require the completeness cutoff in every group when enabled.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import completeness

result = completeness(
    df=df_train,  # Training rows used to fit the selector.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    min_completeness=0.95,  # Keep columns with observed values in at least this fraction of rows.
    group_by=["reference_date"],  # Report completeness for each observed group.
    require_all_groups=False,  # Require the completeness cutoff in every group when enabled.
)
print(result.selected_features)
```

## cardinality

[How cardinality works](cardinality.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import cardinality

result = cardinality(
    df=df_train,  # Training rows used to fit the selector.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    min_unique=2,  # Minimum number of distinct nonmissing values to keep a column.
    max_unique=None,  # Optional upper limit on distinct nonmissing values.
    max_unique_ratio=None,  # Optional upper limit on distinct nonmissing values divided by total rows.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import cardinality

result = cardinality(
    df=df_train,  # Training rows used to fit the selector.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    min_unique=2,  # Minimum number of distinct nonmissing values to keep a column.
    max_unique=None,  # Optional upper limit on distinct nonmissing values.
    max_unique_ratio=None,  # Optional upper limit on distinct nonmissing values divided by total rows.
)
print(result.selected_features)
```

## variance_filter

[How variance_filter works](variance_filter.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import variance_filter

result = variance_filter(
    df=df_train,  # Training rows used to fit the selector.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    min_variance=0.0,  # Keep columns whose population variance exceeds this cutoff.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import variance_filter

result = variance_filter(
    df=df_train,  # Training rows used to fit the selector.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    min_variance=0.0,  # Keep columns whose population variance exceeds this cutoff.
)
print(result.selected_features)
```

## correlation_filter

[How correlation_filter works](correlation_filter.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import correlation_filter

result = correlation_filter(
    df=df_train,  # Training rows used to fit the selector.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    threshold=0.9,  # Reject a later column if its absolute correlation with a retained one reaches this value.
    method="pearson",  # Correlation measure used to compare feature pairs.
    max_features=256,  # Limit the number of columns in the driver-side correlation matrix.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import correlation_filter

result = correlation_filter(
    df=df_train,  # Training rows used to fit the selector.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    threshold=0.9,  # Reject a later column if its absolute correlation with a retained one reaches this value.
    method="pearson",  # Correlation measure used to compare feature pairs.
)
print(result.selected_features)
```

## mutual_information

[How mutual_information works](mutual_information.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import mutual_information

result = mutual_information(
    df=df_train,  # Training rows used to fit the selector.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    threshold=None,  # Optional minimum score a feature must reach to qualify.
    top_k=1,  # Optional limit on the number of highest-ranked features retained.
    discrete_features=False,  # Identify discrete inputs. False treats the feature columns as continuous.
    n_bins=10,  # Requested number of bins for continuous values.
    relative_error=0.001,  # Allowed rank error when Spark approximates quantile boundaries.
    max_categories=1000,  # Limit distinct levels per discrete feature to bound counting costs.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import mutual_information

result = mutual_information(
    df=df_train,  # Training rows used to fit the selector.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    threshold=None,  # Optional minimum score a feature must reach to qualify.
    top_k=1,  # Optional limit on the number of highest-ranked features retained.
    random_state=42,  # Seed for reproducible random choices.
    discrete_features=False,  # Identify discrete inputs. False treats the feature columns as continuous.
    n_neighbors=3,  # Number of neighbors used to estimate dependence for continuous inputs.
)
print(result.selected_features)
```

## chi_square

[How chi_square works](chi_square.md#how-it-works). Binary indicators satisfy the pandas count and Spark category-code requirements.

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import chi_square

counts = df_train.select(
    "target", *((F.col(c) > 0).cast("int").alias(c) for c in features)
)
result = chi_square(
    df=counts,  # Training rows used to fit the selector.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    max_p_value=0.05,  # Largest unadjusted p-value that qualifies a feature for selection.
    top_k=None,  # Optional limit on the number of highest-ranked features retained.
    max_categories=1000,  # Limit distinct levels per discrete feature to bound counting costs.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import chi_square

counts = counts_df
result = chi_square(
    df=counts,  # Training rows used to fit the selector.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    max_p_value=0.05,  # Largest unadjusted p-value that qualifies a feature for selection.
    top_k=None,  # Optional limit on the number of highest-ranked features retained.
)
print(result.selected_features)
```

## anova

[How anova works](anova.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import anova

result = anova(
    df=df_train,  # Training rows used to fit the selector.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    max_p_value=0.05,  # Largest unadjusted p-value that qualifies a feature for selection.
    top_k=None,  # Optional limit on the number of highest-ranked features retained.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import anova

result = anova(
    df=df_train,  # Training rows used to fit the selector.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    max_p_value=0.05,  # Largest unadjusted p-value that qualifies a feature for selection.
    top_k=None,  # Optional limit on the number of highest-ranked features retained.
)
print(result.selected_features)
```

## information_value

[How information_value works](information_value.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import information_value

result = information_value(
    df=df_train,  # Training rows used to fit the selector.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    n_bins=10,  # Requested number of bins for continuous values.
    min_iv=0.02,  # Minimum information value required to retain a feature.
    smoothing=0.5,  # Pseudocount added to event and non-event bin counts before calculating WoE.
    binning="quantile",  # Rule for placing numeric bin boundaries. Quantile uses sample quantiles.
    relative_error=0.001,  # Allowed rank error when Spark approximates quantile boundaries.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import information_value

result = information_value(
    df=df_train,  # Training rows used to fit the selector.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    n_bins=10,  # Requested number of bins for continuous values.
    min_iv=0.02,  # Minimum information value required to retain a feature.
    smoothing=0.5,  # Pseudocount added to event and non-event bin counts before calculating WoE.
    binning="quantile",  # Rule for placing numeric bin boundaries. Quantile uses sample quantiles.
)
print(result.selected_features)
```

## feature_importance_selection

[How feature_importance_selection works](feature_importance_selection.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import feature_importance_selection

result = feature_importance_selection(
    df_train=df_train,  # Training rows used to fit the selector.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    df_oot=None,  # Optional held-out frame for evaluating the selected-feature model.
    df_scoring=None,  # Optional additional frame to score with the final model.
    run_name="feature_selection",  # Label used to identify the training run and its outputs.
    n_tiles=10,  # Number of score tiles used for Spark evaluation metrics.
    model="decision_tree",  # Estimator used to fit the candidate features.
    model_params=None,  # Estimator settings.
    threshold=None,  # Optional minimum score a feature must reach to qualify.
    top_k=1,  # Optional limit on the number of highest-ranked features retained.
    random_state=42,  # Seed for reproducible random choices.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import feature_importance_selection

result = feature_importance_selection(
    df_train=df_train,  # Training rows used to fit the selector.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    df_oot=None,  # Optional held-out frame for evaluating the selected-feature model.
    df_scoring=None,  # Optional additional frame to score with the final model.
    run_name="feature_selection",  # Label used to identify the training run and its outputs.
    model="decision_tree",  # Estimator used to fit the candidate features.
    model_params=None,  # Estimator settings.
    threshold=None,  # Optional minimum score a feature must reach to qualify.
    top_k=1,  # Optional limit on the number of highest-ranked features retained.
    random_state=42,  # Seed for reproducible random choices.
)
print(result.selected_features)
```

## l1_selection

[How l1_selection works](l1_selection.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import l1_selection

result = l1_selection(
    df_train=df_train,  # Training rows used to fit the selector.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    df_oot=None,  # Optional held-out frame for evaluating the selected-feature model.
    df_scoring=None,  # Optional additional frame to score with the final model.
    run_name="feature_selection",  # Label used to identify the training run and its outputs.
    n_tiles=10,  # Number of score tiles used for Spark evaluation metrics.
    reg_param=0.1,  # Regularization strength. Larger values shrink coefficients more.
    coefficient_tolerance=1e-08,  # Keep features whose absolute coefficient exceeds this value.
    max_iter=100,  # Maximum solver iterations for the regularized logistic fit.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import l1_selection

result = l1_selection(
    df_train=df_train,  # Training rows used to fit the selector.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    df_oot=None,  # Optional held-out frame for evaluating the selected-feature model.
    df_scoring=None,  # Optional additional frame to score with the final model.
    run_name="feature_selection",  # Label used to identify the training run and its outputs.
    C=1.0,  # Inverse regularization strength. Smaller values shrink coefficients more.
    coefficient_tolerance=1e-08,  # Keep features whose absolute coefficient exceeds this value.
    random_state=42,  # Seed for reproducible random choices.
    max_iter=1000,  # Maximum solver iterations for the regularized logistic fit.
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
    df_train, "target", features, model="decision_tree"
).model
result = permutation_importance_selection(
    model=model,  # Already-fitted classifier to rescore after each shuffle.
    df=df_oot,  # Held-out rows on which shuffling a feature measures the score decrease.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    scoring="roc_auc",  # Metric used to evaluate predictions. Here it is area under the ROC curve.
    n_repeats=5,  # Number of shuffles per feature when measuring the score decrease.
    random_state=42,  # Seed for reproducible random choices.
    threshold=None,  # Optional minimum score a feature must reach to qualify.
    top_k=1,  # Optional limit on the number of highest-ranked features retained.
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
    df_train, "target", features, model="decision_tree"
).model
result = permutation_importance_selection(
    model=model,  # Already-fitted classifier to rescore after each shuffle.
    df=df_oot,  # Held-out rows on which shuffling a feature measures the score decrease.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    scoring="roc_auc",  # Metric used to evaluate predictions. Here it is area under the ROC curve.
    n_repeats=5,  # Number of shuffles per feature when measuring the score decrease.
    random_state=42,  # Seed for reproducible random choices.
    threshold=None,  # Optional minimum score a feature must reach to qualify.
    top_k=1,  # Optional limit on the number of highest-ranked features retained.
    n_jobs=None,  # Number of parallel workers. None uses the configured joblib default.
)
print(result.selected_features)
```

## rfe

[How rfe works](rfe.md#how-it-works). Both examples write iteration reports under `feature_selection_runs/`.

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import rfe

result = rfe(
    run_name="example",  # Label used to identify the training run and its outputs.
    target_col="target",  # Column containing the class label.
    df_train=df_train,  # Training rows used to fit the selector.
    df_oot=df_oot,  # Held-out rows used to evaluate the elimination fits.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    model="logistic_regression",  # Estimator used to fit the candidate features.
    step=1,  # Number of features removed in each elimination round.
    n_feat_final=1,  # Number of features to retain at the end of elimination.
    model_params=None,  # Estimator settings.
    output_dir="feature_selection_runs",  # Parent directory for iteration reports and selected-feature outputs.
    df_scoring=None,  # Optional additional frame to score with the final model.
    mlflow_logging=False,  # Enable MLflow tracking for this run.
    signature=False,  # Include an MLflow model signature when logging the model.
    n_tiles=10,  # Number of score tiles used for Spark evaluation metrics.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import rfe

result = rfe(
    run_name="example",  # Label used to identify the training run and its outputs.
    target_col="target",  # Column containing the class label.
    df_train=df_train,  # Training rows used to fit the selector.
    df_oot=df_oot,  # Held-out rows used to evaluate the elimination fits.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    model="logistic_regression",  # Estimator used to fit the candidate features.
    step=1,  # Number of features removed in each elimination round.
    n_feat_final=1,  # Number of features to retain at the end of elimination.
    model_params=None,  # Estimator settings.
    output_dir="feature_selection_runs",  # Parent directory for iteration reports and selected-feature outputs.
    df_scoring=None,  # Optional additional frame to score with the final model.
    mlflow_logging=False,  # Enable MLflow tracking for this run.
    signature=False,  # Include an MLflow model signature when logging the model.
)
print(result.selected_features)
```

## rfecv

[How rfecv works](rfecv.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import rfecv

result = rfecv(
    df=df_train,  # Training rows used to fit the selector.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    model="logistic_regression",  # Estimator used to fit the candidate features.
    model_params=None,  # Estimator settings.
    scoring="roc_auc",  # Metric used to evaluate predictions. Here it is area under the ROC curve.
    cv=3,  # Number of cross-validation folds used to score candidate subsets.
    fold_col="fold",  # Column assigning each training row to a validation fold.
    step=1,  # Number of features removed in each elimination round.
    min_features_to_select=1,  # Smallest subset size considered during elimination.
    random_state=42,  # Seed for reproducible random choices.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import rfecv

result = rfecv(
    df_train=df_train,  # Training rows used to fit the selector.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    df_oot=None,  # Optional held-out frame for evaluating the selected-feature model.
    df_scoring=None,  # Optional additional frame to score with the final model.
    run_name="feature_selection",  # Label used to identify the training run and its outputs.
    model="logistic_regression",  # Estimator used to fit the candidate features.
    model_params=None,  # Estimator settings.
    scoring="roc_auc",  # Metric used to evaluate predictions. Here it is area under the ROC curve.
    cv=3,  # Number of cross-validation folds used to score candidate subsets.
    step=1,  # Number of features removed in each elimination round.
    min_features_to_select=1,  # Smallest subset size considered during elimination.
    n_jobs=None,  # Number of parallel workers. None uses the configured joblib default.
    random_state=42,  # Seed for reproducible random choices.
)
print(result.selected_features)
```

## sequential_selection

[How sequential_selection works](sequential_selection.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import sequential_selection

result = sequential_selection(
    df=df_train,  # Training rows used to fit the selector.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    model="logistic_regression",  # Estimator used to fit the candidate features.
    model_params=None,  # Estimator settings.
    direction="forward",  # Forward adds one feature at a time. Backward starts with all candidates.
    n_features_to_select=1,  # Number of features in the final greedy subset.
    scoring="roc_auc",  # Metric used to evaluate predictions. Here it is area under the ROC curve.
    cv=3,  # Number of cross-validation folds used to score candidate subsets.
    fold_col="fold",  # Column assigning each training row to a validation fold.
    random_state=42,  # Seed for reproducible random choices.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import sequential_selection

result = sequential_selection(
    df_train=df_train,  # Training rows used to fit the selector.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    df_oot=None,  # Optional held-out frame for evaluating the selected-feature model.
    df_scoring=None,  # Optional additional frame to score with the final model.
    run_name="feature_selection",  # Label used to identify the training run and its outputs.
    model="logistic_regression",  # Estimator used to fit the candidate features.
    model_params=None,  # Estimator settings.
    direction="forward",  # Forward adds one feature at a time. Backward starts with all candidates.
    n_features_to_select=1,  # Number of features in the final greedy subset.
    scoring="roc_auc",  # Metric used to evaluate predictions. Here it is area under the ROC curve.
    cv=3,  # Number of cross-validation folds used to score candidate subsets.
    n_jobs=None,  # Number of parallel workers. None uses the configured joblib default.
    random_state=42,  # Seed for reproducible random choices.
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
    df=df_train,  # Training rows used to fit the selector.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    method="feature_importance",  # Base selector to run on each resample or group.
    n_iterations=20,  # Number of bootstrap selection rounds.
    sample_fraction=0.8,  # Size of each bootstrap sample relative to the training data.
    min_frequency=0.8,  # Minimum fraction of selections a feature must appear in to survive.
    random_state=42,  # Seed for reproducible random choices.
    group_by=["fold"],  # Resample within each group.
    selector_kwargs={"top_k": 1},  # Base selector options.
    max_groups=100,  # Maximum number of groups Spark will process for grouped selection.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import stability_selection

result = stability_selection(
    df_train=df_train,  # Training rows used to fit the selector.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    df_oot=None,  # Optional held-out frame for evaluating the selected-feature model.
    df_scoring=None,  # Optional additional frame to score with the final model.
    run_name="feature_selection",  # Label used to identify the training run and its outputs.
    method="feature_importance",  # Base selector to run on each resample or group.
    n_iterations=20,  # Number of bootstrap selection rounds.
    sample_fraction=0.8,  # Size of each bootstrap sample relative to the training data.
    min_frequency=0.8,  # Minimum fraction of selections a feature must appear in to survive.
    random_state=42,  # Seed for reproducible random choices.
    group_by=["reference_date"],  # Resample within each group.
    selector_kwargs={"top_k": 1},  # Base selector options.
)
print(result.selected_features)
```

## boruta

[How boruta works](boruta.md#what-a-shadow-feature-is). Install the `boruta` extra for the pandas example.

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import boruta

result = boruta(
    df=df_train,  # Training rows used to fit the selector.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    model="random_forest",  # Estimator used to fit the candidate features.
    model_params=None,  # Estimator settings.
    n_estimators=100,  # Number of trees used to compare original and shadow features.
    max_iter=30,  # Iteration budget for comparing features with randomized shadows.
    perc=100,  # Percentile of shadow importances that an original feature must beat.
    alpha=0.05,  # Significance level for testing repeated wins against shadow features.
    two_step=True,  # Apply the two-stage multiple-testing correction for Boruta decisions.
    random_state=42,  # Seed for reproducible random choices.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import boruta

result = boruta(
    df_train=df_train,  # Training rows used to fit the selector.
    target_col="target",  # Column containing the class label.
    feature_cols=features,  # Ordered candidate columns to evaluate.
    df_oot=None,  # Optional held-out frame for evaluating the selected-feature model.
    df_scoring=None,  # Optional additional frame to score with the final model.
    run_name="feature_selection",  # Label used to identify the training run and its outputs.
    model="random_forest",  # Estimator used to fit the candidate features.
    model_params=None,  # Estimator settings.
    n_estimators="auto",  # Let BorutaPy choose the forest size from the remaining feature count.
    max_iter=30,  # Iteration budget for comparing features with randomized shadows.
    perc=100,  # Percentile of shadow importances that an original feature must beat.
    alpha=0.05,  # Significance level for testing repeated wins against shadow features.
    random_state=42,  # Seed for reproducible random choices.
)
print(result.selected_features)
```
