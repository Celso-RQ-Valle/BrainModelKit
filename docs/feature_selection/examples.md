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
    df_train=df_train,  # Required (DataFrame): training population.
    df_oot=df_validation,  # Required (DataFrame): development validation rows.
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    max_psi=0.10,  # Optional (float): inclusive upper bound on feature PSI. Default=0.1.
)
result.bin_details.show()
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import distribution_stability

result = distribution_stability(
    df_train=df_train,  # Required (DataFrame): training population.
    df_oot=df_validation,  # Required (DataFrame): development validation rows.
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    max_psi=0.10,  # Optional (float): inclusive upper bound on feature PSI. Default=0.1.
)
print(result.selected_features)
```

## completeness

[How completeness works](completeness.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import completeness

result = completeness(
    df=df_train,  # Required (DataFrame): training population.
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    min_completeness=0.95,  # Optional (float): minimum nonmissing fraction. Default=0.7.
    group_by=[
        "fold"
    ],  # Optional (list[str]): grouping column name or ordered list of keys. Default=None.
    require_all_groups=False,  # Optional (bool): require the cutoff in every observed group as well as overall. Default=False.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import completeness

result = completeness(
    df=df_train,  # Required (DataFrame): training population.
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    min_completeness=0.95,  # Optional (float): minimum nonmissing fraction. Default=0.7.
    group_by=[
        "reference_date"
    ],  # Optional (list[str]): grouping column name or ordered list of keys. Default=None.
    require_all_groups=False,  # Optional (bool): require the cutoff in every observed group as well as overall. Default=False.
)
print(result.selected_features)
```

## cardinality

[How cardinality works](cardinality.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import cardinality

result = cardinality(
    df=df_train,  # Required (DataFrame): training population.
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    min_unique=2,  # Optional (int): inclusive lower bound on distinct nonmissing values. Default=2.
    max_unique=None,  # Optional (int): inclusive upper bound on distinct nonmissing values. Default=None.
    max_unique_ratio=None,  # Optional (float): maximum distinct count divided by total rows. Default=None.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import cardinality

result = cardinality(
    df=df_train,  # Required (DataFrame): training population.
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    min_unique=2,  # Optional (int): inclusive lower bound on distinct nonmissing values. Default=2.
    max_unique=None,  # Optional (int): inclusive upper bound on distinct nonmissing values. Default=None.
    max_unique_ratio=None,  # Optional (float): maximum distinct count divided by total rows. Default=None.
)
print(result.selected_features)
```

## variance_filter

[How variance_filter works](variance_filter.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import variance_filter

result = variance_filter(
    df=df_train,  # Required (DataFrame): training population.
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    min_variance=0.0,  # Optional (float): minimum variance (exclusive). Default=0.0.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import variance_filter

result = variance_filter(
    df=df_train,  # Required (DataFrame): training population.
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    min_variance=0.0,  # Optional (float): minimum variance (exclusive). Default=0.0.
)
print(result.selected_features)
```

## correlation_filter

[How correlation_filter works](correlation_filter.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import correlation_filter

result = correlation_filter(
    df=df_train,  # Required (DataFrame): training population.
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    threshold=0.9,  # Optional (float): selection threshold. Default=0.9.
    method="pearson",  # Optional (str): method. Default="pearson".
    max_features=256,  # Optional (int): maximum candidate count allowed for the correlation matrix. Default=256.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import correlation_filter

result = correlation_filter(
    df=df_train,  # Required (DataFrame): training population.
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    threshold=0.9,  # Optional (float): selection threshold. Default=0.9.
    method="pearson",  # Optional (str): method. Default="pearson".
)
print(result.selected_features)
```

## mutual_information

[How mutual_information works](mutual_information.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import mutual_information

result = mutual_information(
    df=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    threshold=None,  # Optional (float): selection threshold. Default=None.
    top_k=1,  # Optional (int): feature limit. Default=None.
    discrete_features=False,  # Optional (bool): discrete status for all predictors or one flag per predictor. Default=False.
    n_bins=10,  # Optional (int): n bins. Default=10.
    relative_error=0.001,  # Optional (float): quantile rank tolerance. Default=0.001.
    max_categories=1000,  # Optional (int): upper bound on levels per categorical predictor. Default=1000.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import mutual_information

result = mutual_information(
    df=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    threshold=None,  # Optional (float): selection threshold. Default=None.
    top_k=1,  # Optional (int): feature limit. Default=None.
    random_state=42,  # Optional (int): random seed. Default=42.
    discrete_features=False,  # Optional (bool): discrete status for all predictors or one flag per predictor. Default=False.
    n_neighbors=3,  # Optional (int): neighbors used for continuous MI estimation. Default=3.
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
    df=counts,  # Required (DataFrame): input rows.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    max_p_value=0.05,  # Optional (float): inclusive p-value cutoff. Default=0.05.
    top_k=None,  # Optional (int): feature limit. Default=None.
    max_categories=1000,  # Optional (int): upper bound on levels per categorical predictor. Default=1000.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import chi_square

counts = df_counts
result = chi_square(
    df=counts,  # Required (DataFrame): input rows.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    max_p_value=0.05,  # Optional (float): inclusive p-value cutoff. Default=0.05.
    top_k=None,  # Optional (int): feature limit. Default=None.
)
print(result.selected_features)
```

## anova

[How anova works](anova.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import anova

result = anova(
    df=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    max_p_value=0.05,  # Optional (float): inclusive p-value cutoff. Default=0.05.
    top_k=None,  # Optional (int): feature limit. Default=None.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import anova

result = anova(
    df=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    max_p_value=0.05,  # Optional (float): inclusive p-value cutoff. Default=0.05.
    top_k=None,  # Optional (int): feature limit. Default=None.
)
print(result.selected_features)
```

## information_value

[How information_value works](information_value.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import information_value

result = information_value(
    df=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    n_bins=10,  # Optional (int): n bins. Default=10.
    min_iv=0.02,  # Optional (float): minimum information value for retention. Default=None.
    smoothing=0.5,  # Optional (float): positive pseudocount per bin. Default=0.5.
    binning="quantile",  # Optional (str): binning. Default="quantile".
    relative_error=0.001,  # Optional (float): quantile rank tolerance. Default=0.001.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import information_value

result = information_value(
    df=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    n_bins=10,  # Optional (int): n bins. Default=10.
    min_iv=0.02,  # Optional (float): minimum information value for retention. Default=None.
    smoothing=0.5,  # Optional (float): positive pseudocount per bin. Default=0.5.
    binning="quantile",  # Optional (str): binning. Default="quantile".
)
print(result.selected_features)
```

## feature_importance_selection

[How feature_importance_selection works](feature_importance_selection.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import feature_importance_selection

result = feature_importance_selection(
    df_train=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    df_oot=None,  # Optional (DataFrame): held-out evaluation. Default=None.
    df_scoring=None,  # Optional (DataFrame): rows to score. Default=None.
    run_name="feature_selection",  # Optional (str): training run identifier. Default="feature_selection".
    n_tiles=10,  # Optional (int): number of score groups. Default=10.
    model="decision_tree",  # Optional (str): classifier. Default="random_forest".
    model_params=None,  # Optional (dict): estimator hyperparameters. Default=None.
    threshold=None,  # Optional (float): selection threshold. Default=None.
    top_k=1,  # Optional (int): feature limit. Default=None.
    random_state=42,  # Optional (int): random seed. Default=42.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import feature_importance_selection

result = feature_importance_selection(
    df_train=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    df_oot=None,  # Optional (DataFrame): held-out evaluation. Default=None.
    df_scoring=None,  # Optional (DataFrame): rows to score. Default=None.
    run_name="feature_selection",  # Optional (str): training run identifier. Default="feature_selection".
    model="decision_tree",  # Optional (str): classifier. Default="random_forest".
    model_params=None,  # Optional (dict): estimator hyperparameters. Default=None.
    threshold=None,  # Optional (float): selection threshold. Default=None.
    top_k=1,  # Optional (int): feature limit. Default=None.
    random_state=42,  # Optional (int): random seed. Default=42.
)
print(result.selected_features)
```

## l1_selection

[How l1_selection works](l1_selection.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import l1_selection

result = l1_selection(
    df_train=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    df_oot=None,  # Optional (DataFrame): held-out evaluation. Default=None.
    df_scoring=None,  # Optional (DataFrame): rows to score. Default=None.
    run_name="feature_selection",  # Optional (str): training run identifier. Default="feature_selection".
    n_tiles=10,  # Optional (int): number of score groups. Default=10.
    reg_param=0.1,  # Optional (float): l1 regularization strength. Default=0.1.
    coefficient_tolerance=1e-08,  # Optional (float): strict cutoff on absolute fitted coefficient. Default=1e-08.
    max_iter=100,  # Optional (int): iteration limit. Default=100.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import l1_selection

result = l1_selection(
    df_train=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    df_oot=None,  # Optional (DataFrame): held-out evaluation. Default=None.
    df_scoring=None,  # Optional (DataFrame): rows to score. Default=None.
    run_name="feature_selection",  # Optional (str): training run identifier. Default="feature_selection".
    C=1.0,  # Optional (float): positive inverse regularization strength. Default=1.0.
    coefficient_tolerance=1e-08,  # Optional (float): strict cutoff on absolute fitted coefficient. Default=1e-08.
    random_state=42,  # Optional (int): random seed. Default=42.
    max_iter=1000,  # Optional (int): iteration limit. Default=1000.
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
    df_train=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    model="decision_tree",  # Optional (str): classifier. Default="random_forest".
).model
result = permutation_importance_selection(
    model=model,  # Required (estimator): fitted estimator.
    df=df_validation,  # Required (DataFrame): validation population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    scoring="roc_auc",  # Optional (str): ranking metric. Default="roc_auc".
    n_repeats=5,  # Optional (int): permutations per predictor. Default=5.
    random_state=42,  # Optional (int): random seed. Default=42.
    threshold=None,  # Optional (float): selection threshold. Default=None.
    top_k=1,  # Optional (int): feature limit. Default=None.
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
    df_train=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    model="decision_tree",  # Optional (str): classifier. Default="random_forest".
).model
result = permutation_importance_selection(
    model=model,  # Required (estimator): fitted estimator.
    df=df_validation,  # Required (DataFrame): validation population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    scoring="roc_auc",  # Optional (str): ranking metric. Default="roc_auc".
    n_repeats=5,  # Optional (int): permutations per predictor. Default=5.
    random_state=42,  # Optional (int): random seed. Default=42.
    threshold=None,  # Optional (float): selection threshold. Default=None.
    top_k=1,  # Optional (int): feature limit. Default=None.
    n_jobs=None,  # Optional (int): parallel workers. Default=None.
)
print(result.selected_features)
```

## rfe

[How rfe works](rfe.md#how-it-works). Both examples write iteration reports under `feature_selection_runs/`.

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import rfe

result = rfe(
    run_name="example",  # Required (str): training run identifier.
    target_col="target",  # Required (str): binary target column (0/1).
    df_train=df_train,  # Required (DataFrame): training population.
    df_oot=df_validation,  # Required (DataFrame): development validation rows.
    feature_cols=candidate_feature_cols,  # Optional (list[str]): candidate predictors. Default=None.
    model="logistic_regression",  # Optional (str): classifier. Default="logistic_regression".
    step=1,  # Optional (int): predictors removed per round. Default=1.
    n_feat_final=1,  # Optional (int): predictors to retain. Default=1.
    model_params=None,  # Optional (dict): estimator hyperparameters. Default=None.
    output_dir="feature_selection_runs",  # Optional (str): artifact directory. Default="feature_selection_runs".
    df_scoring=None,  # Optional (DataFrame): rows to score. Default=None.
    mlflow_logging=False,  # Optional (bool): legacy MLflow logging switch. Default=False.
    signature=False,  # Optional (bool): infer an MLflow model signature. Default=False.
    n_tiles=10,  # Optional (int): number of score groups. Default=10.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import rfe

result = rfe(
    run_name="example",  # Required (str): training run identifier.
    target_col="target",  # Required (str): binary target column (0/1).
    df_train=df_train,  # Required (DataFrame): training population.
    df_oot=df_validation,  # Required (DataFrame): development validation rows.
    feature_cols=candidate_feature_cols,  # Optional (list[str]): candidate predictors. Default=None.
    model="logistic_regression",  # Optional (str): classifier. Default="logistic_regression".
    step=1,  # Optional (int): predictors removed per round. Default=1.
    n_feat_final=1,  # Optional (int): predictors to retain. Default=1.
    model_params=None,  # Optional (dict): estimator hyperparameters. Default=None.
    output_dir="feature_selection_runs",  # Optional (str): artifact directory. Default="feature_selection_runs".
    df_scoring=None,  # Optional (DataFrame): rows to score. Default=None.
    mlflow_logging=False,  # Optional (bool): legacy MLflow logging switch. Default=False.
    signature=False,  # Optional (bool): infer an MLflow model signature. Default=False.
)
print(result.selected_features)
```

## rfecv

[How rfecv works](rfecv.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import rfecv

result = rfecv(
    df=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    model="logistic_regression",  # Optional (str): classifier. Default="logistic_regression".
    model_params=None,  # Optional (dict): estimator hyperparameters. Default=None.
    scoring="roc_auc",  # Optional (str): ranking metric. Default="roc_auc".
    cv=3,  # Optional (int): cross-validation folds. Default=5.
    fold_col="fold",  # Optional (str): existing Spark integer fold assignment from zero through cv minus one. Default=None.
    step=1,  # Optional (int): predictors removed per round. Default=1.
    min_features_to_select=1,  # Optional (int): smallest subset evaluated. Default=1.
    random_state=42,  # Optional (int): random seed. Default=42.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import rfecv

result = rfecv(
    df_train=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    df_oot=None,  # Optional (DataFrame): held-out evaluation. Default=None.
    df_scoring=None,  # Optional (DataFrame): rows to score. Default=None.
    run_name="feature_selection",  # Optional (str): training run identifier. Default="feature_selection".
    model="logistic_regression",  # Optional (str): classifier. Default="logistic_regression".
    model_params=None,  # Optional (dict): estimator hyperparameters. Default=None.
    scoring="roc_auc",  # Optional (str): ranking metric. Default="roc_auc".
    cv=3,  # Optional (int): cross-validation folds. Default=5.
    step=1,  # Optional (int): predictors removed per round. Default=1.
    min_features_to_select=1,  # Optional (int): smallest subset evaluated. Default=1.
    n_jobs=None,  # Optional (int): parallel workers. Default=None.
    random_state=42,  # Optional (int): random seed. Default=42.
)
print(result.selected_features)
```

## sequential_selection

[How sequential_selection works](sequential_selection.md#how-it-works).

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import sequential_selection

result = sequential_selection(
    df=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    model="logistic_regression",  # Optional (str): classifier. Default="logistic_regression".
    model_params=None,  # Optional (dict): estimator hyperparameters. Default=None.
    direction="forward",  # Optional (str): feature search direction. Default="forward".
    n_features_to_select=1,  # Optional (int): requested subset size. Default=1.
    scoring="roc_auc",  # Optional (str): ranking metric. Default="roc_auc".
    cv=3,  # Optional (int): cross-validation folds. Default=5.
    fold_col="fold",  # Optional (str): existing Spark integer fold assignment from zero through cv minus one. Default=None.
    random_state=42,  # Optional (int): random seed. Default=42.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import sequential_selection

result = sequential_selection(
    df_train=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    df_oot=None,  # Optional (DataFrame): held-out evaluation. Default=None.
    df_scoring=None,  # Optional (DataFrame): rows to score. Default=None.
    run_name="feature_selection",  # Optional (str): training run identifier. Default="feature_selection".
    model="logistic_regression",  # Optional (str): classifier. Default="logistic_regression".
    model_params=None,  # Optional (dict): estimator hyperparameters. Default=None.
    direction="forward",  # Optional (str): feature search direction. Default="forward".
    n_features_to_select=1,  # Optional (int): requested subset size. Default=1.
    scoring="roc_auc",  # Optional (str): ranking metric. Default="roc_auc".
    cv=3,  # Optional (int): cross-validation folds. Default=5.
    n_jobs=None,  # Optional (int): parallel workers. Default=None.
    random_state=42,  # Optional (int): random seed. Default=42.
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
    df=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    method="feature_importance",  # Optional (str): method. Default="feature_importance".
    n_iterations=20,  # Optional (int): bootstrap iterations per group. Default=20.
    sample_fraction=0.8,  # Optional (float): fraction of rows sampled per fit. Default=0.8.
    min_frequency=0.8,  # Optional (float): minimum fraction of fits selecting the predictor. Default=0.8.
    random_state=42,  # Optional (int): random seed. Default=42.
    group_by=[
        "fold"
    ],  # Optional (list[str]): grouping column name or ordered list of keys. Default=None.
    selector_kwargs={
        "top_k": 1
    },  # Optional (dict): parameter dictionary passed to the base selector. Default=None.
    max_groups=100,  # Optional (int): cap on distinct groups considered. Default=100.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import stability_selection

result = stability_selection(
    df_train=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    df_oot=None,  # Optional (DataFrame): held-out evaluation. Default=None.
    df_scoring=None,  # Optional (DataFrame): rows to score. Default=None.
    run_name="feature_selection",  # Optional (str): training run identifier. Default="feature_selection".
    method="feature_importance",  # Optional (str): method. Default="feature_importance".
    n_iterations=20,  # Optional (int): bootstrap iterations per group. Default=20.
    sample_fraction=0.8,  # Optional (float): fraction of rows sampled per fit. Default=0.8.
    min_frequency=0.8,  # Optional (float): minimum fraction of fits selecting the predictor. Default=0.8.
    random_state=42,  # Optional (int): random seed. Default=42.
    group_by=[
        "reference_date"
    ],  # Optional (list[str]): grouping column name or ordered list of keys. Default=None.
    selector_kwargs={
        "top_k": 1
    },  # Optional (dict): parameter dictionary passed to the base selector. Default=None.
)
print(result.selected_features)
```

## boruta

[How boruta works](boruta.md#what-a-shadow-feature-is). Install the `boruta` extra for the pandas example.

**PySpark**

```python
from brainmodelkit.feature_selection.pyspark import boruta

result = boruta(
    df=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    model="random_forest",  # Optional (str): classifier. Default="random_forest".
    model_params=None,  # Optional (dict): estimator hyperparameters. Default=None.
    n_estimators=100,  # Optional (int): number of trees or supported automatic tree-count setting. Default=100.
    max_iter=30,  # Optional (int): iteration limit. Default=100.
    perc=100,  # Optional (int): percentile of shadow importances used as the threshold. Default=100.
    alpha=0.05,  # Optional (float): significance level for shadow-feature comparisons. Default=0.05.
    two_step=True,  # Optional (bool): apply two-stage multiple-testing correction. Default=True.
    random_state=42,  # Optional (int): random seed. Default=42.
)
print(result.selected_features)
```

**pandas**

```python
from brainmodelkit.feature_selection.pandas import boruta

result = boruta(
    df_train=df_train,  # Required (DataFrame): training population.
    target_col="target",  # Required (str): binary target column (0/1).
    feature_cols=candidate_feature_cols,  # Required (list[str]): candidate predictors.
    df_oot=None,  # Optional (DataFrame): held-out evaluation. Default=None.
    df_scoring=None,  # Optional (DataFrame): rows to score. Default=None.
    run_name="feature_selection",  # Optional (str): training run identifier. Default="feature_selection".
    model="random_forest",  # Optional (str): classifier. Default="random_forest".
    model_params=None,  # Optional (dict): estimator hyperparameters. Default=None.
    n_estimators="auto",  # Optional (str): number of trees or supported automatic tree-count setting. Default="auto".
    max_iter=30,  # Optional (int): iteration limit. Default=100.
    perc=100,  # Optional (int): percentile of shadow importances used as the threshold. Default=100.
    alpha=0.05,  # Optional (float): significance level for shadow-feature comparisons. Default=0.05.
    random_state=42,  # Optional (int): random seed. Default=42.
)
print(result.selected_features)
```
