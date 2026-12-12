# Changelog

All notable changes to BrainModelKit will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and version numbers use [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
The project is experimental and pre-1.0; public APIs remain unstable.

## [Unreleased]

### Breaking changes

The pandas and PySpark training and optimization APIs now require the spellings `df_train` and `df_oot` for keyword calls. Replace `train_df` and `oot_df` in calls and unpacked dictionaries. For pandas `ks` and Spark `ks_ntile`, change the generic input keyword `dataframe=` to `df=`. See the [migration notes](docs/training.md#migration-and-compatibility).

Both temporal backends now use `df_customers` in `simulate_bureau_history` and `df_spine` and `df_history` in `temporal_features`. Replace the former keywords `customers`, `spine`, and `history` respectively. In either backend's `ModelExplainer` constructor and in `save_workflow`, replace the sample-frame keyword `background` with `df_reference`. For pandas `PredictionPipeline.predict`, replace `frame` with `df`. For direct construction of Spark `ExplanationResult`, replace `frame=` with `df_explanations=`. Serialized artifact fields retain their existing names.

- RFE accepts `save_model_to="none"` on Spark and pandas to keep the fitted model in memory while writing the selection history.

### Added

- Stability Selection (VDI / Feature PSI) via `distribution_stability` in pandas and PySpark, with reference-fitted bins and optional OOT group diagnostics. Stability Selection (Bootstrap) retains its existing API.

### Fixed

- RFECV and sequential selection honor the requested scorer and reuse validated
  folds. Spark supports PR area and rejects invalid fold IDs before casting.
  Pandas supports sklearn splitters, explicit splits, callable scorers, and
  joblib fold parallelism. Invalid binary ranking folds fail before fitting.
- Pandas sequential selection fits in published feature order and requires a
  positive integer count smaller than the candidate count. Boruta checks
  `0 < alpha < 1` before calling BorutaPy.
- Pandas quantile IV preserves separation when tied quantiles coincide with
  endpoints, including binary predictors.

### Changed

- **Breaking:** removed `ref_col` from Spark and pandas `build_features`. Use
  existing `create_cols` expressions and select their names in `value_cols`.
  Automatic reference-ratio and ratio-specific percentage-point features were
  removed; ordinary temporal features and own-history comparisons are preserved.
- Added `brainmodelkit.pyspark.validate_external_dataframe` for provider key
  coverage, score missingness, monthly volume, frozen baseline decile stability,
  and fixed-bin density. Returns metrics, tables, thresholds, optional figures
  and data-quality warnings without collecting raw Spark rows.

- **Compatibility:** `build_features` generated names now use single underscores,
  e.g. `used_balance_over_credit_limit_standardized_deviation_6_months`.
  Update downstream feature lists/models; input and explicit custom names are
  unchanged. Legacy `temporal_features`/`build_autoregressive_features` names stay
  unchanged. Normalized output collisions raise `ValueError`.
- Both Spark and pandas support validated `create_cols` arithmetic trees and
  `nullable=False` observation-level zero replacement. Defaults preserve temporal
  values and missing-history semantics. Composite key lists are recommended;
  legacy string keys remain accepted.

- `build_features` now returns numeric lookup latency (`_date_diff_days`) instead
  of lookup dates, measured against the spine reference date for current and lag
  values. Legacy APIs retain their original date outputs.

- Added generic `build_features` to Spark and pandas with explicit keys and value
  columns. Deprecated `build_autoregressive_features` while preserving its defaults
  and results. Pandas now sorts history once and uses binary-search boundaries.

- The base install has no runtime dependencies. Execution backends, MLflow,
  Optuna, Boruta, and optional persistence formats are selected through extras.
  The Pandas extra includes native LightGBM; the PySpark and dataframes extras
  include SparkLightGBM (`>=0.9.2,<0.10`). The full extra includes both Spark
  LightGBM backends but excludes Boruta, skops, and ONNX.

- Spark LightGBM now reports a clear setup error when the Python SynapseML
  wrapper is installed without its matching JVM package. SparkLightGBM is the
  default backend; SynapseML requires explicit selection and its own extra.
  Matching SynapseML JVM artifacts must be attached before session creation.

- Training ignores persistence options that do not apply to the selected
  destination. Folder formats/paths are unused for MLflow and none; signatures
  are unused outside MLflow. Conflicting destination aliases remain errors.
- Expanded README training modes, parameter reference and Windows Hadoop setup.
- Spark training preflights local Windows folder persistence when applicable.
  MLflow delegates staging to its configured filesystem without a local winutils
  preflight; actual Hadoop failures include recovery instructions. `none` performs
  no persistence validation or writes. The Spark quickstart explicitly selects
  `none`; the API default remains folder (Spark native pipeline / pandas pickle).

- Release validation now installs Optuna, MLflow, and Boruta explicitly, rejects
  skipped tests, pins Python/PySpark CI pairs with Java 17, and checks fresh wheel
  installs through training, evaluation, save/reload, and prediction comparison.
  Publishing waits for the shared validation workflow on the resolved release
  commit and uses its validated distributions without rebuilding.
- Documented experimental status, unverified environments, and Spark scaling
  limits; the CI matrix is a validation target, not a cluster performance claim.

- Cube-only performance improvements: Spark computes grouped AUC and n-tile
  tables with partitioned windows, avoids group-key collection, and validates
  once per call. Pandas reuses grouping across scores and avoids metric merges.

- Cube functions use `group_columns`, `score_columns`, and `target_column`
  keywords in place of `grupos`, `scores`, and `target`; positional order is
  unchanged. Grouping is optional, and README cube examples start with Spark.

- Restored `auc_gini` as the primary name; `roc_auc_gini` remains an alias.
- README Spark examples explicitly show the default `n_tiles=10`.

## [0.2.1] - 2026-09-18

### Added

- SynapseML 1.1.3 integration for Spark LightGBM. In the current source, its
  wrapper is selected by `synapseml` or `full`; `pyspark` and `dataframes` select
  SparkLightGBM instead. JVM setup remains separate.

- Complete Spark feature-selection namespace: binned mutual information, ANOVA,
  permutation importance, fold-local RFECV, forward/backward sequential selection,
  Poisson-bootstrap stability, and native forest Boruta with corrected hit tests.
- Per-method algorithm/parameter guides, Boruta inference documentation, complete
  README quickstarts, and a standalone selector example runner for both backends.
- Spark extra now includes SciPy for scalar F/binomial probability calculations;
  distributed datasets are not converted to Pandas or passed to sklearn.

- Pandas and Spark `cube_analysis.calculate_ntile` functions for risk tables
  within every grouping subset and score.

- `cube_analysis.pandas` and `cube_analysis.pyspark` with `calculate_metrics` for
  all grouping subsets and multiple scores, five-decimal metrics, and `General` rollups.

- Pandas and Spark `risk_table` with score ranges, volume, event counts, and rates.

- Pandas and Spark `curve_roc` DataFrames with README plotting examples.

- Spark `roc_auc_gini` metrics with configurable score tiles and optional grouping.
- Pandas `roc_auc_gini` metrics with default column names and optional grouping.
- Scikit-learn dependency in the Pandas, dataframes, and development extras.

## [0.2.0] - 2026-09-07

### Changed

- KS functions default to `score` and `target` columns with no grouping.
- Existing positional calls remain supported; missing inputs raise clear errors.
- Documented minimal calls and a complete Pandas example.

### Added

- Synthetic PySpark credit data generation with configurable model features.
- Exact point-by-point KS metrics for Pandas.
- Native PySpark KS metrics based on configurable score tiles.
- Automated packaging, test, and publishing workflows.

## [0.1.0] - 2026-09-05

### Added

- Initial project structure and optional PySpark and pandas integrations.

[Unreleased]: https://github.com/Celso-RQ-Valle/BrainModelKit/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/Celso-RQ-Valle/BrainModelKit/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Celso-RQ-Valle/BrainModelKit/releases/tag/v0.1.0
