# Public parameters and return values

Choose the backend module that matches your DataFrame. An explicit Python default can still require a value at runtime, for example when a model artifact does not record its feature order. The linked guides explain input schemas, preprocessing, algorithms and backend restrictions.

For model fitting and selection, see the [training parameters](training.md#training-parameter-reference), [optimization parameters](optimization.md#parameters), and [selector contracts and examples](feature_selection/examples.md).

## Simulation and temporal features

[Examples, schemas and behavior](temporal.md)

### simulate_credit_data

Imports: `brainmodelkit.pyspark`.

Tuple of a Spark DataFrame and an ordered list of generated numeric predictor names. The label is default_flag.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `spark_session` | SparkSession or None | No | `None` | Existing Spark session. Omission obtains or creates a local session. | `None` |
| `row_count` | int | No | `10000` | Number of synthetic credit records, at least one. | `10000` |
| `feature_count` | int | No | `20` | Number of numeric predictors to generate, at least one. | `20` |
| `max_days` | int | No | `30` | Maximum reference-date offset in days, at least one. | `30` |
| `seed` | int | No | `42` | Seed for the randomized operation. | `42` |
| `informative_fraction` | float | No | `0.16666666666666666` | Fraction of synthetic predictors assigned signal, from zero to one inclusive. | `0.16666666666666666` |
| `signal_strength` | float | No | `0.75` | Positive strength of the simulated association with the binary target. | `0.75` |

### simulate_bureau_history

Imports: `brainmodelkit.pandas`, `brainmodelkit.pyspark`.

Backend DataFrame with entity keys, observation date, and simulated score. Entities and periods may be missing by design.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df_customers` | backend DataFrame | Yes | No default | Customer population containing the named non-null entity keys. Duplicate keys are deduplicated. | `df_customers` |
| `entity_cols` | str or Sequence[str] | Yes | No default | Entity key or ordered composite key. | `["account_id"]` |
| `initial_date` | str or date | Yes | No default | Inclusive beginning of the simulated history. | `"2025-01-01"` |
| `final_date` | str or date | Yes | No default | Inclusive end of the simulated history. | `"2025-12-31"` |
| `frequency` | str | No | `'monthly'` | Observation schedule: daily, weekly or monthly. | `'monthly'` |
| `seed` | int | No | `42` | Seed for the randomized operation. | `42` |
| `late_entry_fraction` | float | No | `0.1` | Fraction of entities whose history starts late. | `0.1` |
| `missing_customer_fraction` | float | No | `0.1` | Fraction of entities omitted from the history. | `0.1` |
| `missing_period_probability` | float | No | `0.15` | Probability an eligible observation period is omitted. | `0.15` |
| `score_min` | float | No | `0` | Lower endpoint of the score scale. | `0` |
| `score_max` | float | No | `1000` | Upper endpoint of the score scale. | `1000` |
| `persistence` | float | No | `0.85` | Autoregressive persistence of the simulated score. | `0.85` |
| `noise_std` | float | No | `25` | Standard deviation of the simulated innovation. | `25` |
| `observation_col` | str | No | `'observation_date'` | Historical observation date column. | `'observation_date'` |
| `score_col` | str | No | `'bureau_score'` | Numeric score column name. | `"score"` |

### build_features

Imports: `brainmodelkit.pandas`, `brainmodelkit.pyspark`.

Backend DataFrame containing the spine columns plus as-of measurements, lags, and window summaries. Inspect the added columns before selecting predictors.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df_base` | backend DataFrame | Yes | No default | Historical measurements with entity keys and observation date. | `df_base` |
| `df_spine` | backend DataFrame | Yes | No default | One row per scoring observation with entity keys and reference date. | `df_spine` |
| `key_cols` | str or Sequence[str] | Yes | No default | Identifier columns. Preserve names and compatible types across frames. | `["account_id"]` |
| `date_col` | str | No | `'observation_date'` | Name of the date column in the input frame. | `"observation_date"` |
| `reference_date_col` | str | No | `'dt_ref'` | Reference date column on the spine. | `'dt_ref'` |
| `value_cols` | str or Sequence[str] | Yes | No default | Numeric measurement names, including any requested computed columns. | `["balance"]` |
| `period_unit` | str | No | `'months'` | Calendar unit for windows and lags: days, weeks or months. | `'months'` |
| `windows` | Sequence[int] | No | `(3, 6, 9)` | Distinct positive integer lookback lengths in the configured period unit. | `(3, 6, 9)` |
| `lags` | Sequence[int] | No | `(1, 2, 8)` | Distinct positive integer offsets at which to look up earlier observations. | `(1, 2, 8)` |
| `aggregations` | Sequence[str] | No | `('mean', 'median', 'max', 'min', 'std', 'sum', 'count')` | Window summaries: mean, median, max, min, std, sum or count. | `('mean', 'median', 'max', 'min', 'std', 'sum', 'count')` |
| `max_staleness_days` | int or None | No | `None` | Nonnegative maximum age in days for an as-of lookup. None imposes no age limit. | `None` |
| `relative_historico` | bool | No | `False` | Include derived differences, ratios and other relationship features. | `False` |
| `create_cols` | dict or None | No | `None` | Map a new measurement name to a row-level arithmetic expression over source columns. | `None` |
| `nullable` | bool | No | `True` | True preserves missing measurements. False zero-fills numeric calculation inputs and null arithmetic results. Absent periods stay absent. | `True` |

### temporal_features

Imports: `brainmodelkit.pandas`, `brainmodelkit.pyspark`.

Backend DataFrame containing the spine and derived history features.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df_spine` | backend DataFrame | Yes | No default | One row per scoring observation with entity keys and reference date. | `df_spine` |
| `df_history` | backend DataFrame | Yes | No default | Dated observations with the same entity keys and numeric measurement columns. | `df_history` |
| `entity_cols` | str or Sequence[str] | Yes | No default | Entity key or ordered composite key. | `["account_id"]` |
| `score_cols` | str or Sequence[str] | Yes | No default | Historical numeric score column names. | `["bureau_score"]` |
| `reference_col` | str | No | `'dt_ref'` | Spine column defining the as-of date. | `'dt_ref'` |
| `observation_col` | str | No | `'observation_date'` | Historical observation date column. | `'observation_date'` |
| `unit` | str | No | `'months'` | Calendar unit for windows and lags: days, weeks or months. | `'months'` |
| `windows` | Sequence[int] | No | `(3, 6, 9)` | Distinct positive integer lookback lengths in the configured period unit. | `(3, 6, 9)` |
| `lags` | Sequence[int] | No | `(1, 2, 8)` | Distinct positive integer offsets at which to look up earlier observations. | `(1, 2, 8)` |
| `aggregations` | Sequence[str] | No | `('mean', 'median', 'max', 'min', 'std', 'sum', 'count')` | Window summaries: mean, median, max, min, std, sum or count. | `('mean', 'median', 'max', 'min', 'std', 'sum', 'count')` |
| `max_staleness_days` | int or None | No | `None` | Nonnegative maximum age in days for an as-of lookup. None imposes no age limit. | `None` |

### build_autoregressive_features

Imports: `brainmodelkit.pandas`, `brainmodelkit.pyspark`.

Backend DataFrame enriched with temporal features using legacy column defaults.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df_base` | backend DataFrame | Yes | No default | Historical measurements with entity keys and observation date. | `df_base` |
| `df_spine` | backend DataFrame | Yes | No default | One row per scoring observation with entity keys and reference date. | `df_spine` |
| `key_cols` | str or Sequence[str] | No | `('cnpj',)` | Identifier columns. Preserve names and compatible types across frames. | `["account_id"]` |
| `date_col` | str | No | `'bureau_date'` | Name of the date column in the input frame. | `"observation_date"` |
| `reference_date_col` | str | No | `'dt_ref'` | Reference date column on the spine. | `'dt_ref'` |
| `value_cols` | str or Sequence[str] | No | `('score',)` | Numeric measurement names, including any requested computed columns. | `["balance"]` |
| `period_unit` | str | No | `'months'` | Calendar unit for windows and lags: days, weeks or months. | `'months'` |
| `windows` | Sequence[int] | No | `(3, 6, 9)` | Distinct positive integer lookback lengths in the configured period unit. | `(3, 6, 9)` |
| `lags` | Sequence[int] | No | `(1, 2, 8)` | Distinct positive integer offsets at which to look up earlier observations. | `(1, 2, 8)` |
| `aggregations` | Sequence[str] | No | `('mean', 'median', 'max', 'min', 'std', 'sum', 'count')` | Window summaries: mean, median, max, min, std, sum or count. | `('mean', 'median', 'max', 'min', 'std', 'sum', 'count')` |
| `max_staleness_days` | int or None | No | `None` | Nonnegative maximum age in days for an as-of lookup. None imposes no age limit. | `None` |

## Validation folds

[Examples, schemas and behavior](model_selection.md)

### cross_validate

Imports: `brainmodelkit.model_selection.pandas`, `brainmodelkit.model_selection.pyspark`.

CrossValidationResult with `fold_metrics` (fold ID and uppercase metric names), `summary` (metric, mean, std, min and max), and `models` (a list when requested, otherwise None). The two metric outputs are pandas DataFrames or Spark-side Python record lists.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df` | backend DataFrame | Yes | No default | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `target_col` | str | Yes | No default | Label column. Binary modeling and diagnostic examples use 0 and 1. | `"target"` |
| `feature_cols` | Sequence[str] | Yes | No default | Unique ordered predictor names excluding target_col. | `["income", "debt"]` |
| `model` | Any | Yes | No default | Algorithm name or compatible estimator to fit. | `"logistic_regression"` |
| `model_params` | dict or None | No | `None` | Concrete estimator hyperparameters in native backend spelling. | `{"max_iter": 100}` |
| `cv` | int | No | `5` | Number of folds; at least two. Ensure each required class occurs in each split. | `5` |
| `strategy` | str | No | `'stratified'` | Use `stratified`, `kfold`, `group` (requires group_col), or `time_series` (requires date_col, aliases `time` and `ordered`). | `'stratified'` |
| `group_col` | str or None | No | `None` | Group identifier used to keep related rows in one fold. | `None` |
| `date_col` | str or None | No | `None` | Name of the date column in the input frame. | `"observation_date"` |
| `metrics` | Sequence[str] | No | `('ks', 'auc', 'gini')` | One or more of `ks`, `auc`, and `gini`. Spark also accepts `average_precision`. | `('ks', 'auc', 'gini')` |
| `return_train_metrics` | bool | No | `False` | Evaluate the fitting population as well as the held-out fold. | `False` |
| `random_state` (pyspark) | int | No | `42` | Seed for reproducible sampling or fold assignment where supported. | `42` |
| `random_state` (pandas) | int or None | No | `42` | Seed for reproducible sampling or fold assignment where supported. | `42` |
| `return_models` | bool | No | `False` | Include the fitted model for each fold. | `False` |
| `fold_col` (pyspark) | str or None | No | `None` | Existing Spark integer fold assignment from zero through cv minus one. | `None` |
| `n_tiles` (pyspark) | int | No | `10` | Number of score buckets used for ranking or approximation. | `10` |
| `lgbm_backend` (pyspark) | str | No | `'default'` | Spark LightGBM implementation: default or synapseml. | `'default'` |

## Metrics

[Examples, schemas and behavior](evaluation.md)

### ks

Imports: `brainmodelkit.metrics.pandas`.

DataFrame with KS and any grouping keys.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `score_column` | str | No | `'score'` | Numeric ranking score. Larger values represent greater event risk in these examples. | `'score'` |
| `df` | pd.DataFrame or None | Yes at runtime | `None` | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `group_columns` | str or Sequence[str] or None | No | `None` | Columns defining groups for separate reporting. | `None` |
| `target` | str | No | `'target'` | Column containing the binary 0/1 label. | `'target'` |

### ks_ntile

Imports: `brainmodelkit.metrics.pyspark`.

Spark DataFrame with approximate KS and any grouping keys.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `score_column` | str | No | `'score'` | Numeric ranking score. Larger values represent greater event risk in these examples. | `'score'` |
| `df` | DataFrame or None | Yes at runtime | `None` | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `group_columns` | str or Sequence[str] or None | No | `None` | Columns defining groups for separate reporting. | `None` |
| `target` | str | No | `'target'` | Column containing the binary 0/1 label. | `'target'` |
| `n_tiles` | int | No | `10` | Number of score buckets used for ranking or approximation. | `10` |

### calculate_ks

Imports: `brainmodelkit.metrics.pandas`.

Float KS separation statistic.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `y_true` | pd.Series | Yes | No default | Observed binary outcomes, aligned with predicted scores. | `df["target"]` |
| `y_pred` | pd.Series | Yes | No default | Numeric scores indexed like y_true. pandas aligns the Series by index and drops missing pairs. | `df["score"]` |

### auc_gini

Imports: `brainmodelkit.metrics.pandas`, `brainmodelkit.metrics.pyspark`.

Backend DataFrame with auc, gini and any grouping keys.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `score_column` | str | No | `'score'` | Numeric ranking score. Larger values represent greater event risk in these examples. | `'score'` |
| `df` (pyspark) | DataFrame or None | Yes at runtime | `None` | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `df` (pandas) | pd.DataFrame or None | Yes at runtime | `None` | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `group_by` | str or list[str] or None | No | `None` | Grouping key or keys. Null group keys are retained where supported. | `None` |
| `target_column` | str | No | `'target'` | Binary outcome column. | `'target'` |
| `n_tiles` (pyspark) | int | No | `10` | Number of score buckets used for ranking or approximation. | `10` |

### roc_auc_gini

Imports: `brainmodelkit.metrics.pandas`, `brainmodelkit.metrics.pyspark`.

Alias of auc_gini with the same result schema.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `score_column` | str | No | `'score'` | Numeric ranking score. Larger values represent greater event risk in these examples. | `'score'` |
| `df` (pyspark) | DataFrame or None | Yes at runtime | `None` | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `df` (pandas) | pd.DataFrame or None | Yes at runtime | `None` | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `group_by` | str or list[str] or None | No | `None` | Grouping key or keys. Null group keys are retained where supported. | `None` |
| `target_column` | str | No | `'target'` | Binary outcome column. | `'target'` |
| `n_tiles` (pyspark) | int | No | `10` | Number of score buckets used for ranking or approximation. | `10` |

### curve_roc

Imports: `brainmodelkit.metrics.pandas`, `brainmodelkit.metrics.pyspark`.

pandas returns exact ROC points with fpr, tpr and threshold in descending threshold order. Spark returns approximate points with tile, fpr and tpr. Sort by tile for plotting. Both return an empty frame for empty or single-class inputs.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `score_column` | str | No | `'score'` | Numeric ranking score. Larger values represent greater event risk in these examples. | `'score'` |
| `df` (pyspark) | DataFrame or None | Yes at runtime | `None` | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `df` (pandas) | pd.DataFrame or None | Yes at runtime | `None` | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `target_column` | str | No | `'target'` | Binary outcome column. | `'target'` |
| `n_tiles` (pyspark) | int | No | `10` | Number of score buckets used for ranking or approximation. | `10` |

### risk_table

Imports: `brainmodelkit.metrics.pandas`, `brainmodelkit.metrics.pyspark`.

Backend DataFrame with tile, score range, observation and class counts, and event rate.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `score_column` | str | No | `'score'` | Numeric ranking score. Larger values represent greater event risk in these examples. | `'score'` |
| `df` (pyspark) | DataFrame or None | Yes at runtime | `None` | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `df` (pandas) | pd.DataFrame or None | Yes at runtime | `None` | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `target_column` | str | No | `'target'` | Binary outcome column. | `'target'` |
| `n_tiles` | int | No | `10` | Number of score buckets used for ranking or approximation. | `10` |
| `ascending` | bool | No | `False` | Sort scores from low to high when assigning tiles. | `False` |

## Cube analysis

[Examples, schemas and behavior](evaluation.md)

### calculate_metrics

Imports: `brainmodelkit.cube_analysis.pandas`, `brainmodelkit.cube_analysis.pyspark`.

Backend DataFrame with grouping dimensions, KS, AUC, Gini and score identifier.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df` | backend DataFrame | Yes | No default | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `group_columns` | str or Sequence[str] or None | No | `None` | Columns defining groups for separate reporting. | `None` |
| `score_columns` | str or Sequence[str] | No | `('score',)` | Score columns to evaluate against the same label. | `('score',)` |
| `target_column` | str | No | `'target'` | Binary outcome column. | `'target'` |
| `n_tiles` (pyspark) | int | No | `10` | Number of score buckets used for ranking or approximation. | `10` |

### calculate_ntile

Imports: `brainmodelkit.cube_analysis.pandas`, `brainmodelkit.cube_analysis.pyspark`.

Backend DataFrame with grouping dimensions, score identifier and tile-level risk statistics.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df` | backend DataFrame | Yes | No default | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `group_columns` | str or Sequence[str] or None | No | `None` | Columns defining groups for separate reporting. | `None` |
| `score_columns` | str or Sequence[str] | No | `('score',)` | Score columns to evaluate against the same label. | `('score',)` |
| `target_column` | str | No | `'target'` | Binary outcome column. | `'target'` |
| `n_tiles` | int | No | `10` | Number of score buckets used for ranking or approximation. | `10` |
| `ascending` | bool | No | `False` | Sort scores from low to high when assigning tiles. | `False` |

## External provider checks

[Examples, schemas and behavior](external_validation.md)

### validate_external_dataframe

Imports: `brainmodelkit.pyspark`.

Report dictionary with matching, scores, dates, monthly_volume, baseline, cutoffs, band_definitions, monthly_bands, histogram, stability_status, warnings and figures.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df_sent` | backend DataFrame | Yes | No default | Submitted rows with the matching keys. | `df_sent` |
| `df_received` | backend DataFrame | Yes | No default | Returned rows with matching keys, cohort date and numeric score. | `df_received` |
| `key_cols` | list[str] | Yes | No default | Identifier columns. Preserve names and compatible types across frames. | `["account_id"]` |
| `date_col` | str | Yes | No default | Name of the date column in the input frame. | `"observation_date"` |
| `score_col` | str | Yes | No default | Numeric score column name. | `"score"` |
| `baseline` | str or None | No | `None` | Reference cohort as YYYYMM; omission chooses the earliest valid received month. | `"202605"` |

## Calibration

[Examples, schemas and behavior](probability-workflow.md)

### LogisticCalibrator

Imports: `brainmodelkit.calibration.pandas`, `brainmodelkit.calibration.pyspark`.

Configuration object. Supply coefficients or call fit on independent labeled calibration predictions.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `intercept` | float or None | No | `None` | Finite intercept. Supply both coefficients for manual calibration or omit both before fitting. | `None` |
| `slope` | float or None | No | `None` | Multiplier applied to the transformed input in the calibration equation. | `None` |
| `input_space` | str | No | `'logit'` | Input representation: logit, probability or raw. | `'logit'` |
| `input_probability` | str or None | No | `None` | Orientation of probability inputs: event or non_event. None selects event unless input_space is raw, which requires None. | `None` |
| `output_probability` | str | No | `'event'` | Orientation of the calibrated output: event or non_event. | `'event'` |
| `event_label` | Any | No | `1` | Class value treated as the event. | `1` |
| `epsilon` | float | No | `1e-12` | Probability clipping bound, strictly between 0 and 0.5. | `1e-12` |
| `invalid_policy` | str | No | `'raise'` | Policy for invalid values: raise or null. | `'raise'` |
| `mode` | str or None | No | `None` | One of manual, fitted or unfitted. Omission infers manual when coefficients are supplied and unfitted otherwise. | `None` |
| `diagnostics_` | dict | No | `{}` | Fit diagnostics recorded with the calibrator. | `{}` |
| `feature_order` | list[str] | No | `[]` | Ordered feature names recorded with this configuration. | `[]` |

### LogisticCalibrator.fit

Imports: `brainmodelkit.calibration.pandas`, `brainmodelkit.calibration.pyspark`.

The fitted LogisticCalibrator instance (fit updates and returns self). Inspect intercept, slope and diagnostics_. Use transform to apply it to other rows.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df` | backend DataFrame | Yes | No default | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `input_col` | str | No | `'score'` | Name of the score or probability column to transform. | `'score'` |
| `target_col` | str | No | `'target'` | Label column. Binary modeling and diagnostic examples use 0 and 1. | `"target"` |
| `weight_col` | str or None | No | `None` | Optional numeric observation-weight column. | `None` |
| `max_iter` | int | No | `1000` | Optimizer iteration limit. | `1000` |
| `tol` | float | No | `1e-08` | Optimization convergence tolerance. | `1e-08` |

### LogisticCalibrator.transform

Imports: `brainmodelkit.calibration.pandas`, `brainmodelkit.calibration.pyspark`.

Backend DataFrame retaining input columns and adding the configured output columns.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df` | backend DataFrame | Yes | No default | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `input_col` | str | No | `'score'` | Name of the score or probability column to transform. | `'score'` |
| `output_col` | str | No | `'calibrated_probability'` | Name for the transformed output. | `'calibrated_probability'` |
| `event_col` | str or None | No | `None` | Optional additional column for event probability. | `None` |
| `non_event_col` | str or None | No | `None` | Optional additional column for complementary probability. | `None` |
| `overwrite` | bool | No | `False` | Allow replacement of existing output columns. | `False` |

### LogisticCalibrator.predict_event

Imports: `brainmodelkit.calibration.pandas`.

NumPy array of calibrated event probabilities.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `values` | array-like | Yes | No default | One-dimensional input values. | `values` |

### calibration_diagnostics

Imports: `brainmodelkit.calibration.pandas`, `brainmodelkit.calibration.pyspark`.

Dictionary with brier_score, log_loss, count, omitted_count, event_label and the reliability table.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df` | backend DataFrame | Yes | No default | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `probability_col` | str | No | `'score'` | Probability column for this backend operation. | `'score'` |
| `target_col` | str | No | `'target'` | Label column. Binary modeling and diagnostic examples use 0 and 1. | `"target"` |
| `event_label` | class label | No | `1` | Class value treated as the event. | `1` |
| `input_probability` | str | No | `'event'` | Orientation of probability inputs: event or non_event. | `'event'` |
| `weight_col` | str or None | No | `None` | Optional numeric observation-weight column. | `None` |
| `n_bins` | int | No | `10` | Number of calibration reliability bins. | `10` |
| `epsilon` | float | No | `1e-12` | Probability clipping bound, strictly between 0 and 0.5. | `1e-12` |
| `invalid_policy` | str | No | `'raise'` | Policy for invalid values: raise or null. | `'raise'` |

### compare_calibration

Imports: `brainmodelkit.calibration.pandas`, `brainmodelkit.calibration.pyspark`.

Dictionary with before and after diagnostic reports.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df` | backend DataFrame | Yes | No default | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `before_col` | str | Yes | No default | Probability column before calibration. | `"score"` |
| `after_col` | str | Yes | No default | Probability column after calibration. | `"calibrated_probability"` |
| `target_col` | str | No | `'target'` | Label column. Binary modeling and diagnostic examples use 0 and 1. | `"target"` |
| `before_probability` | str | No | `'event'` | Event orientation of the original probability. | `'event'` |
| `after_probability` | str | No | `'event'` | Event orientation of the recalibrated probability. | `'event'` |
| `**kwargs` | keyword arguments | No | Empty | Additional diagnostic controls, supplied individually. | `n_bins=5` |

## Score alignment

[Examples, schemas and behavior](probability-workflow.md)

### ScoreAligner

Imports: `brainmodelkit.scoring.pandas`, `brainmodelkit.scoring.pyspark`.

Fixed score mapping; apply transform to a probability column.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `score_min` | float | No | `0.0` | Lower endpoint of the score scale. | `0.0` |
| `score_max` | float | No | `1000.0` | Upper endpoint of the score scale. | `1000.0` |
| `input_probability` | str | No | `'event'` | Orientation of probability inputs: event or non_event. | `'event'` |
| `higher_score_means` | str | No | `'lower_event_probability'` | Interpretation of high scores: lower_event_probability or higher_event_probability. | `'lower_event_probability'` |
| `decimals` | int or None | No | `None` | Number of decimal places, from 0 to 12 inclusive. None leaves scores unrounded. Both endpoints must be representable at the chosen precision. | `None` |
| `invalid_policy` | str | No | `'raise'` | Policy for invalid values: raise or null. | `'raise'` |
| `feature_order` | list[str] | No | `[]` | Ordered feature names recorded with this configuration. | `[]` |

### ScoreAligner.transform

Imports: `brainmodelkit.scoring.pandas`, `brainmodelkit.scoring.pyspark`.

Backend DataFrame retaining input columns and adding the configured output columns.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df` | backend DataFrame | Yes | No default | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `input_col` | str | No | `'score'` | Name of the score or probability column to transform. | `'score'` |
| `output_col` | str | No | `'business_score'` | Name for the transformed output. | `'business_score'` |
| `unrounded_col` | str or None | No | `None` | Name for the unrounded score when rounding is enabled. | `None` |
| `overwrite` | bool | No | `False` | Allow replacement of existing output columns. | `False` |

### ScoreAligner.inverse_transform

Imports: `brainmodelkit.scoring.pandas`, `brainmodelkit.scoring.pyspark`.

Backend DataFrame with the recovered probability column.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df` | backend DataFrame | Yes | No default | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `input_col` | str | No | `'business_score'` | Name of the score or probability column to transform. | `'business_score'` |
| `output_col` | str | No | `'event_probability'` | Name for the transformed output. | `'event_probability'` |
| `output_probability` | str | No | `'event'` | Orientation of the calibrated output: event or non_event. | `'event'` |
| `overwrite` | bool | No | `False` | Allow replacement of existing output columns. | `False` |

### ScoreAligner.score_event

Imports: `brainmodelkit.scoring.pandas`.

NumPy array of scores on the configured scale.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `probabilities` | array-like | Yes | No default | One-dimensional event probabilities in [0,1]. | `probabilities` |

## Prediction

[Examples, schemas and behavior](probability-workflow.md)

### PredictionPipeline

Imports: `brainmodelkit.prediction.pandas`, `brainmodelkit.prediction.pyspark`.

Workflow wrapping the resolved fitted model and any calibration and alignment steps.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `model` | fitted model, TrainingResult or ArtifactSpec | Yes | No default | Fitted predictor, training result, supported artifact or compatible prediction pipeline. For a pandas custom callable, supply model=None and explicit ordered features. | `fitted_model` |
| `feature_cols` | list[str] or None | No | `None` | Ordered predictor names. Supply them when the model or artifact does not record feature names. Explicit names must agree with recorded order. | `["income", "debt"]` |
| `event_label` | class label | No | `None` | Class value treated as the event. | `None` |
| `class_labels` (pandas) | sequence | No | `None` | Class labels in model output order. | `None` |
| `calibrator` (pyspark) | LogisticCalibrator | No | `None` | Optional fitted or manually specified LogisticCalibrator. | `None` |
| `calibrator` (pandas) | brainmodelkit.calibration.pandas.LogisticCalibrator or None | No | `None` | Optional fitted or manually specified LogisticCalibrator. | `None` |
| `score_aligner` (pyspark) | ScoreAligner | No | `None` | Optional ScoreAligner defining the fixed display scale. | `None` |
| `score_aligner` (pandas) | brainmodelkit.scoring.pandas.ScoreAligner or None | No | `None` | Optional ScoreAligner defining the fixed display scale. | `None` |
| `prediction_callable` (pandas) | callable | No | `None` | Callable supplying predictions on the ordered original inputs. | `None` |
| `probability_output` (pandas) | str | No | `None` | Name of the probability output for ONNX or the event-probability column returned by MLflow pyfunc. | `None` |
| `raw_callable` (pandas) | callable | No | `None` | Callable supplying a raw model output. | `None` |
| `probability_col` (pyspark) | str | No | `None` | Probability column for this backend operation. | `None` |

### PredictionPipeline.transform

Imports: `brainmodelkit.prediction.pandas`, `brainmodelkit.prediction.pyspark`.

Backend DataFrame containing input columns and event_probability. A calibrator adds calibrated_event_probability and calibrated_non_event_probability. A score aligner adds business_score and business_score_unrounded. Labels are unnecessary for scoring.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df` | backend DataFrame | Yes | No default | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `overwrite` | bool | No | `False` | Allow replacement of existing output columns. | `False` |

### PredictionPipeline.predict

Imports: `brainmodelkit.prediction.pandas`.

NumPy array for the requested prediction target, in input row order.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df` | backend DataFrame | Yes | No default | Rows for this operation, in the DataFrame type of the imported backend. | `df` |
| `target` | str | No | `'event_probability'` | Select raw, event_probability, calibrated_event_probability, calibrated_non_event_probability or business_score. The calibrated outputs require a calibrator and business_score requires a score aligner. | `'event_probability'` |

### PredictionPipeline.metadata

Imports: `brainmodelkit.prediction.pandas`.

Call `workflow.metadata()` on a constructed pandas prediction pipeline. It takes no arguments and returns a dictionary with model_class, feature_order, event_label, calibration and scoring. The last two entries hold the serialized component configuration or None when the component is absent.

## Explanations

[Examples, schemas and behavior](probability-workflow.md)

### ModelExplainer

Imports: `brainmodelkit.explainability.pandas`, `brainmodelkit.explainability.pyspark`.

Explainer configured with a fitted workflow and its reference population. Call explain on observations.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `model` | fitted model, TrainingResult or ArtifactSpec | Yes | No default | Fitted predictor, training result, supported artifact or compatible prediction pipeline. For a pandas custom callable, supply model=None and explicit ordered features. | `fitted_model` |
| `df_reference` | backend DataFrame | Yes | No default | Representative reference sample in original predictor coordinates. | `df_reference` |
| `feature_cols` | list[str] or None | No | `None` | Ordered predictor names. Supply them when the model or artifact does not record feature names. Explicit names must agree with recorded order. | `["income", "debt"]` |
| `target` (pandas) | str | No | `'raw'` | Select raw, event_probability, calibrated_event_probability, calibrated_non_event_probability or business_score. The calibrated outputs require a calibrator and business_score requires a score aligner. | `'raw'` |
| `method` (pandas) | str | No | `'optimized'` | Explanation algorithm: optimized or permutation. | `'optimized'` |
| `event_label` (pandas) | class label | No | `None` | Class value treated as the event. | `None` |
| `class_labels` (pandas) | sequence | No | `None` | Class labels in model output order. | `None` |
| `calibrator` (pandas) | LogisticCalibrator | No | `None` | Optional fitted or manually specified LogisticCalibrator. | `None` |
| `score_aligner` (pandas) | ScoreAligner | No | `None` | Optional ScoreAligner defining the fixed display scale. | `None` |
| `prediction_callable` (pandas) | callable | No | `None` | Callable supplying predictions on the ordered original inputs. | `None` |
| `probability_output` (pandas) | str | No | `None` | Name of the probability output for ONNX or the event-probability column returned by MLflow pyfunc. | `None` |
| `raw_callable` (pandas) | callable | No | `None` | Callable supplying a raw model output. | `None` |
| `key_cols` (pyspark) | list[str] | Yes | No default | Identifier columns. Preserve names and compatible types across frames. | `["account_id"]` |
| `key_cols` (pandas) | list[str] or None | No | `None` | Identifier columns. Preserve names and compatible types across frames. | `["account_id"]` |
| `max_background` | int | No | `100` | Maximum number of sampled reference rows. | `100` |
| `max_rows` | int | No | `1000` | Maximum number of rows permitted for the bounded operation. | `1000` |
| `max_evals` (pandas) | int | No | `501` | Evaluation budget for permutation explanations. | `501` |
| `seed` | int | No | `42` | Seed for the randomized operation. | `42` |
| `reference_id` (pandas) | str or None | No | `None` | Identifier recorded for the explanation reference dataset. | `None` |
| `feature_dictionary` (pandas) | dict or None | No | `None` | Predictor metadata keyed by original column name. | `None` |
| `atol` (pandas) | float | No | `1e-06` | Absolute tolerance for reconstruction of the predicted output. | `1e-06` |
| `rtol` (pandas) | float | No | `1e-06` | Relative tolerance for reconstruction of the predicted output. | `1e-06` |
| `execution` (pyspark) | str | No | `'distributed'` | Spark explanation mode: `distributed` or `local`. Local execution collects a bounded sample. | `'distributed'` |
| `**options` (pyspark) | keyword arguments | No | Empty | Pass individual pandas ModelExplainer keyword arguments directly, for example the evaluation budget. | `max_evals=501` |

### ModelExplainer.explain

Imports: `brainmodelkit.explainability.pandas`, `brainmodelkit.explainability.pyspark`.

Returns a pandas ExplanationResult for pandas and for Spark local execution. Distributed Spark execution returns a Spark ExplanationResult. Call to_frame() to inspect predictions, baseline and per-feature contributions.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df` | backend DataFrame | Yes | No default | Rows for this operation, in the DataFrame type of the imported backend. | `df` |

### Spark ExplanationResult

Distributed `ModelExplainer.explain` constructs this object. Its `frame` attribute holds the distributed explanation rows and `metadata` records how they were computed. To wrap existing explanation rows directly, import `ExplanationResult` from `brainmodelkit.explainability.pyspark`.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `df_explanations` | pyspark.sql.DataFrame | Yes | No default | One row per observation with identifier columns, prediction, base_value, residual, tolerance, reconstruction_ok and a value:: and contribution:: column per feature. | `explanation.to_frame()` |
| `metadata` | dict | Yes | No default | Explanation settings and provenance from the original result. | `explanation.metadata` |
| `features` | list[str] | Yes | No default | Original predictor names in contribution order. | `["income", "balance"]` |
| `keys` | list[str] | Yes | No default | Columns identifying each observation. | `["customer_id", "month"]` |

### ExplanationResult.to_frame

Imports: `brainmodelkit.explainability.pandas`, `brainmodelkit.explainability.pyspark`.

Wide backend DataFrame with observation keys, prediction, base_value, residual and contribution columns.


### ExplanationResult.top_contributors

Imports: `brainmodelkit.explainability.pandas`, `brainmodelkit.explainability.pyspark`.

pandas returns a dictionary with positive and negative Series for the selected observation. Spark returns a DataFrame of ranked contributions by observation key and direction.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `observation` (pandas) | int | No | `0` | Zero-based observation index within the local result. | `0` |
| `top_k` | int | No | `5` | Maximum number of contributing predictors to display. | `5` |

### ExplanationResult.global_importance

Imports: `brainmodelkit.explainability.pandas`, `brainmodelkit.explainability.pyspark`.

Mean absolute contribution by feature: pandas Series or Spark DataFrame.


### ExplanationResult.aggregate_groups

Imports: `brainmodelkit.explainability.pandas`, `brainmodelkit.explainability.pyspark`.

Backend DataFrame with contributions summed by the supplied feature groups.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `groups` (pyspark) | dict[str, str] | Yes | No default | Mapping from predictor name to a reporting group. | `{"debt": "exposure"}` |
| `groups` (pandas) | dict[str, str] or None | No | `None` | Mapping from predictor name to a reporting group. | `{"debt": "exposure"}` |

### ExplanationResult.summary

Imports: `brainmodelkit.explainability.pandas`.

Human-readable string describing one observation.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `observation` | int | No | `0` | Zero-based observation index within the local result. | `0` |
| `top_k` | int | No | `3` | Maximum number of contributing predictors to display. | `3` |

### ExplanationResult.waterfall

Imports: `brainmodelkit.explainability.pandas`.

Matplotlib axes containing the local contribution plot.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `observation` | int | No | `0` | Zero-based observation index within the local result. | `0` |
| `top_k` | int | No | `10` | Maximum number of contributing predictors to display. | `10` |
| `ax` | matplotlib Axes | No | `None` | Existing matplotlib axes for the plot. | `None` |

### ExplanationResult.local

Imports: `brainmodelkit.explainability.pyspark`.

Bounded pandas ExplanationResult for the Spark rows collected.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `max_rows` | int | No | `1` | Maximum number of rows permitted for the bounded operation. | `1` |

## Configuration files

LogisticCalibrator exposes the same to_dict, from_dict, save and load methods as ScoreAligner. Use the same class when restoring a configuration.

[Examples, schemas and behavior](probability-workflow.md)

### ScoreAligner.to_dict

Imports: `brainmodelkit.scoring.pandas`, `brainmodelkit.scoring.pyspark`.

Versioned configuration dictionary containing kind, schema_version and config.


### ScoreAligner.from_dict

Imports: `brainmodelkit.scoring.pandas`, `brainmodelkit.scoring.pyspark`.

Reconstructed configuration object of the receiving class.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `data` | dict | Yes | No default | Versioned configuration dictionary produced by to_dict. | `aligner.to_dict()` |

### ScoreAligner.save

Imports: `brainmodelkit.scoring.pandas`, `brainmodelkit.scoring.pyspark`.

None. Writes the configuration as JSON.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `path` | str or pathlib.Path | Yes | No default | Artifact or configuration location. | `"artifacts/credit"` |

### ScoreAligner.load

Imports: `brainmodelkit.scoring.pandas`, `brainmodelkit.scoring.pyspark`.

Reconstructed configuration object read from JSON.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `path` | str or pathlib.Path | Yes | No default | Artifact or configuration location. | `"artifacts/credit"` |

## Persistence

[Examples, schemas and behavior](training.md)

### ArtifactSpec

Imports: `brainmodelkit.persistence`.

Description of a model artifact and its explicit loader settings.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `path` | str or pathlib.Path | Yes | No default | Artifact or configuration location. | `"artifacts/credit"` |
| `format` | str | Yes | No default | Explicit serialization format. Use the format written by the saving operation. | `"joblib"` |
| `model_class` | type or None | No | `None` | Loader class required by native or Spark formats. | `None` |
| `trusted` | list[str] or None | No | `None` | Explicitly reviewed types allowed by the skops loader. | `None` |
| `flavor` | str or None | No | `None` | MLflow model flavor to load. | `None` |

### resolve_model

Imports: `brainmodelkit.persistence`.

ResolvedModel with model, feature_cols, class_labels and schema when available.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `source` | fitted model, TrainingResult or ArtifactSpec | Yes | No default | Fitted estimator, training result or explicit ArtifactSpec to resolve. | `training_result` |
| `feature_cols` | sequence[str] | No | `None` | Ordered predictor names. Supply them when the model or artifact does not record feature names. Explicit names must agree with recorded order. | `["income", "debt"]` |
| `class_labels` | sequence | No | `None` | Class labels in model output order. | `None` |

### load_model

Imports: `brainmodelkit.persistence`.

Returns the deserialized model for the selected format. ONNX returns an ONNX Runtime InferenceSession. Native LightGBM returns a Booster. For MLflow, the chosen flavor determines the prediction interface.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `path` | str or Path | Yes | No default | Artifact or configuration location. | `"artifacts/credit"` |
| `format` | str | No | `'pickle'` | Explicit serialization format. Use the format written by the saving operation. | `"joblib"` |
| `model_class` | type | No | `None` | Loader class required by native or Spark formats. | `None` |
| `trusted` | list[str] | No | `None` | Explicitly reviewed types allowed by the skops loader. | `None` |
| `flavor` | str | No | `None` | MLflow model flavor to load. | `None` |

### save_workflow

Imports: `brainmodelkit.persistence`.

None. Writes a new workflow bundle directory.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `path` | str or Path | Yes | No default | Artifact or configuration location. | `"artifacts/credit"` |
| `workflow` | PredictionPipeline | Yes | No default | Fitted PredictionPipeline to persist. | `workflow` |
| `format` | str or None | No | `None` | Embedded pandas models support pickle (default), joblib, skops, native and cloudpickle. Embedded Spark models use spark. An external reference supplies its own format. | `"joblib"` |
| `reference` | ArtifactSpec | No | `None` | ArtifactSpec for an externally stored model. | `None` |
| `schema` | dict | No | `None` | Expected input schema stored with the bundle. | `None` |
| `feature_dictionary` | dict | No | `None` | Predictor metadata keyed by original column name. | `None` |
| `background_reference` | dict | No | `None` | Reference dataset identity containing uri and sha256. | `None` |
| `df_reference` | pandas.DataFrame or None | No | `None` | Representative sample to embed in a pandas workflow. Mutually exclusive with background_reference. | `df_reference` |
| `feature_space` | str | No | `None` | Coordinate system of the supplied model inputs: original or transformed. | `None` |

### load_workflow

Imports: `brainmodelkit.persistence`.

PredictionPipeline reconstructed from the bundle, including available schema and postprocessing configuration.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `path` | str or Path | Yes | No default | Artifact or configuration location. | `"artifacts/credit"` |
| `format` | str | Yes | No default | Explicit serialization format. Use the format written by the saving operation. | `"joblib"` |
| `reference` | ArtifactSpec | No | `None` | ArtifactSpec for an externally stored model. | `None` |
| `model_class` | type | No | `None` | Loader class required by native or Spark formats. | `None` |
| `trusted` | list[str] | No | `None` | Explicitly reviewed types allowed by the skops loader. | `None` |

## Environment diagnostics

[Examples, schemas and behavior](setup.md)

### doctor

Imports: `brainmodelkit`.

Dictionary with version, environment, packages, capabilities, result, blocking_capabilities, recommended_path and recommendations. Also prints a diagnostic report.

| Parameter | Type | Required | Default | Description | Example |
|---|---|---|---|---|---|
| `backend` | str | No | `None` | Environment to inspect: pandas or pyspark. | `None` |
| `model` | str | No | `None` | Model to diagnose: logistic_regression, random_forest, gradient_boosting or lightgbm. Supply backend. | `"logistic_regression"` |
| `save_model_to` | str | No | `None` | Persistence capability to inspect: folder, mlflow or none. | `None` |
| `verbose` | bool | No | `False` | Print additional dependency and runtime observations. | `False` |
| `lgbm_backend` | str | No | `'default'` | Spark LightGBM implementation: default or synapseml. | `'default'` |

