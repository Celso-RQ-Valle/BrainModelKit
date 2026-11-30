# Feature selection examples

For method explanations, assumptions, and the backend matrix, see the
[Feature Selection Guide](../../docs/feature_selection.md).

Run any of the seventeen selectors with a self-contained dataset:

```bash
python examples/feature_selection/method_example.py --backend spark --method rfecv
python examples/feature_selection/method_example.py --backend spark --method boruta --quick
python examples/feature_selection/method_example.py --backend pandas --method completeness
```

Replace `--method` with any public function name in the
[method index](../../docs/feature_selection.md#api-quick-reference). `--quick`
reduces permutation, bootstrap, and Boruta budgets for a smoke run. Boruta often
remains tentative with that budget; use the normal run for inference exploration.
Only the `rfe` example writes model/report files under `feature_selection_runs/`.
The [shared notebook setup](../../docs/feature_selection/setup.md) prepares the
variables used in individual Pandas guide snippets. The
[Spark guide](../../docs/feature_selection/spark.md) covers all new Spark methods.

- `pyspark_workflow.py`: native completeness → variance → correlation → IV → importance.
- `pandas_workflow.py`: completeness → correlation → IV → existing RFE.
- `spark_example.py` and `pandas_example.py`: original RFE examples, retained unchanged.

Run workflows with `python examples/feature_selection/pyspark_workflow.py` or
`python examples/feature_selection/pandas_workflow.py`. The Spark workflow keeps
all dataset rows distributed and does not require model persistence.

Run from the repository root. Edit `model`, `model_params`, `step`, and
`n_feat_final` in the scripts to configure selection.

## Spark

With Java/Spark configured:

```bash
python -m pip install -e ".[pyspark]"
python examples/feature_selection/spark_example.py
```

## Pandas

```bash
python -m pip install -e ".[pandas]"
python examples/feature_selection/pandas_example.py
```

Both examples write iteration reports and selected features under
`feature_selection_runs/`. They use random holdouts for demonstration; use a
later-period OOT dataset for your own evaluation. See the guide for model
options, importance conventions and optional MLflow persistence.

Compare development populations using [Stability Selection (VDI / Feature PSI)](../../docs/feature_selection/distribution_stability.md#runnable-examples). Use [Stability Selection (Bootstrap)](../../docs/feature_selection/stability_selection.md) for selection frequency across resamples.
