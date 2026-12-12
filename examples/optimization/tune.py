"""Run from the repository root. For example:

python examples/optimization/tune.py pandas limit-gap

Use --help for the supported backends and objectives.
"""

import argparse
import random


def rows(seed):
    rng = random.Random(seed)
    return [(i % 2, rng.gauss(i % 2, 1), rng.gauss(0, 1)) for i in range(120)]


def run(backend, path):
    columns = ["target", "feature_01", "feature_02"]
    if backend == "pandas":
        import pandas as pd

        from brainmodelkit.optimization.pandas import optimize

        df_train = pd.DataFrame(rows(1), columns=columns)
        df_validation = pd.DataFrame(rows(2), columns=columns)
        search_space = {"C": [0.1, 10.0]}
    else:
        from pyspark.sql import SparkSession

        from brainmodelkit.optimization.pyspark import optimize

        spark = SparkSession.builder.master("local[2]").appName("tuning").getOrCreate()
        df_train = spark.createDataFrame(rows(1), columns)
        df_validation = spark.createDataFrame(rows(2), columns)
        search_space = {"regParam": [0.01, 1.0]}

    feature_cols = columns[1:]
    inputs = dict(
        # Labeled training rows.
        df_train=df_train,  # Required: backend DataFrame. No default.
        # Independent tuning validation rows.
        df_oot=df_validation,  # Required: backend DataFrame. No default.
        target_col="target",  # Required: 0/1 target column name (str). No default.
        # Ordered predictor names.
        feature_cols=feature_cols,  # Required: list[str]. No default.
        # Classifier name.
        model="logistic_regression",  # Required: str here. No default.
        # Estimator search specifications (dict). Two numeric bounds define an interval.
        search_space=search_space,  # Required, No default.
        n_trials=2,  # Optional: maximum optimization trials (int). Default=50.
        # Cross-validation folds per trial.
        cv=2,  # Optional: int, at least 2. Default=5.
    )

    if path == "traditional":
        tuning = optimize(
            **inputs,
            # Objective metric.
            objective_metric="auc_oot",  # Optional: str. Default='ks'.
        )
        row = tuning.selected_record
        print(tuning.best_params, row["objective_metric"], row["objective_value"])
        return
    if path == "limit-gap":
        tuning = optimize(
            **inputs,
            # Objective metric.
            objective_metric="ks_oot",  # Optional: str. Default='ks'.
            # Maximize or minimize the objective.
            direction="maximize",  # Optional: str. Default='maximize'.
            # Metric constrained during trial selection. Type: str | None.
            target_metric="abs_shift_ks_train_oot",  # Optional. Default=None.
            # Inclusive constraint comparison (<= or >=).
            target_operator="<=",  # Optional: str | None. Default=None.
            # Constraint threshold in decimal units.
            target_limit=0.05,  # Optional: float | None. Default=None.
        )
    else:
        tuning = optimize(
            **inputs,
            # Objective metric.
            objective_metric="abs_shift_ks_train_oot",  # Optional: str. Default='ks'.
            # Maximize or minimize the objective.
            direction="minimize",  # Optional: str. Default='maximize'.
            # Metric constrained during trial selection.
            target_metric="ks_oot",  # Optional: str | None. Default=None.
            # Inclusive constraint comparison (<= or >=).
            target_operator=">=",  # Optional: str | None. Default=None.
            # Constraint threshold in decimal units.
            target_limit=0.50,  # Optional: float | None. Default=None.
        )
    row = tuning.selected_record
    if tuning.constraint_satisfied is True:
        print("Target met")
    elif tuning.constraint_satisfied is False:
        print("Target missed. Showing the least-violating fallback.")
    else:
        print("Unconstrained optimization")
    print(row["objective_metric"], row["objective_value"])
    print(
        row["constraint_metric"],
        row["constraint_operator"],
        row["constraint_limit"],
        "observed",
        row["constraint_observed"],
        "violation",
        row["constraint_violation"],
    )
    print(tuning.best_params)
    print(tuning.best_model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["pandas", "pyspark"])
    parser.add_argument(
        "path",
        nargs="?",
        default="traditional",
        choices=["traditional", "limit-gap", "require-ks"],
    )
    args = parser.parse_args()
    run(args.backend, args.path)
