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
        df_train=df_train,  # Required (DataFrame): training population.
        df_oot=df_validation,  # Required (DataFrame): development validation rows.
        target_col="target",  # Required (str): binary target column (0/1).
        feature_cols=feature_cols,  # Required (list[str]): ordered predictors.
        model="logistic_regression",  # Required (str): classifier.
        # Required (dict): candidate hyperparameter specifications.
        search_space=search_space,
        n_trials=2,  # Optional (int): optimization trials. Default=50.
        cv=2,  # Optional (int): cross-validation folds. Default=5.
    )

    if path == "traditional":
        tuning = optimize(
            **inputs,
            # Optional (str): metric to optimize. Default="ks".
            objective_metric="auc_oot",
        )
        row = tuning.selected_record
        print(tuning.best_params, row["objective_metric"], row["objective_value"])
        return
    if path == "limit-gap":
        tuning = optimize(
            **inputs,
            # Optional (str): metric to optimize. Default="ks".
            objective_metric="ks_oot",
            # Optional (str): optimization direction. Default="maximize".
            direction="maximize",
            # Optional (str): metric to constrain. Default=None.
            target_metric="abs_shift_ks_train_oot",
            # Optional (str): constraint comparison (<= or >=). Default=None.
            target_operator="<=",
            target_limit=0.05,  # Optional (float): constraint threshold. Default=None.
        )
    else:
        tuning = optimize(
            **inputs,
            # Optional (str): metric to optimize. Default="ks".
            objective_metric="abs_shift_ks_train_oot",
            # Optional (str): optimization direction. Default="maximize".
            direction="minimize",
            # Optional (str): metric to constrain. Default=None.
            target_metric="ks_oot",
            # Optional (str): constraint comparison (<= or >=). Default=None.
            target_operator=">=",
            target_limit=0.50,  # Optional (float): constraint threshold. Default=None.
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
