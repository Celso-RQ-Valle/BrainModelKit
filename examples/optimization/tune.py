"""Run from the repository root: python examples/optimization/tune.py {pandas,pyspark} [traditional|limit-gap|require-ks]."""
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
        validation_df = pd.DataFrame(rows(2), columns=columns)
        search_space = {"C": [0.1, 10.0]}
    else:
        from pyspark.sql import SparkSession
        from brainmodelkit.optimization.pyspark import optimize

        spark = SparkSession.builder.master("local[2]").appName("tuning").getOrCreate()
        df_train = spark.createDataFrame(rows(1), columns)
        validation_df = spark.createDataFrame(rows(2), columns)
        search_space = {"regParam": [0.01, 1.0]}

    tuning_features = columns[1:]
    inputs = dict(
        train_df=df_train,  # Required: training DataFrame; no default.
        oot_df=validation_df,  # Required: tuning validation DataFrame; no default.
        target_col="target",  # Required: binary label column; no default.
        feature_cols=tuning_features,  # Required: predictor columns; no default.
        model="logistic_regression",  # Required: classifier; no default.
        search_space=search_space,  # Required: estimator parameter specifications; no default.
        n_trials=2,  # Optional: trial budget; default=50.
        cv=2,  # Optional: folds per trial; default=5.
    )

    if path == "traditional":
        tuning = optimize(
            **inputs,  # Data, model, search space and budget defined above.
            objective_metric="auc_oot",  # Optional: validation AUC; default="ks" (ks_cv).
        )
        row = tuning.selected_record
        print(tuning.best_params, row["objective_metric"], row["objective_value"])
        return
    if path == "limit-gap":
        tuning = optimize(
            **inputs,  # Required inputs and optional budget defined above.
            objective_metric='ks_oot',  # Optional: selection metric; default="ks" (ks_cv).
            direction='maximize',  # Optional: maximize/minimize; default="maximize".
            target_metric='abs_shift_ks_train_oot',  # Optional trio: threshold metric; default=None.
            target_operator='<=',  # Optional trio: inclusive comparison; default=None.
            target_limit=0.05,  # Optional trio: decimal threshold; default=None.
        )
    else:
        tuning = optimize(
            **inputs,  # Required inputs and optional budget defined above.
            objective_metric='abs_shift_ks_train_oot',  # Optional: selection metric; default="ks" (ks_cv).
            direction='minimize',  # Optional: maximize/minimize; default="maximize".
            target_metric='ks_oot',  # Optional trio: threshold metric; default=None.
            target_operator='>=',  # Optional trio: inclusive comparison; default=None.
            target_limit=0.50,  # Optional trio: decimal threshold; default=None.
        )
    row = tuning.selected_record
    if tuning.constraint_satisfied is True:
        print("Target met")
    elif tuning.constraint_satisfied is False:
        print("Target missed. Showing the least-violating fallback.")
    else:
        print("Unconstrained optimization")
    print(row["objective_metric"], row["objective_value"])
    print(row["constraint_metric"], row["constraint_operator"], row["constraint_limit"],
          "observed", row["constraint_observed"], "violation", row["constraint_violation"])
    print(tuning.best_params)
    print(tuning.best_model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["pandas", "pyspark"])
    parser.add_argument("path", nargs="?", default="traditional",
                        choices=["traditional", "limit-gap", "require-ks"])
    args = parser.parse_args()
    run(args.backend, args.path)
