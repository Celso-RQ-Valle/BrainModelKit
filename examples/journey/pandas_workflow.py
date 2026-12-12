"""Run: python examples/journey/pandas_workflow.py [--save-dir PATH]."""

import argparse

import pandas as pd
from sample_data import make_rows

from brainmodelkit.cube_analysis.pandas import calculate_metrics, calculate_ntile
from brainmodelkit.feature_selection.pandas import variance_filter
from brainmodelkit.metrics.pandas import auc_gini, ks, risk_table
from brainmodelkit.pandas import build_features
from brainmodelkit.persistence import load_model
from brainmodelkit.training.pandas import train_model


def main(save_dir=None):
    base_rows, spine_rows = make_rows()
    df_base = pd.DataFrame(
        base_rows, columns=["account_id", "observation_date", "revenue", "balance"]
    )
    df_spine = pd.DataFrame(
        spine_rows, columns=["account_id", "reference_date", "segment", "target"]
    )
    enriched = build_features(
        df_base=df_base,  # Required (DataFrame): dated measurements.
        df_spine=df_spine,  # Required (DataFrame): entities and reference dates.
        key_cols=["account_id"],  # Required (list[str]): identifier columns.
        # Required (list[str]): measurements to summarize.
        value_cols=["revenue", "balance"],
        # Optional (str): as-of date column. Default="dt_ref".
        reference_date_col="reference_date",
        windows=[3],  # Optional (list[int]): lookback lengths. Default=(3, 6, 9).
        lags=[1],  # Optional (list[int]): historical lookup offsets. Default=(1, 2, 8).
        # Optional (list[str]): window statistics. Default=('mean', 'median', 'max',
        # 'min', 'std', 'sum', 'count').
        aggregations=[
            "mean",
            "sum",
            "count",
        ],
    )
    candidate_feature_cols = [c for c in enriched if c not in df_spine.columns]
    # Fixed demonstration policy: no statistics are learned from validation/OOT.
    enriched[candidate_feature_cols] = enriched[candidate_feature_cols].fillna(0)
    ref = pd.to_datetime(enriched.reference_date)
    df_train = enriched.loc[ref < "2026-05-01"].copy()
    df_validation = enriched.loc[(ref >= "2026-05-01") & (ref < "2026-06-01")].copy()
    df_oot = enriched.loc[ref >= "2026-06-01"].copy()
    selection = variance_filter(
        df=df_train,  # Required (DataFrame): training population.
        # Required (list[str]): candidate predictors.
        feature_cols=candidate_feature_cols,
    )
    selected_feature_cols = selection.selected_features
    assert selected_feature_cols
    trials = []
    for c in (0.1, 1.0):
        baseline = train_model(
            run_name="development",  # Required (str): training run identifier.
            target_col="target",  # Required (str): binary target column (0/1).
            # Required (list[str]): ordered predictors.
            feature_cols=selected_feature_cols,
            df_train=df_train,  # Required (DataFrame): training population.
            df_oot=df_validation,  # Required (DataFrame): development validation rows.
            # Optional (str): classifier. Default="logistic_regression".
            model="logistic_regression",
            # Optional (dict): estimator hyperparameters. Default=None.
            model_params={"C": c, "max_iter": 1000},
            # Optional (str): folder, mlflow or none. Default="folder".
            save_model_to="none",
        )
        trials.append((baseline.metrics["oot_auc"], c))
    # Here df_oot in the training API received development validation, not final OOT.
    best_c = max(trials, key=lambda trial: trial[0])[1]
    df_development = pd.concat([df_train, df_validation], ignore_index=True)
    result = train_model(
        run_name="final_pandas",  # Required (str): training run identifier.
        target_col="target",  # Required (str): binary target column (0/1).
        feature_cols=selected_feature_cols,  # Required (list[str]): ordered predictors.
        df_train=df_development,  # Required (DataFrame): final fitting population.
        df_oot=df_oot,  # Required (DataFrame): independent OOT population.
        # Optional (str): classifier. Default="logistic_regression".
        model="logistic_regression",
        # Optional (dict): estimator hyperparameters. Default=None.
        model_params={"C": best_c, "max_iter": 1000},
        # Optional (str): folder, mlflow or none. Default="folder".
        save_model_to="folder" if save_dir else "none",
        # Optional (str): artifact directory. Default="training_runs".
        output_dir=save_dir or "training_runs",
    )
    df_predictions = result.oot_predictions
    print(result.metrics)
    print(
        ks(
            df=df_predictions,  # Required (DataFrame): scored observations.
        )
    )
    print(
        auc_gini(
            df=df_predictions,  # Required (DataFrame): scored observations.
        )
    )
    print(
        risk_table(
            df=df_predictions,  # Required (DataFrame): scored observations.
            n_tiles=4,  # Optional (int): number of score groups. Default=10.
        )
    )
    print(
        calculate_metrics(
            df=df_predictions,  # Required (DataFrame): scored observations.
            # Optional (list[str]): reporting groups. Default=None.
            group_columns=["segment"],
        )
    )
    print(
        calculate_ntile(
            df=df_predictions,  # Required (DataFrame): scored observations.
            # Optional (list[str]): reporting groups. Default=None.
            group_columns=["segment"],
            n_tiles=4,  # Optional (int): number of score groups. Default=10.
        )
    )
    df_scoring = df_oot.drop(columns="target")  # Schema-only scoring demonstration.
    fitted = (
        load_model(
            path=result.model_uri,  # Required (str or Path): artifact location.
            format="pickle",  # Optional (str): artifact format. Default="pickle".
        )
        if save_dir
        else result.model
    )
    positive = list(fitted.classes_).index(1)
    scores = fitted.predict_proba(df_scoring[selected_feature_cols])[:, positive]
    assert len(scores) == len(df_oot)
    assert ((scores >= 0) & (scores <= 1)).all()
    assert len(df_train) == len(df_validation) == len(df_oot) == 40
    print("Pandas journey passed; model URI:", result.model_uri)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-dir")
    main(parser.parse_args().save_dir)
