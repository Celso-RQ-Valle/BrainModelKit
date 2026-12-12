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
        # Dated measurement history.
        df_base=df_base,  # Required: pd.DataFrame. No default.
        # Entities and reference dates to enrich.
        df_spine=df_spine,  # Required: pd.DataFrame. No default.
        # Entity identifier column names.
        key_cols=["account_id"],  # Required: str | Sequence[str]. No default.
        # Numeric measurement names, including any requested computed columns.
        value_cols=["revenue", "balance"],  # Required: str | Sequence[str]. No default.
        # Reference date column on the spine.
        reference_date_col="reference_date",  # Optional: str. Default='dt_ref'.
        # Positive lookback lengths in the configured period unit.
        windows=[3],  # Optional: Sequence[int]. Default=(3, 6, 9).
        # Positive offsets at which to look up earlier observations.
        lags=[1],  # Optional: Sequence[int]. Default=(1, 2, 8).
        # Window summaries: mean, median, max, min, std, sum or count. Type:
        # Sequence[str].
        aggregations=[
            "mean",
            "sum",
            "count",
        ],  # Optional. Default=('mean', 'median', 'max', 'min', 'std', 'sum', 'count').
    )
    candidate_feature_cols = [c for c in enriched if c not in df_spine.columns]
    # Fixed demonstration policy: no statistics are learned from validation/OOT.
    enriched[candidate_feature_cols] = enriched[candidate_feature_cols].fillna(0)
    ref = pd.to_datetime(enriched.reference_date)
    df_train = enriched.loc[ref < "2026-05-01"].copy()
    df_validation = enriched.loc[(ref >= "2026-05-01") & (ref < "2026-06-01")].copy()
    df_oot = enriched.loc[ref >= "2026-06-01"].copy()
    selection = variance_filter(
        # Input rows for this operation.
        df=df_train,  # Required: pd.DataFrame. No default.
        # Unique predictor names in model input order. Type: Sequence[str] | None.
        feature_cols=candidate_feature_cols,  # Optional. Default=None.
    )
    selected_feature_cols = selection.selected_features
    assert selected_feature_cols
    trials = []
    for c in (0.1, 1.0):
        baseline = train_model(
            # Name for this training or selection run.
            run_name="development",  # Required: str. No default.
            # Binary label column (0/1 in these examples).
            target_col="target",  # Required: str. No default.
            # Unique predictor names in model input order.
            feature_cols=selected_feature_cols,  # Required: sequence[str]. No default.
            # Labeled rows used for fitting.
            df_train=df_train,  # Required: DataFrame. No default.
            # Held-out labeled evaluation rows.
            df_oot=df_validation,  # Required: DataFrame. No default.
            # Estimator or supported algorithm. Type: str or estimator.
            model="logistic_regression",  # Optional. Default='logistic_regression'.
            # Concrete estimator settings using backend-native names.
            model_params={"C": c, "max_iter": 1000},  # Optional: dict. Default=None.
            # Artifact destination (folder, mlflow or none). Type: Literal['folder',
            # 'mlflow', 'none'].
            save_model_to="none",  # Optional. Default="folder".
        )
        trials.append((baseline.metrics["oot_auc"], c))
    # Here df_oot in the training API received development validation, not final OOT.
    best_c = max(trials, key=lambda trial: trial[0])[1]
    df_development = pd.concat([df_train, df_validation], ignore_index=True)
    result = train_model(
        # Name for this training or selection run.
        run_name="final_pandas",  # Required: str. No default.
        # Binary label column (0/1 in these examples).
        target_col="target",  # Required: str. No default.
        # Unique predictor names in model input order.
        feature_cols=selected_feature_cols,  # Required: sequence[str]. No default.
        # Labeled rows used for fitting.
        df_train=df_development,  # Required: DataFrame. No default.
        # Held-out labeled evaluation rows.
        df_oot=df_oot,  # Required: DataFrame. No default.
        # Estimator or supported algorithm. Type: str or estimator.
        model="logistic_regression",  # Optional. Default='logistic_regression'.
        # Concrete estimator settings using backend-native names.
        model_params={"C": best_c, "max_iter": 1000},  # Optional: dict. Default=None.
        # Artifact destination (folder, mlflow or none). Type: Literal['folder',
        # 'mlflow', 'none'].
        save_model_to="folder" if save_dir else "none",  # Optional. Default="folder".
        # Parent directory for saved run artifacts. Type: str.
        output_dir=save_dir or "training_runs",  # Optional. Default='training_runs'.
    )
    df_predictions = result.oot_predictions
    print(result.metrics)
    print(
        ks(
            # Scored input rows.
            df=df_predictions,  # Required: pd.DataFrame | None. Default=None.
        )
    )
    print(
        auc_gini(
            # Scored input rows.
            df=df_predictions,  # Required: pd.DataFrame. Signature default=None.
        )
    )
    print(
        risk_table(
            # Scored input rows.
            df=df_predictions,  # Required: pd.DataFrame. Signature default=None.
            n_tiles=4,  # Optional: number of ordered score groups (int). Default=10.
        )
    )
    print(
        calculate_metrics(
            # Input rows for this operation.
            df=df_predictions,  # Required: pd.DataFrame. No default.
            # Columns defining reporting groups. Type: str | Sequence[str] | None.
            group_columns=["segment"],  # Optional. Default=None.
        )
    )
    print(
        calculate_ntile(
            # Input rows for this operation.
            df=df_predictions,  # Required: pd.DataFrame. No default.
            # Columns defining reporting groups. Type: str | Sequence[str] | None.
            group_columns=["segment"],  # Optional. Default=None.
            n_tiles=4,  # Optional: number of ordered score groups (int). Default=10.
        )
    )
    df_scoring = df_oot.drop(columns="target")  # Schema-only scoring demonstration.
    fitted = (
        load_model(
            # Artifact or configuration location.
            path=result.model_uri,  # Required: str or Path. No default.
            # Explicit serialization format. Use the format written by the saving
            # operation.
            format="pickle",  # Optional: str. Default='pickle'.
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
