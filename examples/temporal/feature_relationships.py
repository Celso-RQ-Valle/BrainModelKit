"""Integrated temporal families using the README simulated credit export.

Run: python examples/temporal/feature_relationships.py simulated_credit.csv
Generate the CSV with the Spark prepare-data snippet in README.md first.
"""

import argparse

import pandas as pd

from brainmodelkit.pandas import build_features, simulate_bureau_history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "credit_csv", help="Simulated credit CSV exported by the README"
    )
    args = parser.parse_args()
    df_spine = pd.read_csv(
        args.credit_csv,
        dtype={"account_id": "string"},
        parse_dates=["reference_date"],
    )
    df_base = simulate_bureau_history(
        # Required (DataFrame): customer population.
        df_customers=df_spine[["account_id"]],
        entity_cols="account_id",  # Required (str): entity identifiers.
        # Required (str): inclusive beginning of the simulated history.
        initial_date="2025-10-01",
        # Required (str): inclusive end of the simulated history.
        final_date="2026-06-30",
        seed=42,  # Optional (int): random seed. Default=42.
    )
    # Reproducible illustrative balances and changing limits, on the same history rows.
    df_base = df_base.assign(
        used_balance=df_base["bureau_score"] * 0.2,
        credit_limit=100.0
        + pd.to_datetime(df_base["observation_date"]).dt.month * 20.0,
    )
    enriched = build_features(
        df_base=df_base,  # Required (DataFrame): dated measurements.
        df_spine=df_spine,  # Required (DataFrame): entities and reference dates.
        key_cols=["account_id"],  # Required (list[str]): identifier columns.
        # Optional (str): as-of date column. Default="dt_ref".
        reference_date_col="reference_date",
        value_cols=[
            "used_balance",
            "credit_limit",
            "used_balance_over_credit_limit",
        ],  # Required (list[str]): measurements to summarize.
        windows=[1, 3, 6],  # Optional (list[int]): lookback lengths. Default=(3, 6, 9).
        # Optional (list[int]): historical lookup offsets. Default=(1, 2, 8).
        lags=[1, 2, 3],
        # Optional (str): unit for windows and lags. Default="months".
        period_unit="months",
        # Optional (list[str]): window statistics. Default=('mean', 'median', 'max',
        # 'min', 'std', 'sum', 'count').
        aggregations=[
            "mean",
            "median",
            "min",
            "max",
            "std",
            "sum",
            "count",
        ],
        create_cols={
            "used_balance_over_credit_limit": {
                "op": "divide",
                "args": [{"col": "used_balance"}, {"col": "credit_limit"}],
            }
        },  # Optional (dict): derived column expressions. Default=None.
        # Optional (bool): compare with past values. Default=False.
        relative_historico=True,
    )
    generated_feature_cols = [c for c in enriched.columns if c not in df_spine.columns]
    credit_feature_cols = [f"feature_{i:02d}" for i in range(1, 21)]
    candidate_feature_cols = credit_feature_cols + generated_feature_cols
    prefix = "used_balance_over_credit_limit_"
    print(
        enriched[
            [
                "account_id",
                "reference_date",
                prefix + "current",
                prefix + "mean_3_months",
                prefix + "current_vs_lag_1_months_diff",
                prefix + "current_vs_lag_1_months_pct_change",
            ]
        ]
        .head()
        .to_string(index=False)
    )
    print(
        f"Generated {len(generated_feature_cols)} features; "
        f"{len(candidate_feature_cols)} total model candidates."
    )


if __name__ == "__main__":
    main()
