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
        # Customers.
        df_customers=df_spine[["account_id"]],  # Required: pd.DataFrame. No default.
        # Entity key or ordered composite key.
        entity_cols="account_id",  # Required: str | Sequence[str]. No default.
        # Inclusive beginning of the simulated history.
        initial_date="2025-10-01",  # Required: str | date. No default.
        # Inclusive end of the simulated history.
        final_date="2026-06-30",  # Required: str | date. No default.
        seed=42,  # Optional: seed for the randomized operation (int). Default=42.
    )
    # Reproducible illustrative balances and changing limits, on the same history rows.
    df_base = df_base.assign(
        used_balance=df_base["bureau_score"] * 0.2,
        credit_limit=100.0
        + pd.to_datetime(df_base["observation_date"]).dt.month * 20.0,
    )
    enriched = build_features(
        # Dated measurement history.
        df_base=df_base,  # Required: pd.DataFrame. No default.
        # Entities and reference dates to enrich.
        df_spine=df_spine,  # Required: pd.DataFrame. No default.
        # Entity identifier column names.
        key_cols=["account_id"],  # Required: str | Sequence[str]. No default.
        # Reference date column on the spine.
        reference_date_col="reference_date",  # Optional: str. Default='dt_ref'.
        # Numeric measurement names, including any requested computed columns. Type: str
        # | Sequence[str].
        value_cols=[
            "used_balance",
            "credit_limit",
            "used_balance_over_credit_limit",
        ],  # Required. No default.
        # Positive lookback lengths in the configured period unit.
        windows=[1, 3, 6],  # Optional: Sequence[int]. Default=(3, 6, 9).
        # Positive offsets at which to look up earlier observations.
        lags=[1, 2, 3],  # Optional: Sequence[int]. Default=(1, 2, 8).
        # Unit used to interpret windows and lags.
        period_unit="months",  # Optional: str. Default='months'.
        # Window summaries: mean, median, max, min, std, sum or count. Type:
        # Sequence[str].
        aggregations=[
            "mean",
            "median",
            "min",
            "max",
            "std",
            "sum",
            "count",
        ],  # Optional. Default=('mean', 'median', 'max', 'min', 'std', 'sum', 'count').
        create_cols={
            "used_balance_over_credit_limit": {
                "op": "divide",
                "args": [{"col": "used_balance"}, {"col": "credit_limit"}],
            }
        },  # Optional: create cols (dict | None). Default=None.
        # Include derived differences, ratios and other relationship features.
        relative_historico=True,  # Optional: bool. Default=False.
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
