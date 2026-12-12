"""Point-in-time numeric features and a complete output summary."""

import pandas as pd

from brainmodelkit.pandas import build_features

df_base = pd.DataFrame(
    {
        "account_id": ["00000000000001"] * 4,
        "observation_date": pd.to_datetime(
            [
                "2026-01-31",
                "2026-02-28",
                "2026-03-31",
                "2026-04-30",
            ]
        ),
        "revenue": [600.0, 620.0, 650.0, 700.0],
        "balance": [1000.0, None, 900.0, 1100.0],
    }
)
df_spine = pd.DataFrame(
    {
        "account_id": ["00000000000001"],
        "dt_ref": pd.to_datetime(["2026-03-31"]),
    }
)

enriched = build_features(
    df_base=df_base,  # Required: dated measurement history (pd.DataFrame). No default.
    # Entities and reference dates to enrich.
    df_spine=df_spine,  # Required: pd.DataFrame. No default.
    # Entity identifier column names.
    key_cols=["account_id"],  # Required: str | Sequence[str]. No default.
    # Name of the date column in the input frame.
    date_col="observation_date",  # Optional: str. Default='observation_date'.
    # Reference date column on the spine.
    reference_date_col="dt_ref",  # Optional: str. Default='dt_ref'.
    # Numeric measurement names, including any requested computed columns.
    value_cols=["revenue", "balance"],  # Required: str | Sequence[str]. No default.
    # Unit used to interpret windows and lags.
    period_unit="months",  # Optional: str. Default='months'.
    # Positive lookback lengths in the configured period unit.
    windows=[1, 3],  # Optional: Sequence[int]. Default=(3, 6, 9).
    # Positive offsets at which to look up earlier observations.
    lags=[1, 2],  # Optional: Sequence[int]. Default=(1, 2, 8).
    # Window summaries: mean, median, max, min, std, sum or count. Type: Sequence[str].
    aggregations=[
        "mean",
        "median",
        "min",
        "max",
        "std",
        "sum",
        "count",
    ],  # Optional. Default=('mean', 'median', 'max', 'min', 'std', 'sum', 'count').
    # Maximum age in days of a historical observation used for an as-of lookup.
    max_staleness_days=60,  # Optional: int | None. Default=None.
    # Map a new measurement name to a row-level arithmetic expression over source
    # columns.
    create_cols=None,  # Optional: dict | None. Default=None.
    # Missing-value policy for temporal feature construction. See the temporal guide.
    nullable=True,  # Optional: bool. Default=True.
)

# Display all generated outputs for this reference row, including lookup latency.
generated_feature_cols = [
    column for column in enriched if column not in df_spine.columns
]
feature_summary = (
    enriched.loc[0, generated_feature_cols]
    .rename_axis("feature")
    .reset_index(name="value")
)
print(feature_summary.to_string(index=False))

# Keep only numeric features when preparing inputs for a model.
feature_cols = [name for name in generated_feature_cols if not name.endswith("_date")]
