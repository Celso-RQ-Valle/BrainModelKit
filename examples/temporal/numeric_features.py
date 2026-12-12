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
    df_base=df_base,  # Required (DataFrame): dated measurements.
    df_spine=df_spine,  # Required (DataFrame): entities and reference dates.
    key_cols=["account_id"],  # Required (list[str]): identifier columns.
    # Optional (str): date column. Default="observation_date".
    date_col="observation_date",
    reference_date_col="dt_ref",  # Optional (str): as-of date column. Default="dt_ref".
    # Required (list[str]): measurements to summarize.
    value_cols=["revenue", "balance"],
    # Optional (str): unit for windows and lags. Default="months".
    period_unit="months",
    windows=[1, 3],  # Optional (list[int]): lookback lengths. Default=(3, 6, 9).
    lags=[1, 2],  # Optional (list[int]): historical lookup offsets. Default=(1, 2, 8).
    # Optional (list[str]): window statistics. Default=('mean', 'median', 'max', 'min',
    # 'std', 'sum', 'count').
    aggregations=[
        "mean",
        "median",
        "min",
        "max",
        "std",
        "sum",
        "count",
    ],
    # Optional (int): maximum age in days of a historical observation used for an as-of
    # lookup. Default=None.
    max_staleness_days=60,
    create_cols=None,  # Optional (dict): derived column expressions. Default=None.
    nullable=True,  # Optional (bool): preserve missing measurements. Default=True.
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
