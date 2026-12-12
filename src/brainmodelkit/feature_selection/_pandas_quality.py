"""Pandas-native data quality filters.

Usage, method algorithms, parameters, and examples:
https://github.com/Celso-RQ-Valle/BrainModelKit/blob/main/docs/feature_selection.md
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ._selection import SelectionResult, columns, groups, integer, number


def numeric(
    df: pd.DataFrame, features: list[str], *, allow_missing: bool = False
) -> None:
    for f in features:
        if not pd.api.types.is_numeric_dtype(df[f]) or pd.api.types.is_complex_dtype(
            df[f]
        ):
            raise ValueError(
                f"Feature {f!r} must be real numeric; encode categories explicitly"
            )
        values = df[f].to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(values).any() or (not allow_missing and np.isnan(values).any()):
            raise ValueError(
                f"Feature {f!r} must be finite; impute missing values first"
            )


def nonempty(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("DataFrame must contain at least one row")


def completeness(
    df: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    *,
    min_completeness: float = 0.7,
    group_by: str | Sequence[str] | None = None,
    require_all_groups: bool = False,
) -> SelectionResult:
    """Select by global non-missing fraction; group diagnostics are opt-in gates.

    Usage
    -----
    Use df (pandas.DataFrame) with columns 'income', 'age'.
    Import `brainmodelkit.feature_selection.pandas` as `fs`, then call:

        result = fs.completeness(
            # Input rows for this operation.
            df=df,  # Required: pd.DataFrame. No default.
            # Ordered candidate names. Type: sequence[str].
            feature_cols=["income", "age"],  # Required, default=None.
            # Minimum fraction of nonmissing values.
            min_completeness=0.7,  # Optional: float. Default=0.7.
        )
        print(result.selected_features)

    Parameters, return fields, algorithm, assumptions, and complete examples:
    https://github.com/Celso-RQ-Valle/BrainModelKit/blob/main/docs/feature_selection/completeness.md
    """
    features = columns(df, feature_cols)
    names = groups(df, group_by)
    number(min_completeness, "min_completeness", maximum=1)
    nonempty(df)
    if require_all_groups and not names:
        raise ValueError("require_all_groups requires group_by")
    rows = [
        {
            "feature": f,
            "completeness": float(df[f].notna().mean()),
            "missing_rate": float(df[f].isna().mean()),
            "selected": bool(df[f].notna().mean() >= min_completeness),
        }
        for f in features
    ]
    grouped = []
    if names:
        for key, frame in df.groupby(names, dropna=False, observed=True, sort=False):
            keys = key if isinstance(key, tuple) else (key,)
            for row in rows:
                value = float(frame[row["feature"]].notna().mean())
                grouped.append(
                    {
                        **dict(zip(names, keys, strict=True)),
                        "feature": row["feature"],
                        "completeness": value,
                        "missing_rate": 1 - value,
                        "selected": value >= min_completeness,
                    }
                )
                if require_all_groups and value < min_completeness:
                    row["selected"] = False
    return SelectionResult(
        rows,
        "completeness",
        {
            "min_completeness": min_completeness,
            "require_all_groups": require_all_groups,
        },
        grouped_table=pd.DataFrame(grouped) if names else None,
    )


def variance_filter(
    df: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    *,
    min_variance: float = 0.0,
) -> SelectionResult:
    """Select population variance strictly above ``min_variance``.

    Usage
    -----
    Use df (pandas.DataFrame) with columns 'income', 'age'.
    Import `brainmodelkit.feature_selection.pandas` as `fs`, then call:

        result = fs.variance_filter(
            # Input rows for this operation.
            df=df,  # Required: pd.DataFrame. No default.
            # Ordered candidate names. Type: sequence[str].
            feature_cols=["income", "age"],  # Required, default=None.
        )
        print(result.selected_features)

    Parameters, return fields, algorithm, assumptions, and complete examples:
    https://github.com/Celso-RQ-Valle/BrainModelKit/blob/main/docs/feature_selection/variance_filter.md
    """
    features = columns(df, feature_cols)
    number(min_variance, "min_variance")
    nonempty(df)
    numeric(df, features, allow_missing=True)
    rows = []
    for f in features:
        value = float(df[f].var(ddof=0)) if df[f].notna().any() else float("nan")
        rows.append(
            {"feature": f, "variance": value, "selected": bool(value > min_variance)}
        )
    return SelectionResult(rows, "variance", {"min_variance": min_variance, "ddof": 0})


def cardinality(
    df: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    *,
    min_unique: int = 2,
    max_unique: int | None = None,
    max_unique_ratio: float | None = None,
) -> SelectionResult:
    """Select using exact distinct counts and the all-row unique ratio.

    Usage
    -----
    Use df (pandas.DataFrame) with columns 'category'.
    Import `brainmodelkit.feature_selection.pandas` as `fs`, then call:

        result = fs.cardinality(
            # Input rows for this operation.
            df=df,  # Required: pd.DataFrame. No default.
            # Ordered candidate names. Type: sequence[str].
            feature_cols=["category"],  # Required, default=None.
            # Inclusive upper bound on distinct nonmissing values.
            max_unique=100,  # Optional: int | None. Default=None.
        )
        print(result.selected_features)

    Parameters, return fields, algorithm, assumptions, and complete examples:
    https://github.com/Celso-RQ-Valle/BrainModelKit/blob/main/docs/feature_selection/cardinality.md
    """
    features = columns(df, feature_cols)
    integer(min_unique, "min_unique", 0)
    if max_unique is not None:
        integer(max_unique, "max_unique", min_unique)
    if max_unique_ratio is not None:
        number(max_unique_ratio, "max_unique_ratio", maximum=1)
    nonempty(df)
    rows = []
    for f in features:
        count = int(df[f].nunique(dropna=True))
        ratio = count / len(df)
        rows.append(
            {
                "feature": f,
                "unique_count": count,
                "unique_ratio": ratio,
                "selected": count >= min_unique
                and (max_unique is None or count <= max_unique)
                and (max_unique_ratio is None or ratio <= max_unique_ratio),
            }
        )
    return SelectionResult(rows, "cardinality")
