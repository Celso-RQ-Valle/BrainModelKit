"""Reference-fitted PSI for pandas feature distributions."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from pandas.api import types

from ._distribution import Bins, compatible, inputs, result
from ._selection import SelectionResult


def _kind(series):
    dtype = series.dtype
    if types.is_bool_dtype(dtype):
        return "boolean"
    if types.is_integer_dtype(dtype) or types.is_float_dtype(dtype):
        if (
            types.is_integer_dtype(dtype)
            and ((series > 2**53) | (series < -(2**53))).any()
        ):
            raise ValueError(
                "Integer features must be exactly representable within +/-2**53"
            )
        if np.isinf(series.to_numpy(dtype=float, na_value=np.nan)).any():
            raise ValueError(f"Feature {series.name!r} contains infinity")
        return "numeric"
    if isinstance(dtype, pd.StringDtype):
        return "string"
    if types.is_object_dtype(dtype) or isinstance(dtype, pd.CategoricalDtype):
        inferred = types.infer_dtype(series.dropna(), skipna=True)
        if inferred in ("empty", "string", "boolean"):
            return "null" if inferred == "empty" else inferred
    raise ValueError(f"Unsupported feature type for {series.name!r}: {dtype}")


def _strings(series, kind):
    values = series.astype("string")
    return values.str.lower() if kind == "boolean" else values


def _codes(series, bins):
    missing = series.isna().to_numpy()
    if bins.kind == "numeric":
        values = series.mask(series.isna(), np.nan).to_numpy(
            dtype=float, na_value=np.nan
        )
        if bins.constant is None:
            codes = np.searchsorted(bins.cuts, values, side="left")
        else:
            codes = np.where(
                values < bins.constant, 0, np.where(values == bins.constant, 1, 2)
            )
    else:
        codes = pd.Categorical(
            _strings(series, bins.kind), categories=bins.categories
        ).codes.astype(int)
        codes[codes < 0] = len(bins.categories)
    codes[missing] = len(bins.labels()) - 1
    return codes


def _probabilities(counts, smoothing):
    # Scaling first also supports very large (finite) pseudocounts.
    scale = max(1.0, smoothing)
    mass = counts / scale + smoothing / scale
    total = mass.sum()
    return mass / total, np.log(mass) - np.log(total)


def distribution_stability(
    df_train: pd.DataFrame,
    df_oot: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    *,
    n_bins: int = 10,
    max_psi: float = 0.10,
    smoothing: float = 0.5,
    group_by: str | Sequence[str] | None = None,
    require_all_groups: bool = False,
) -> SelectionResult:
    """Measure feature PSI in OOT against reference-fitted training bins.

    Select when global PSI is at most max_psi. In strict mode each observed
    OOT group must also pass against the same global reference. Using OOT for
    selection makes it development data. See the binning contract and examples:
    https://github.com/Celso-RQ-Valle/BrainModelKit/blob/main/docs/feature_selection/distribution_stability.md
    """
    features, keys = inputs(
        df_train,
        df_oot,
        feature_cols,
        n_bins,
        max_psi,
        smoothing,
        group_by,
        require_all_groups,
    )
    if df_train.empty or df_oot.empty:
        raise ValueError("Both populations must contain at least one row")
    segments = {}
    if keys:
        # Group by position so duplicate row indexes and null keys are retained.
        frame = df_oot[keys].astype(object).reset_index(drop=True)
        if any(not frame[k].map(types.is_scalar).all() for k in keys):
            raise ValueError("group_by keys must be scalar")
        grouper = keys[0] if len(keys) == 1 else keys
        segments = frame.groupby(
            grouper, dropna=False, observed=True, sort=False
        ).indices
    definitions, summaries, details, grouped = {}, {}, [], []
    for f in features:
        train, oot = df_train[f], df_oot[f]
        kind = compatible(_kind(train), _kind(oot), f)
        valid = train.dropna()
        if kind == "numeric":
            valid = valid.astype(float)
            qs = (
                valid.quantile(np.arange(1, n_bins) / n_bins, interpolation="lower")
                if len(valid)
                else []
            )
            bins = Bins.numeric(
                valid.min() if len(valid) else None,
                valid.max() if len(valid) else None,
                qs,
            )
        else:
            bins = Bins.categorical(kind, _strings(valid, kind).unique().tolist())
        definitions[f] = bins
        labels = bins.details(f)
        ref = np.bincount(_codes(train, bins), minlength=len(labels))
        codes = _codes(oot, bins)
        cmp = np.bincount(codes, minlength=len(labels))
        p, log_p = _probabilities(ref, smoothing)
        q, log_q = _probabilities(cmp, smoothing)
        contributions = (q - p) * (log_q - log_p)
        for i, label in enumerate(labels):
            details.append(
                {
                    **label,
                    "reference_total": len(train),
                    "comparison_total": len(oot),
                    "reference_count": int(ref[i]),
                    "comparison_count": int(cmp[i]),
                    "reference_proportion": p[i],
                    "comparison_proportion": q[i],
                    "contribution": contributions[i],
                }
            )
        passes = []
        for key, positions in segments.items():
            counts = np.bincount(codes[positions], minlength=len(labels))
            qg, log_qg = _probabilities(counts, smoothing)
            psi = float(((qg - p) * (log_qg - log_p)).sum())
            passes.append(psi <= max_psi)
            values = key if len(keys) > 1 else (key,)
            grouped.append(
                {
                    **dict(zip(keys, values, strict=True)),
                    "feature": f,
                    "comparison_total": len(positions),
                    "psi": psi,
                    "group_pass": passes[-1],
                }
            )
        summaries[f] = dict(
            psi=float(contributions.sum()),
            missing_rate_train=ref[-1] / len(train),
            missing_rate_oot=cmp[-1] / len(oot),
            all_groups_pass=all(passes) if require_all_groups else None,
        )
    return result(
        definitions,
        summaries,
        pd.DataFrame(grouped) if keys else None,
        pd.DataFrame(details),
        n_bins,
        max_psi,
        smoothing,
        keys,
        require_all_groups,
    )
