"""Shared PSI bin definitions and validation. Counts are backend-native."""

from collections.abc import Mapping, Set
from dataclasses import asdict, dataclass

from ._selection import SelectionResult, columns, groups, integer, number

CATEGORY_LIMIT = 100
DIAGNOSTICS = {
    "count",
    "feature",
    "bin",
    "kind",
    "lower",
    "upper",
    "label",
    "is_missing",
    "is_unseen",
    "psi",
    "group_pass",
    "reference_count",
    "comparison_count",
    "reference_total",
    "comparison_total",
    "reference_proportion",
    "comparison_proportion",
    "contribution",
    "missing_rate_train",
    "missing_rate_oot",
    "requested_n_bins",
    "effective_n_bins",
    "global_pass",
    "all_groups_pass",
    "selected",
    "status",
}


def inputs(train, oot, features, n_bins, max_psi, smoothing, group_by, require_all):
    if isinstance(features, (Set, Mapping)) or isinstance(group_by, (Set, Mapping)):
        raise ValueError("feature_cols and group_by must preserve column order")
    features = columns(train, features)
    columns(oot, features)
    try:
        keys = groups(oot, group_by)
    except TypeError as exc:
        raise ValueError("group_by requires column names") from exc
    if any(k.lower() in DIAGNOSTICS or k.lower().startswith("__bmk_") for k in keys):
        raise ValueError("group_by conflicts with diagnostic column names")
    integer(n_bins, "n_bins", 2)
    number(max_psi, "max_psi")
    number(smoothing, "smoothing")
    if smoothing <= 0:
        raise ValueError("smoothing must be strictly positive")
    if not isinstance(require_all, bool) or (require_all and not keys):
        raise ValueError(
            "require_all_groups must be boolean and requires group_by when true"
        )
    return features, keys


def compatible(left, right, feature):
    if left != right and "null" not in (left, right):
        raise ValueError(f"Incompatible types for feature {feature!r}: {left}, {right}")
    return right if left == "null" else left


@dataclass
class Bins:
    kind: str
    status: str
    cuts: list
    categories: list
    constant: float | None = None

    @classmethod
    def numeric(cls, minimum, maximum, quantiles):
        if minimum is None:
            return cls("numeric", "all_missing_reference", [], [])
        if minimum == maximum:
            return cls("numeric", "constant_reference", [], [], minimum)
        cuts = sorted({float(q) for q in quantiles if q < maximum})
        return cls("numeric", "ok", cuts or [float(minimum)], [])

    @classmethod
    def categorical(cls, kind, values):
        if len(values) > CATEGORY_LIMIT:
            raise ValueError(
                f"Reference categorical cardinality exceeds {CATEGORY_LIMIT}"
            )
        status = (
            "all_missing_reference"
            if not values
            else "constant_reference"
            if len(values) == 1
            else "ok"
        )
        return cls(kind, status, [], sorted(values))

    def labels(self):
        """Bin order defines stable integer IDs; the missing bin is always last."""
        if self.kind != "numeric":
            bins = [("category", None, None, v) for v in self.categories]
            bins.append(("unseen", None, None, None))
        elif self.constant is not None:
            c = self.constant
            bins = [
                ("below_constant", None, c, None),
                ("constant", c, c, None),
                ("above_constant", c, None, None),
            ]
        else:
            bins = [
                ("interval", lo, hi, None)
                for lo, hi in zip([None, *self.cuts], [*self.cuts, None], strict=True)
            ]
        return [*bins, ("missing", None, None, None)]

    def details(self, feature):
        return [
            dict(
                feature=feature,
                bin=i,
                kind=kind,
                lower=lo,
                upper=hi,
                label=label,
                is_missing=kind == "missing",
                is_unseen=kind == "unseen",
            )
            for i, (kind, lo, hi, label) in enumerate(self.labels())
        ]


def result(
    definitions,
    summaries,
    grouped,
    details,
    n_bins,
    max_psi,
    smoothing,
    keys,
    require_all,
    **params,
):
    rows = []
    for feature, bins in definitions.items():
        row = dict(summaries[feature])
        passed = row["psi"] <= max_psi
        rows.append(
            {
                **row,
                "feature": feature,
                "global_pass": passed,
                "selected": bool(
                    passed and (not require_all or row["all_groups_pass"])
                ),
                "requested_n_bins": n_bins,
                "effective_n_bins": len(bins.labels()),
                "status": bins.status,
            }
        )
    return SelectionResult(
        rows,
        "distribution_stability",
        {
            "n_bins": n_bins,
            "max_psi": max_psi,
            "smoothing": smoothing,
            "group_by": keys,
            "require_all_groups": require_all,
            "category_limit": CATEGORY_LIMIT,
            "bin_definitions": {f: asdict(b) for f, b in definitions.items()},
            **params,
        },
        grouped_table=grouped,
        bin_details=details,
    )
