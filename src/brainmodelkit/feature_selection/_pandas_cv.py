"""Reusable, validated classification folds for pandas subset searches."""

from numbers import Integral

import numpy as np
from joblib import Parallel, delayed, effective_n_jobs
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    check_scoring,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold


def _indices(values, size, label):
    values = np.asarray(values)
    if values.ndim != 1:
        raise ValueError(f"{label} indices must be one-dimensional")
    if values.dtype.kind == "b" and len(values) == size:
        values = np.flatnonzero(values)
    if not len(values):
        raise ValueError(f"{label} is empty")
    if values.dtype.kind not in "iu" or values.min() < 0 or values.max() >= size:
        raise ValueError(f"{label} requires in-range integer indices")
    return values.copy()


def _fold_score(model, scorer, x, y, fold, train, valid):
    try:
        fitted = clone(model).fit(x.iloc[train], y.iloc[train])
    except Exception as exc:
        raise ValueError(f"Fold {fold} training failed: {exc}") from exc
    try:
        value = float(scorer(fitted, x.iloc[valid], y.iloc[valid]))
    except Exception as exc:
        raise ValueError(f"Fold {fold} validation scoring failed: {exc}") from exc
    if not np.isfinite(value):
        raise ValueError(f"Fold {fold} validation score must be finite")
    return value


class SubsetCV:
    """Prepare the scorer and splits before the first candidate is fitted."""

    def __init__(self, model, scoring, cv, n_jobs, seed, x, y):
        if n_jobs is not None and (
            isinstance(n_jobs, bool) or not isinstance(n_jobs, Integral) or n_jobs == 0
        ):
            raise ValueError("n_jobs must be None or a nonzero integer")
        self.model = model
        self.scorer = check_scoring(model, scoring=scoring)
        metric = getattr(self.scorer, "_score_func", None)
        ranking = metric in (roc_auc_score, average_precision_score)
        classes = y.nunique()
        scorer_options = getattr(self.scorer, "_kwargs", {})
        if (
            classes > 2
            and metric is roc_auc_score
            and scorer_options.get("multi_class", "raise") == "raise"
        ):
            raise ValueError("Multiclass ROC AUC requires an OVR or OVO scorer")
        needs_two_training_classes = isinstance(
            model, (LogisticRegression, GradientBoostingClassifier)
        )
        if isinstance(cv, Integral):
            if cv < 2:
                raise ValueError("cv must be >= 2")
            cv = StratifiedKFold(cv, shuffle=True, random_state=seed)
        if hasattr(cv, "split") and not isinstance(cv, str):
            splits = cv.split(x, y)
        else:
            try:
                splits = iter(cv)
            except TypeError as exc:
                raise ValueError(
                    "cv requires a fold count, splitter or split iterable"
                ) from exc
        self.splits = []
        for fold, split in enumerate(splits):
            try:
                train, valid = split
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f"Fold {fold} requires training and validation indices"
                ) from exc
            train = _indices(train, len(y), f"Fold {fold} training")
            valid = _indices(valid, len(y), f"Fold {fold} validation")
            if np.intersect1d(train, valid).size:
                raise ValueError(f"Fold {fold} training and validation subsets overlap")
            train_classes = set(y.iloc[train])
            valid_classes = set(y.iloc[valid])
            if needs_two_training_classes and len(train_classes) < 2:
                raise ValueError(
                    f"Fold {fold} training requires at least two target classes"
                )
            if (
                metric is log_loss
                and scorer_options.get("labels") is None
                and (len(valid_classes) < 2 or valid_classes != train_classes)
            ):
                raise ValueError(
                    f"Fold {fold} validation log loss requires the training classes"
                )
            if ranking and classes == 2:
                for name, labels in (
                    ("training", train_classes),
                    ("validation", valid_classes),
                ):
                    if len(labels) != 2:
                        raise ValueError(
                            f"Fold {fold} {name} must contain both target classes"
                        )
            elif (
                metric is roc_auc_score
                and scorer_options.get("labels") is None
                and train_classes != valid_classes
            ):
                raise ValueError(
                    f"Fold {fold} validation AUC requires the training classes"
                )
            self.splits.append((train, valid))
        if not self.splits:
            raise ValueError("cv produced no folds")
        if hasattr(cv, "get_n_splits"):
            expected = cv.get_n_splits(x, y)
            if len(self.splits) != expected:
                raise ValueError(
                    f"cv declared {expected} folds but yielded {len(self.splits)}"
                )
        self.n_jobs = min(effective_n_jobs(n_jobs), len(self.splits))
        if self.n_jobs > 1:
            self.model = clone(model).set_params(
                **{
                    key: 1
                    for key in model.get_params()
                    if key.split("__")[-1] == "n_jobs"
                }
            )
        self.y = y

    def scores(self, x):
        return Parallel(n_jobs=self.n_jobs)(
            delayed(_fold_score)(self.model, self.scorer, x, self.y, fold, train, valid)
            for fold, (train, valid) in enumerate(self.splits)
        )
