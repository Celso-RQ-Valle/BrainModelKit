"""Pandas-native feature selection and RFE with OOT evaluation.

Usage, method algorithms, parameters, and examples:
https://github.com/Celso-RQ-Valle/BrainModelKit/blob/main/docs/feature_selection.md
"""

from brainmodelkit.training.pandas import train_model

from ._common import RFEResult, run_rfe
from ._pandas_distribution import distribution_stability
from ._pandas_model import (
    feature_importance_selection,
    l1_selection,
    permutation_importance_selection,
)
from ._pandas_quality import cardinality, completeness, variance_filter
from ._pandas_statistics import (
    anova,
    chi_square,
    correlation_filter,
    information_value,
    mutual_information,
)
from ._pandas_wrappers import boruta, rfecv, sequential_selection, stability_selection

__all__ = [
    "anova",
    "boruta",
    "cardinality",
    "chi_square",
    "completeness",
    "correlation_filter",
    "distribution_stability",
    "feature_importance_selection",
    "information_value",
    "l1_selection",
    "mutual_information",
    "permutation_importance_selection",
    "rfe",
    "rfecv",
    "sequential_selection",
    "stability_selection",
    "variance_filter",
]


def rfe(
    run_name,
    target_col,
    df_train,
    df_oot,
    feature_cols=None,
    model="logistic_regression",
    *,
    step=1,
    n_feat_final=1,
    model_params=None,
    output_dir="feature_selection_runs",
    df_scoring=None,
    mlflow_logging=False,
    signature=False,
    save_model_to=None,
) -> RFEResult:
    """Refit after removing the least important features, ending at n_feat_final.

    Supports logistic_regression, random_forest, gradient_boosting, lightgbm,
    or cloneable classifiers with predict_proba and native feature_importances_
    or coef_. Importance is ranked by absolute magnitude; ties remove earlier
    input columns first. Retained feature order is preserved. Scale features
    before using coefficient magnitudes when their units differ.
    Omitted feature_cols selects columns starting with ``feat_``.
    OOT metrics are diagnostic only and do not choose the subset.
    Each fitted subset gets a training report under a unique output directory.
    Only the final fit scores df_scoring. Returns selected_features, the final
    training_result, history and output_dir. Inputs and estimators are not mutated.
    Custom models must expose one finite importance per input feature.

    With save_model_to="none", only the RFE history and selected-feature JSON
    files are written. The final fitted model remains available in memory.

    Usage
    -----
    Use df_train and df_validation (pandas.DataFrame) with columns 'income', 'age'.
    Include a non-null target column named target with both 0 and 1. Use held-out
    development rows for df_validation.
    Import `brainmodelkit.feature_selection.pandas` as `fs`, then call:

        result = fs.rfe(
            # Name for this training or selection run.
            run_name="demo",  # Required: str. No default.
            # Binary label column (0/1 in these examples).
            target_col="target",  # Required: str. No default.
            # Labeled rows used for fitting.
            df_train=df_train,  # Required: DataFrame. No default.
            # Held-out labeled evaluation rows.
            df_oot=df_validation,  # Required: DataFrame. No default.
            # Unique predictor names in model input order.
            feature_cols=["income", "age"],  # Optional: sequence[str]. Default=None.
            # Number of predictors to retain.
            n_feat_final=1,  # Optional: int. Default=1.
        )
        print(result.selected_features)

    Parameters, return fields, algorithm, assumptions, and complete examples:
    https://github.com/Celso-RQ-Valle/BrainModelKit/blob/main/docs/feature_selection/rfe.md
    """
    return run_rfe(
        train_model,
        run_name,
        target_col,
        feature_cols,
        df_train,
        df_oot,
        model,
        step,
        n_feat_final,
        model_params,
        output_dir,
        df_scoring,
        mlflow_logging,
        signature,
        save_model_to=save_model_to,
    )
