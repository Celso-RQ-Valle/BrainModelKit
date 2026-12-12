"""Run: python examples/probability_workflow_pandas.py --output probability_artifacts.

Install brainmodelkit[pandas,explainability,plots]. All data are synthetic.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from brainmodelkit.calibration.pandas import LogisticCalibrator, compare_calibration
from brainmodelkit.explainability.pandas import ModelExplainer, PredictionPipeline
from brainmodelkit.scoring.pandas import ScoreAligner
from brainmodelkit.training.pandas import train_model


def main(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    n = 2000
    data = pd.DataFrame(
        {
            "income": rng.lognormal(10, 0.5, n),
            "utilization": rng.uniform(0, 1, n),
            "late_payments": rng.poisson(1, n).astype(float),
        }
    )
    feature_cols = list(data)
    probability = 1 / (
        1
        + np.exp(
            -(
                -2
                + 2 * data.utilization
                + 0.4 * data.late_payments
                - 0.00001 * data.income
            )
        )
    )
    data["default_flag"] = rng.binomial(1, probability)
    data["customer_id"] = np.arange(n)
    data["month"] = 1
    df_train, df_validation, df_calibration, df_test = (
        data.iloc[a:b].copy()
        for a, b in [(0, 1000), (1000, 1200), (1200, 1600), (1600, 2000)]
    )
    trained = train_model(
        # Name for this training or selection run.
        run_name="credit_probability",  # Required: str. No default.
        # Binary label column (0/1 in these examples).
        target_col="default_flag",  # Required: str. No default.
        # Unique predictor names in model input order.
        feature_cols=feature_cols,  # Required: sequence[str]. No default.
        # Labeled rows used for fitting.
        df_train=df_train,  # Required: DataFrame. No default.
        # Held-out labeled evaluation rows.
        df_oot=df_validation,  # Required: DataFrame. No default.
        # Estimator or supported algorithm. Type: str or estimator.
        model=make_pipeline(
            StandardScaler(), LogisticRegression()
        ),  # Optional. Default='logistic_regression'.
        # Artifact destination (folder, mlflow or none). Type: Literal['folder',
        # 'mlflow', 'none'].
        save_model_to="none",  # Optional. Default="folder".
    )
    # Fitting sees only held-out calibration predictions. OOF predictions could
    # replace this set; never fit calibration on in-sample training predictions.
    base = PredictionPipeline(
        # Estimator or supported algorithm.
        model=trained,  # Required: fitted model or artifact. No default.
        # Unique predictor names in model input order.
        feature_cols=feature_cols,  # Optional: list[str] | None. Default=None.
    )
    cal_predictions = base.transform(
        # Input rows for this operation.
        df=df_calibration,  # Required: pd.DataFrame. No default.
    )
    fitted = LogisticCalibrator(
        # Ordered feature names recorded with this configuration.
        feature_order=feature_cols,  # Optional: list[str]. Default=[].
    ).fit(
        # Input rows for this operation.
        df=cal_predictions,  # Required: pd.DataFrame. No default.
        # Input score or probability column.
        input_col="event_probability",  # Optional: str. Default='score'.
        # Binary label column (0/1 in these examples).
        target_col="default_flag",  # Optional: str. Default='target'.
    )
    manual = LogisticCalibrator(
        # Intercept of the logistic calibration equation.
        intercept=-0.1,  # Optional: float | None. Default=None.
        # Multiplier applied to the transformed input in the calibration equation.
        slope=0.9,  # Optional: float | None. Default=None.
        # Ordered feature names recorded with this configuration.
        feature_order=feature_cols,  # Optional: list[str]. Default=[].
    )
    print(
        "Manual parameters are a transformation, not proof of calibration:",
        manual.to_dict(),
    )
    aligner = ScoreAligner(
        # Number of decimal places for displayed scores.
        decimals=0,  # Optional: int | None. Default=None.
        # Ordered feature names recorded with this configuration.
        feature_order=feature_cols,  # Optional: list[str]. Default=[].
    )
    workflow = PredictionPipeline(
        # Estimator or supported algorithm.
        model=trained,  # Required: fitted model or artifact. No default.
        # Unique predictor names in model input order.
        feature_cols=feature_cols,  # Optional: list[str] | None. Default=None.
        # Optional fitted or manually specified LogisticCalibrator.
        calibrator=fitted,  # Optional: LogisticCalibrator | None. Default=None.
        # Optional ScoreAligner defining the fixed display scale.
        score_aligner=aligner,  # Optional: ScoreAligner | None. Default=None.
    )
    # Final evaluation is used only after all choices above are frozen.
    df_predictions = workflow.transform(
        # Input rows for this operation.
        df=df_test,  # Required: pd.DataFrame. No default.
    )
    reports = compare_calibration(
        # Input rows for this operation.
        df=df_predictions,  # Required: pd.DataFrame. No default.
        # Probability column before calibration.
        before_col="event_probability",  # Required: str. No default.
        # Probability column after calibration.
        after_col="calibrated_event_probability",  # Required: str. No default.
        # Binary label column (0/1 in these examples).
        target_col="default_flag",  # Optional: str. Default='target'.
    )
    print(
        {
            name: {k: v for k, v in report.items() if k != "reliability"}
            for name, report in reports.items()
        }
    )
    print(
        df_predictions[
            [
                "customer_id",
                "event_probability",
                "calibrated_event_probability",
                "business_score",
            ]
        ].head()
    )
    # Complementary input produces the same business score; custom scale is fixed.
    complementary = ScoreAligner(
        # Probability orientation: event or non_event.
        input_probability="non_event",  # Optional: str. Default='event'.
    ).transform(
        # Input rows for this operation.
        df=df_predictions,  # Required: pd.DataFrame. No default.
        # Input score or probability column.
        input_col="calibrated_non_event_probability",  # Optional: str. Default='score'.
        # Destination column name.
        output_col="complement_score",  # Optional: str. Default='business_score'.
    )
    np.testing.assert_allclose(
        complementary.complement_score, df_predictions.business_score_unrounded
    )
    custom = ScoreAligner(
        score_min=300,  # Optional: lower endpoint of score scale (float). Default=0.0.
        # Upper endpoint of score scale.
        score_max=850,  # Optional: float. Default=1000.0.
    ).transform(
        # Input rows for this operation.
        df=df_predictions,  # Required: pd.DataFrame. No default.
        # Input score or probability column.
        input_col="calibrated_event_probability",  # Optional: str. Default='score'.
        # Destination column name.
        output_col="custom_score",  # Optional: str. Default='business_score'.
    )
    print(custom[["business_score", "custom_score"]].head())
    df_reference = df_train[feature_cols].sample(20, random_state=42)
    df_reference.to_json(output / "reference.json", orient="table", index=False)
    dictionary = {
        "income": {
            "display_name": "Annual income",
            "units": "currency",
            "description": "Synthetic annual income",
            "group": "capacity",
        },
        "utilization": {"display_name": "Credit utilization", "group": "usage"},
    }
    for target in ("calibrated_event_probability", "business_score"):
        explainer = ModelExplainer(
            # Estimator or supported algorithm.
            model=workflow,  # Required: fitted model or artifact. No default.
            # Background.
            df_reference=df_reference,  # Required: pd.DataFrame. No default.
            target=target,  # Optional: target (str). Default='raw'.
            method="permutation",  # Optional: method (str). Default='optimized'.
            # Entity identifier column names. Type: list[str] | None.
            key_cols=["customer_id", "month"],  # Optional. Default=None.
            # Maximum number of sampled reference rows.
            max_background=20,  # Optional: int. Default=100.
            # Evaluation budget for permutation explanations.
            max_evals=35,  # Optional: int. Default=501.
            # Identifier recorded for the explanation reference dataset. Type: str |
            # None.
            reference_id="synthetic-credit-training-v1",  # Optional. Default=None.
            # Predictor metadata keyed by original column name.
            feature_dictionary=dictionary,  # Optional: dict | None. Default=None.
        )
        explanation = explainer.explain(
            # Input rows for this operation. Type: pd.DataFrame.
            df=df_test[["customer_id", "month", *feature_cols]].head(
                3
            ),  # Required. No default.
        )
        print(
            explanation.summary(
                # Zero-based observation index within the local result.
                observation=0,  # Optional: int. Default=0.
            )
        )
        explanation.to_frame().to_csv(
            output / f"{target}_explanations.csv", index=False
        )
        (output / f"{target}_metadata.json").write_text(
            json.dumps(explanation.metadata, indent=2), encoding="utf-8"
        )
    fitted.save(
        # Artifact location.
        path=output / "calibration.json",  # Required: str | Path. No default.
    )
    aligner.save(
        # Artifact location.
        path=output / "scoring.json",  # Required: str | Path. No default.
    )
    restored = PredictionPipeline(
        # Estimator or supported algorithm.
        model=trained,  # Required: fitted model or artifact. No default.
        # Unique predictor names in model input order.
        feature_cols=feature_cols,  # Optional: list[str] | None. Default=None.
        calibrator=LogisticCalibrator.load(
            # Artifact location.
            path=output / "calibration.json",  # Required: str | Path. No default.
        ),  # Optional: calibrator (LogisticCalibrator | None). Default=None.
        score_aligner=ScoreAligner.load(
            # Artifact location.
            path=output / "scoring.json",  # Required: str | Path. No default.
        ),  # Optional: score aligner (ScoreAligner | None). Default=None.
    )
    np.testing.assert_allclose(
        restored.transform(
            # Input rows for this operation.
            df=df_test,  # Required: pd.DataFrame. No default.
        ).business_score,
        df_predictions.business_score,
    )
    print("Saved portable configurations and explanations to", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("probability_artifacts"))
    main(parser.parse_args().output)
