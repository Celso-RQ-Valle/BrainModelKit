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
        run_name="credit_probability",  # Required (str): training run identifier.
        target_col="default_flag",  # Required (str): binary target column (0/1).
        feature_cols=feature_cols,  # Required (list[str]): ordered predictors.
        df_train=df_train,  # Required (DataFrame): training population.
        df_oot=df_validation,  # Required (DataFrame): development validation rows.
        model=make_pipeline(
            StandardScaler(), LogisticRegression()
        ),  # Optional (estimator): estimator. Default="logistic_regression".
        # Optional (str): folder, mlflow or none. Default="folder".
        save_model_to="none",
    )
    # Fitting sees only held-out calibration predictions. OOF predictions could
    # replace this set; never fit calibration on in-sample training predictions.
    base = PredictionPipeline(
        model=trained,  # Required (TrainingResult): trained model.
        # Optional (list[str]): ordered predictors. Default=None.
        feature_cols=feature_cols,
    )
    cal_predictions = base.transform(
        df=df_calibration,  # Required (DataFrame): calibration population.
    )
    fitted = LogisticCalibrator(
        # Optional (list[str]): ordered feature names recorded with this configuration.
        # Default=[].
        feature_order=feature_cols,
    ).fit(
        df=cal_predictions,  # Required (DataFrame): input rows.
        # Optional (str): input score column. Default="score".
        input_col="event_probability",
        # Optional (str): binary target column (0/1). Default="target".
        target_col="default_flag",
    )
    manual = LogisticCalibrator(
        intercept=-0.1,  # Optional (float): calibration intercept. Default=None.
        slope=0.9,  # Optional (float): calibration slope. Default=None.
        # Optional (list[str]): ordered feature names recorded with this configuration.
        # Default=[].
        feature_order=feature_cols,
    )
    print(
        "Manual parameters are a transformation, not proof of calibration:",
        manual.to_dict(),
    )
    aligner = ScoreAligner(
        # Optional (int): number of decimal places for displayed scores. Default=None.
        decimals=0,
        # Optional (list[str]): ordered feature names recorded with this configuration.
        # Default=[].
        feature_order=feature_cols,
    )
    workflow = PredictionPipeline(
        model=trained,  # Required (TrainingResult): trained model.
        # Optional (list[str]): ordered predictors. Default=None.
        feature_cols=feature_cols,
        # Optional (LogisticCalibrator): fitted probability calibrator. Default=None.
        calibrator=fitted,
        # Optional (ScoreAligner): business score mapping. Default=None.
        score_aligner=aligner,
    )
    # Final evaluation is used only after all choices above are frozen.
    df_predictions = workflow.transform(
        df=df_test,  # Required (DataFrame): input rows.
    )
    reports = compare_calibration(
        df=df_predictions,  # Required (DataFrame): scored observations.
        # Required (str): probability column before calibration.
        before_col="event_probability",
        # Required (str): probability column after calibration.
        after_col="calibrated_event_probability",
        # Optional (str): binary target column (0/1). Default="target".
        target_col="default_flag",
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
        # Optional (str): probability orientation: event or non_event. Default="event".
        input_probability="non_event",
    ).transform(
        df=df_predictions,  # Required (DataFrame): scored observations.
        # Optional (str): input score column. Default="score".
        input_col="calibrated_non_event_probability",
        # Optional (str): output column. Default="business_score".
        output_col="complement_score",
    )
    np.testing.assert_allclose(
        complementary.complement_score, df_predictions.business_score_unrounded
    )
    custom = ScoreAligner(
        score_min=300,  # Optional (int): lower score bound. Default=0.0.
        score_max=850,  # Optional (int): upper score bound. Default=1000.0.
    ).transform(
        df=df_predictions,  # Required (DataFrame): scored observations.
        # Optional (str): input score column. Default="score".
        input_col="calibrated_event_probability",
        # Optional (str): output column. Default="business_score".
        output_col="custom_score",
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
            model=workflow,  # Required (PredictionPipeline): pipeline to explain.
            df_reference=df_reference,  # Required (DataFrame): reference population.
            target=target,  # Optional (str): target. Default="raw".
            method="permutation",  # Optional (str): method. Default="optimized".
            # Optional (list[str]): identifier columns. Default=None.
            key_cols=["customer_id", "month"],
            max_background=20,  # Optional (int): reference sample limit. Default=100.
            max_evals=35,  # Optional (int): explanation evaluation budget. Default=501.
            # Optional (str): identifier recorded for the explanation reference dataset.
            # Default=None.
            reference_id="synthetic-credit-training-v1",
            # Optional (dict): predictor metadata keyed by original column name.
            # Default=None.
            feature_dictionary=dictionary,
        )
        explanation = explainer.explain(
            df=df_test[["customer_id", "month", *feature_cols]].head(
                3
            ),  # Required (DataFrame): input rows.
        )
        print(
            explanation.summary(
                # Optional (int): zero-based observation index within the local result.
                # Default=0.
                observation=0,
            )
        )
        explanation.to_frame().to_csv(
            output / f"{target}_explanations.csv", index=False
        )
        (output / f"{target}_metadata.json").write_text(
            json.dumps(explanation.metadata, indent=2), encoding="utf-8"
        )
    fitted.save(
        path=output / "calibration.json",  # Required (str | Path): artifact location.
    )
    aligner.save(
        path=output / "scoring.json",  # Required (str | Path): artifact location.
    )
    restored = PredictionPipeline(
        model=trained,  # Required (TrainingResult): trained model.
        # Optional (list[str]): ordered predictors. Default=None.
        feature_cols=feature_cols,
        # Optional (LogisticCalibrator): fitted probability calibrator. Default=None.
        calibrator=LogisticCalibrator.load(
            # Required (str | Path): artifact location.
            path=output / "calibration.json",
        ),
        score_aligner=ScoreAligner.load(
            path=output / "scoring.json",  # Required (str | Path): artifact location.
        ),  # Optional (ScoreAligner): business score mapping. Default=None.
    )
    np.testing.assert_allclose(
        restored.transform(
            df=df_test,  # Required (DataFrame): input rows.
        ).business_score,
        df_predictions.business_score,
    )
    print("Saved portable configurations and explanations to", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("probability_artifacts"))
    main(parser.parse_args().output)
