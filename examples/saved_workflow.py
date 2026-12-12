"""Train, reload, explain, and bundle a local binary classifier."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from brainmodelkit.pandas import (
    LogisticCalibrator,
    ModelExplainer,
    PredictionPipeline,
    ScoreAligner,
)
from brainmodelkit.persistence import ArtifactSpec, load_workflow, save_workflow
from brainmodelkit.training.pandas import train_model


def run(folder):
    frame = pd.DataFrame({"income": np.arange(60) % 7, "debt": np.arange(60) % 5})
    frame["target"] = ((frame.income > frame.debt) ^ (frame.index % 4 == 0)).astype(int)
    feature_cols = ["income", "debt"]
    df_train, df_calibration, df_oot = frame[:30], frame[30:45], frame[45:]
    trained = train_model(
        run_name="demo",  # Required (str): training run identifier.
        target_col="target",  # Required (str): binary target column (0/1).
        feature_cols=feature_cols,  # Required (list[str]): ordered predictors.
        df_train=df_train,  # Required (DataFrame): training population.
        df_oot=df_oot,  # Required (DataFrame): independent OOT population.
        # Optional (str): classifier. Default="logistic_regression".
        model="logistic_regression",
        # Optional (str): folder, mlflow or none. Default="folder".
        save_model_to="folder",
        # Optional (str): folder serialization format. Default=None.
        model_format="joblib",
        # Optional (str): artifact directory. Default="training_runs".
        output_dir=folder,
    )
    direct = PredictionPipeline(
        model=trained,  # Required (TrainingResult): trained model.
    )
    held_out = direct.transform(
        df=df_calibration,  # Required (DataFrame): calibration population.
    )
    calibrator = LogisticCalibrator().fit(
        df=held_out,  # Required (DataFrame): input rows.
        # Optional (str): input score column. Default="score".
        input_col="event_probability",
        # Optional (str): binary target column (0/1). Default="target".
        target_col="target",
    )
    artifact = ArtifactSpec(
        path=trained.model_uri,  # Required (str | Path): artifact location.
        format="joblib",  # Required (str): artifact format.
    )
    workflow = PredictionPipeline(
        model=artifact,  # Required (ArtifactSpec): saved model to load.
        # Optional (LogisticCalibrator): fitted probability calibrator. Default=None.
        calibrator=calibrator,
        score_aligner=ScoreAligner(
            score_min=300,  # Optional (int): lower score bound. Default=0.0.
            score_max=850,  # Optional (int): upper score bound. Default=1000.0.
        ),  # Optional (ScoreAligner): business score mapping. Default=None.
    )
    scored = workflow.transform(
        df=df_oot,  # Required (DataFrame): evaluation population.
    )
    np.testing.assert_allclose(
        scored.event_probability,
        direct.predict(
            df=df_oot,  # Required (DataFrame): evaluation population.
        ),
    )
    bundle = Path(folder) / "workflow"
    save_workflow(
        path=bundle,  # Required (str or Path): artifact location.
        workflow=workflow,  # Required (PredictionPipeline): fitted prediction workflow.
        format="joblib",  # Optional (str): artifact format. Default=None.
    )
    restored = load_workflow(
        path=bundle,  # Required (str or Path): artifact location.
        format="joblib",  # Required (str): artifact format.
    )
    explanation = ModelExplainer(
        model=restored,  # Required (fitted model): predictor to explain or score.
        df_reference=df_train,  # Required (DataFrame): reference population.
        target="business_score",  # Optional (str): target. Default="raw".
        method="permutation",  # Optional (str): method. Default="optimized".
        max_background=8,  # Optional (int): reference sample limit. Default=100.
        max_evals=9,  # Optional (int): explanation evaluation budget. Default=501.
    )
    result = explanation.explain(
        df=scored.head(2),  # Required (DataFrame): input rows.
    )
    np.testing.assert_allclose(
        result.predictions, scored.business_score_unrounded.head(2)
    )
    print(result.to_frame())


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        run(directory)
