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
        # Name for this training or selection run.
        run_name="demo",  # Required: str. No default.
        # Binary label column (0/1 in these examples).
        target_col="target",  # Required: str. No default.
        # Unique predictor names in model input order.
        feature_cols=feature_cols,  # Required: sequence[str]. No default.
        # Labeled rows used for fitting.
        df_train=df_train,  # Required: DataFrame. No default.
        # Held-out labeled evaluation rows.
        df_oot=df_oot,  # Required: DataFrame. No default.
        # Estimator or supported algorithm. Type: str or estimator.
        model="logistic_regression",  # Optional. Default='logistic_regression'.
        # Artifact destination (folder, mlflow or none). Type: Literal['folder',
        # 'mlflow', 'none'].
        save_model_to="folder",  # Optional. Default="folder".
        # Folder serialization format.
        model_format="joblib",  # Optional: str | None. Default=None.
        # Parent directory for saved run artifacts.
        output_dir=folder,  # Optional: str. Default='training_runs'.
    )
    direct = PredictionPipeline(
        # Estimator or supported algorithm.
        model=trained,  # Required: fitted model or artifact. No default.
    )
    held_out = direct.transform(
        # Input rows for this operation.
        df=df_calibration,  # Required: pd.DataFrame. No default.
    )
    calibrator = LogisticCalibrator().fit(
        # Input rows for this operation.
        df=held_out,  # Required: pd.DataFrame. No default.
        # Input score or probability column.
        input_col="event_probability",  # Optional: str. Default='score'.
        # Binary label column (0/1 in these examples).
        target_col="target",  # Optional: str. Default='target'.
    )
    artifact = ArtifactSpec(
        path=trained.model_uri,  # Required: artifact location (str | Path). No default.
        format="joblib",  # Required: artifact serialization format (str). No default.
    )
    workflow = PredictionPipeline(
        # Estimator or supported algorithm.
        model=artifact,  # Required: fitted model or artifact. No default.
        # Optional fitted or manually specified LogisticCalibrator.
        calibrator=calibrator,  # Optional: LogisticCalibrator | None. Default=None.
        score_aligner=ScoreAligner(
            # Lower endpoint of score scale.
            score_min=300,  # Optional: float. Default=0.0.
            # Upper endpoint of score scale.
            score_max=850,  # Optional: float. Default=1000.0.
        ),  # Optional: score aligner (ScoreAligner | None). Default=None.
    )
    scored = workflow.transform(
        # Input rows for this operation.
        df=df_oot,  # Required: pd.DataFrame. No default.
    )
    np.testing.assert_allclose(
        scored.event_probability,
        direct.predict(
            df=df_oot,  # Required: frame (pd.DataFrame). No default.
        ),
    )
    bundle = Path(folder) / "workflow"
    save_workflow(
        # Artifact or configuration location.
        path=bundle,  # Required: str or Path. No default.
        # Fitted prediction workflow.
        workflow=workflow,  # Required: PredictionPipeline. No default.
        # Explicit serialization format. Use the format written by the saving operation.
        format="joblib",  # Optional: str. Default=None.
    )
    restored = load_workflow(
        # Artifact or configuration location.
        path=bundle,  # Required: str or Path. No default.
        # Explicit serialization format. Use the format written by the saving operation.
        format="joblib",  # Required: str. No default.
    )
    explanation = ModelExplainer(
        # Estimator or supported algorithm.
        model=restored,  # Required: fitted model or artifact. No default.
        df_reference=df_train,  # Required: background (pd.DataFrame). No default.
        target="business_score",  # Optional: target (str). Default='raw'.
        method="permutation",  # Optional: method (str). Default='optimized'.
        # Maximum number of sampled reference rows.
        max_background=8,  # Optional: int. Default=100.
        # Evaluation budget for permutation explanations.
        max_evals=9,  # Optional: int. Default=501.
    )
    result = explanation.explain(
        # Input rows for this operation.
        df=scored.head(2),  # Required: pd.DataFrame. No default.
    )
    np.testing.assert_allclose(
        result.predictions, scored.business_score_unrounded.head(2)
    )
    print(result.to_frame())


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        run(directory)
