"""Public keyword contracts shared by both DataFrame backends."""

from importlib import import_module
from inspect import signature

import pytest


@pytest.mark.parametrize("backend", ["pandas", "pyspark"])
@pytest.mark.parametrize(
    "module,entry_point", [("training", "train_model"), ("optimization", "optimize")]
)
def test_population_keywords(backend, module, entry_point):
    pytest.importorskip(backend)
    api = getattr(import_module(f"brainmodelkit.{module}.{backend}"), entry_point)
    parameters = signature(api)
    inputs = dict(
        df_train=object(), df_oot=object(), target_col="target", feature_cols=["income"]
    )
    if module == "training":
        inputs["run_name"] = "final"
    else:
        inputs.update(
            model="logistic_regression",
            search_space={"C" if backend == "pandas" else "regParam": [0.1, 1.0]},
        )
    assert parameters.bind(**inputs).arguments["df_train"] is inputs["df_train"]
    for old, new in (("train_df", "df_train"), ("oot_df", "df_oot")):
        obsolete = inputs.copy()
        obsolete[old] = obsolete.pop(new)
        with pytest.raises(TypeError):
            parameters.bind(**obsolete)


@pytest.mark.parametrize("backend", ["pandas", "pyspark"])
def test_temporal_population_keywords(backend):
    pytest.importorskip(backend)
    temporal = import_module(f"brainmodelkit.{backend}.temporal")
    frame = object()
    signature(temporal.simulate_bureau_history).bind(
        df_customers=frame,
        entity_cols=["account"],
        initial_date="2025-01-01",
        final_date="2025-12-31",
    )
    signature(temporal.temporal_features).bind(
        df_spine=frame,
        df_history=frame,
        entity_cols=["account"],
        score_cols=["balance"],
    )


@pytest.mark.parametrize("backend", ["pandas", "pyspark"])
def test_reference_population_keyword(backend):
    pytest.importorskip(backend)
    explainer = import_module(f"brainmodelkit.explainability.{backend}").ModelExplainer
    params = signature(explainer)
    params.bind(model=object(), df_reference=object(), key_cols=["account"])
    assert "background" not in params.parameters


def test_workflow_frame_keywords():
    pytest.importorskip("pandas")
    from brainmodelkit.persistence import save_workflow
    from brainmodelkit.prediction.pandas import PredictionPipeline

    signature(save_workflow).bind(
        path="bundle", workflow=object(), df_reference=object()
    )
    signature(PredictionPipeline.predict).bind(self=object(), df=object())
    assert "background" not in signature(save_workflow).parameters
    assert "frame" not in signature(PredictionPipeline.predict).parameters


def test_spark_explanation_result_keyword():
    pytest.importorskip("pyspark")
    from brainmodelkit.explainability.pyspark import ExplanationResult

    frame = object()
    result = ExplanationResult(df_explanations=frame, metadata={}, features=[], keys=[])
    assert result.to_frame() is frame
