from __future__ import annotations

import math
import shutil
import sys

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts" / "modeling"),
)

from reference_inference import (
    EXPECTED_REGISTRY_DIGEST,
    MODEL_SPECS,
    RELEASE_DIR,
    ReferenceInferenceEngine,
    ReferenceInferenceError,
    InvalidReferenceInputError,
    InvalidReferenceOutputError,
)

from validate_reference_inference import (
    build_fixture,
    snapshot_release,
    assess_reference_inference,
)


MODEL_IDS = tuple(MODEL_SPECS)


@pytest.fixture(scope="module", params=MODEL_IDS)
def engine(request):

    return ReferenceInferenceEngine(
        model_id=request.param
    )


@pytest.fixture(scope="module")
def selected_engine():

    return ReferenceInferenceEngine()


@pytest.fixture
def feature_set(engine):

    return build_fixture(engine)


def test_selected_model(selected_engine):

    assert selected_engine.model_id == (
        "c4-reference-logistic"
    )


def test_feature_inventory(engine):

    assert len(engine.feature_names) == 12

    assert len(set(engine.feature_names)) == 12


def test_defensive_feature_definitions(engine):

    definitions = engine.feature_definitions

    definitions[0]["name"] = "modified"

    assert (
        engine.feature_definitions[0]["name"]
        != "modified"
    )


def test_complete_input(engine, feature_set):

    result = engine.predict(feature_set)

    assert result.prediction_status == "generated"

    assert result.probability is not None

    assert 0 <= result.probability <= 1

    assert result.trained_model_executed is True

    assert result.availability_mask == (1,) * 12

    assert result.imputed_feature_names == ()

    assert result.target_id == "REF-TARGET001"

    assert result.registry_digest == (
        EXPECTED_REGISTRY_DIGEST
    )


def test_partial_input(engine):

    fixture = build_fixture(
        engine,
        missing_indices=(1, 4, 8),
    )

    result = engine.predict(fixture)

    assert result.prediction_status == "generated"

    assert result.probability is not None

    assert sum(result.availability_mask) == 9

    assert result.imputed_feature_names == tuple(
        engine.feature_names[index]
        for index in (1, 4, 8)
    )


def test_single_available_feature(engine):

    fixture = build_fixture(
        engine,
        missing_indices=range(1, 12),
    )

    result = engine.predict(fixture)

    assert result.prediction_status == "generated"

    assert result.probability is not None

    assert sum(result.availability_mask) == 1

    assert len(result.imputed_feature_names) == 11


def test_all_missing_input(engine, monkeypatch):

    fixture = build_fixture(
        engine,
        missing_indices=range(12),
    )

    def unexpected_execution(*args, **kwargs):

        pytest.fail(
            "All-missing input triggered model execution."
        )

    monkeypatch.setattr(
        engine,
        "_predict_probability",
        unexpected_execution,
    )

    result = engine.predict(fixture)

    assert result.prediction_status == (
        "insufficient_input"
    )

    assert result.probability is None

    assert result.trained_model_executed is False

    assert result.availability_mask == (0,) * 12

    assert result.imputed_feature_names == ()


def test_deterministic_inference(engine, feature_set):

    first = engine.predict(feature_set)

    second = engine.predict(feature_set)

    assert first == second


def test_input_preservation(engine, feature_set):

    original = deepcopy(feature_set)

    engine.predict(feature_set)

    assert feature_set == original


def test_research_provenance(engine, feature_set):

    result = engine.predict(feature_set)

    assert result.prediction_origin == (
        "reference_model"
    )

    assert result.data_origin == "synthetic"

    assert result.score_semantics == "probability"

    assert result.calibration_status == (
        "not_evaluated"
    )

    assert result.is_clinical_assessment is False


@pytest.mark.parametrize(
    "field, invalid",
    [
        ("feature_schema_id", "c4-demo-features"),
        ("feature_schema_version", "9.0.0"),
        ("data_origin", "external"),
        ("is_clinical_assessment", True),
        ("is_clinical_assessment", 0),
    ],
)
def test_incompatible_metadata(
    engine,
    feature_set,
    field,
    invalid,
):

    feature_set[field] = invalid

    with pytest.raises(InvalidReferenceInputError):

        engine.predict(feature_set)


def test_feature_order_mismatch(engine, feature_set):

    feature_set["feature_order"].reverse()

    with pytest.raises(InvalidReferenceInputError):

        engine.predict(feature_set)


def test_feature_record_order_mismatch(engine, feature_set):

    feature_set["features"].reverse()

    with pytest.raises(InvalidReferenceInputError):

        engine.predict(feature_set)


def test_missing_feature_record(engine, feature_set):

    feature_set["features"].pop()

    with pytest.raises(InvalidReferenceInputError):

        engine.predict(feature_set)


def test_additional_feature_record(engine, feature_set):

    feature_set["features"].append(
        deepcopy(feature_set["features"][0])
    )

    with pytest.raises(InvalidReferenceInputError):

        engine.predict(feature_set)


def test_unknown_feature_name(engine, feature_set):

    feature_set["features"][0]["feature_name"] = (
        "unexpected_feature"
    )

    with pytest.raises(InvalidReferenceInputError):

        engine.predict(feature_set)


def test_modality_mismatch(engine, feature_set):

    feature_set["features"][0]["modality"] = (
        "invalid_modality"
    )

    with pytest.raises(InvalidReferenceInputError):

        engine.predict(feature_set)


def test_unit_mismatch(engine, feature_set):

    feature_set["features"][0]["unit"] = (
        "incorrect_unit"
    )

    with pytest.raises(InvalidReferenceInputError):

        engine.predict(feature_set)


def test_external_feature_rejection(engine, feature_set):

    feature_set["features"][0]["data_origin"] = (
        "external"
    )

    with pytest.raises(InvalidReferenceInputError):

        engine.predict(feature_set)


@pytest.mark.parametrize(
    "invalid",
    [
        True,
        False,
        "0.5",
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_numeric_value(
    engine,
    feature_set,
    invalid,
):

    feature_set["features"][0]["value"] = invalid

    with pytest.raises(InvalidReferenceInputError):

        engine.predict(feature_set)


@pytest.mark.parametrize(
    "side",
    ["minimum", "maximum"],
)
def test_out_of_range_value(
    engine,
    feature_set,
    side,
):

    definition = engine.feature_definitions[0]

    feature_set["features"][0]["value"] = (
        definition["minimum"] - 0.01
        if side == "minimum"
        else definition["maximum"] + 0.01
    )

    with pytest.raises(InvalidReferenceInputError):

        engine.predict(feature_set)


def test_missing_feature_with_numeric_value(
    engine,
    feature_set,
):

    feature_set["features"][0][
        "value_status"
    ] = "missing"

    with pytest.raises(InvalidReferenceInputError):

        engine.predict(feature_set)


def test_unknown_feature_status(engine, feature_set):

    feature_set["features"][0][
        "value_status"
    ] = "unknown"

    with pytest.raises(InvalidReferenceInputError):

        engine.predict(feature_set)


def test_training_preprocessing_equivalence(engine):

    fixture = build_fixture(
        engine,
        missing_indices=(1, 4, 8),
    )

    values, mask = engine._validate_input(
        fixture
    )

    actual = engine._transform(values)

    parameters = engine._parameters

    expected = []

    for index, feature in enumerate(
        fixture["features"]
    ):

        value = feature["value"]

        if value is None:

            value = parameters[
                "imputation_medians"
            ][index]

        if engine._profile == "logistic_regression":

            value = (
                value
                - parameters["scaling_mean"][index]
            ) / parameters["scaling_scale"][index]

        expected.append(value)

    np.testing.assert_allclose(
        actual,
        np.asarray(expected).reshape(1, 12),
        rtol=1e-12,
        atol=1e-12,
    )

    assert sum(mask) == 9


def test_probability_equivalence(engine, feature_set):

    values, _ = engine._validate_input(
        feature_set
    )

    matrix = engine._transform(values)

    actual = engine.predict(
        feature_set
    ).probability

    if engine.model_id == "c4-reference-logistic":

        parameters = engine._estimator

        logit = parameters["intercept"]

        for value, coefficient in zip(
            matrix[0],
            parameters["coefficients"],
            strict=True,
        ):

            logit += value * coefficient

        # Numerically stable independent sigmoid.
        if logit >= 0:

            expected = 1 / (
                1 + math.exp(-logit)
            )

        else:

            exponential = math.exp(logit)

            expected = exponential / (
                1 + exponential
            )

    elif engine.model_id == "c4-reference-xgboost":

        import xgboost as xgb

        expected = float(
            engine._estimator.predict(
                xgb.DMatrix(matrix)
            )[0]
        )

    else:

        probabilities = (
            engine._estimator.predict_proba(matrix)
        )

        positive_index = list(
            engine._estimator.classes_
        ).index(1)

        expected = float(
            probabilities[0, positive_index]
        )

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-7,
        atol=1e-8,
    )


def test_no_automatic_fallback(
    engine,
    feature_set,
    monkeypatch,
):

    def failed_execution(*args, **kwargs):

        raise InvalidReferenceOutputError(
            "Injected inference failure."
        )

    monkeypatch.setattr(
        engine,
        "_predict_probability",
        failed_execution,
    )

    with pytest.raises(
        InvalidReferenceOutputError,
        match="Injected inference failure",
    ):

        engine.predict(feature_set)


def test_unknown_model_rejection():

    with pytest.raises(ReferenceInferenceError):

        ReferenceInferenceEngine(
            model_id="unknown-model"
        )


def test_unknown_version_rejection():

    with pytest.raises(ReferenceInferenceError):

        ReferenceInferenceEngine(
            model_version="9.0.0"
        )


def test_tampered_registry_rejection(tmp_path):

    copied_release = tmp_path / "v1.0.0"

    shutil.copytree(
        RELEASE_DIR,
        copied_release,
    )

    parameters_path = (
        copied_release
        / "preprocessing"
        / "preprocessing_parameters.json"
    )

    parameters_path.write_bytes(
        parameters_path.read_bytes()
        + b"\n"
    )

    with pytest.raises(ValueError):

        ReferenceInferenceEngine(
            release_dir=copied_release
        )


def test_registry_preservation(selected_engine):

    before = snapshot_release()

    selected_engine.predict(
        build_fixture(selected_engine)
    )

    assert snapshot_release() == before


def test_complete_inference_assessment():

    report = assess_reference_inference()

    assert report["registered_model_count"] == 4

    assert report["registry_preservation"] is True

    assert report["trained_model_execution_performed"]

    assert report["model_training_performed"] is False

    assert report["test_predictive_evaluation"] is False

    assert report["actual_explanation_generation"] is False

    assert report["automatic_fallback"] is False

    assert report["is_clinical_assessment"] is False

    assert report["overall_status"] == (
        "PASS_WITH_LIMITATIONS"
    )