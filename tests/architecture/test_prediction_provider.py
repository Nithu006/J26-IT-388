
import sys

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts" / "architecture"),
)


from prediction_provider import (
    INTERFACE_VERSION,
    PredictionProvider,
    PredictionRequest,
    PredictionResponse,
    ProviderDescriptor,
    ProviderConfigurationError,
    InvalidPredictionRequestError,
    ProviderUnavailableError,
    ProviderExecutionError,
    InvalidPredictionResponseError,
    validate_provider_descriptor,
    validate_prediction_request,
    validate_prediction_response,
    execute_prediction,
)

from validate_prediction_provider import (
    ValidationFixtureProvider,
    PREDICTION_EXAMPLE_PATH,
    FEATURE_EXAMPLE_PATH,
    OBSERVATION_EXAMPLE_PATH,
    CAPABILITY_EXAMPLE_PATH,
    load_json,
)


@pytest.fixture
def request_record():

    return PredictionRequest(
        request_id="TEST-REQ001",
        execution_mode="standalone",
        observation=load_json(
            OBSERVATION_EXAMPLE_PATH
        ),
        feature_set=load_json(
            FEATURE_EXAMPLE_PATH
        ),
    )


@pytest.fixture
def provider():

    return ValidationFixtureProvider(
        load_json(PREDICTION_EXAMPLE_PATH),
        load_json(CAPABILITY_EXAMPLE_PATH),
    )


@pytest.fixture
def descriptor(provider):

    return provider.describe()


@pytest.fixture
def response_record(
    provider,
    request_record,
):

    return provider.predict(
        request_record
    )


def test_interface_version():

    assert (
        INTERFACE_VERSION
        == "prediction-provider-v1.0.0"
    )


def test_abstract_provider_cannot_be_instantiated():

    with pytest.raises(TypeError):

        PredictionProvider()


def test_incomplete_provider_rejected():

    class IncompleteProvider(PredictionProvider):

        def is_available(self):
            return True

    with pytest.raises(TypeError):

        IncompleteProvider()


def test_valid_provider_descriptor(descriptor):

    assert (
        validate_provider_descriptor(descriptor)
        == []
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("provider_id", ""),
        ("provider_id", "   "),
        ("provider_version", ""),
        ("prediction_origin", "unknown"),
        ("supported_execution_modes", ()),
        (
            "supported_execution_modes",
            ("standalone", "unknown"),
        ),
        (
            "supported_execution_modes",
            ("standalone", "standalone"),
        ),
        (
            "supported_execution_modes",
            ["standalone"],
        ),
    ],
)
def test_invalid_provider_descriptor(
    descriptor,
    field,
    value,
):

    invalid = replace(
        descriptor,
        **{field: value},
    )

    assert validate_provider_descriptor(
        invalid
    )


def test_invalid_descriptor_type():

    assert validate_provider_descriptor(
        {}
    )


def test_external_provider_standalone_rejected(
    descriptor,
):

    invalid = replace(
        descriptor,
        prediction_origin="external_model",
    )

    assert validate_provider_descriptor(
        invalid
    )


@pytest.mark.parametrize(
    "origin",
    [
        "simulated",
        "reference_model",
    ],
)
def test_internal_provider_integrated_rejected(
    descriptor,
    origin,
):

    invalid = replace(
        descriptor,
        prediction_origin=origin,
        supported_execution_modes=(
            "integrated",
        ),
    )

    assert validate_provider_descriptor(
        invalid
    )


def test_reference_descriptor_accepted(
    descriptor,
):

    reference = replace(
        descriptor,
        prediction_origin="reference_model",
        supported_execution_modes=(
            "standalone",
            "hybrid",
        ),
    )

    assert (
        validate_provider_descriptor(reference)
        == []
    )


def test_external_descriptor_accepted(
    descriptor,
):

    external = replace(
        descriptor,
        prediction_origin="external_model",
        supported_execution_modes=(
            "hybrid",
            "integrated",
        ),
    )

    assert (
        validate_provider_descriptor(external)
        == []
    )


def test_valid_prediction_request(
    request_record,
    descriptor,
):

    assert validate_prediction_request(
        request_record,
        descriptor,
    ) == []


@pytest.mark.parametrize(
    "request_id",
    [
        "",
        "   ",
        None,
        123,
    ],
)
def test_invalid_request_id(
    request_record,
    descriptor,
    request_id,
):

    invalid = replace(
        request_record,
        request_id=request_id,
    )

    assert validate_prediction_request(
        invalid,
        descriptor,
    )


def test_invalid_request_type(
    descriptor,
):

    assert validate_prediction_request(
        {},
        descriptor,
    )


def test_unknown_execution_mode(
    request_record,
    descriptor,
):

    invalid = replace(
        request_record,
        execution_mode="unknown",
    )

    assert validate_prediction_request(
        invalid,
        descriptor,
    )


def test_unsupported_execution_mode(
    request_record,
    descriptor,
):

    invalid = replace(
        request_record,
        execution_mode="hybrid",
    )

    assert validate_prediction_request(
        invalid,
        descriptor,
    )


@pytest.mark.parametrize(
    "field",
    [
        "observation",
        "feature_set",
    ],
)
def test_invalid_request_record_type(
    request_record,
    descriptor,
    field,
):

    invalid = replace(
        request_record,
        **{field: None},
    )

    assert validate_prediction_request(
        invalid,
        descriptor,
    )


def test_invalid_observation_rejected(
    request_record,
    descriptor,
):

    request_record.observation[
        "participant_id"
    ] = "WRONG"

    assert validate_prediction_request(
        request_record,
        descriptor,
    )


def test_invalid_feature_set_rejected(
    request_record,
    descriptor,
):

    request_record.feature_set[
        "feature_order"
    ].reverse()

    assert validate_prediction_request(
        request_record,
        descriptor,
    )


def test_missing_feature_preserved(
    request_record,
    descriptor,
):

    assert request_record.feature_set[
        "features"
    ][3]["value"] is None

    assert validate_prediction_request(
        request_record,
        descriptor,
    ) == []


def test_zero_feature_preserved(
    request_record,
    descriptor,
):

    feature = request_record.feature_set[
        "features"
    ][5]

    assert feature["value"] == 0.0

    assert feature["value_status"] == "available"

    assert validate_prediction_request(
        request_record,
        descriptor,
    ) == []


def make_all_features_missing(request_record):

    for feature in request_record.feature_set[
        "features"
    ]:

        feature.update({
            "value": None,
            "value_status": "missing",
            "evidence_ids": [],
            "extraction_status": "not_computed",
            "missing_reason": "not_computed",
        })

    return request_record


def test_all_missing_request_accepted(
    request_record,
    descriptor,
):

    make_all_features_missing(
        request_record
    )

    assert validate_prediction_request(
        request_record,
        descriptor,
    ) == []


def make_external_request(request_record):

    observation = request_record.observation
    feature_set = request_record.feature_set

    observation["data_origin"] = "external"

    for evidence in observation["evidence"]:

        evidence["data_origin"] = "external"
        evidence["source_component"] = "C3"

    feature_set["data_origin"] = "external"

    for feature in feature_set["features"]:

        feature["data_origin"] = "external"

        if feature["value_status"] == "available":

            feature["extraction_status"] = "computed"

            feature["extraction_method"] = (
                "test_external_extractor"
            )

    return request_record


def test_external_standalone_request_rejected(
    request_record,
    descriptor,
):

    make_external_request(
        request_record
    )

    reference = replace(
        descriptor,
        prediction_origin="reference_model",
    )

    errors = validate_prediction_request(
        request_record,
        reference,
    )

    assert any(
        "standalone contract" in error
        for error in errors
    )


def test_simulated_external_request_rejected(
    request_record,
    descriptor,
):

    make_external_request(
        request_record
    )

    request_record = replace(
        request_record,
        execution_mode="hybrid",
    )

    hybrid = replace(
        descriptor,
        supported_execution_modes=(
            "hybrid",
        ),
    )

    errors = validate_prediction_request(
        request_record,
        hybrid,
    )

    assert any(
        "synthetic feature data" in error
        for error in errors
    )


def test_integrated_synthetic_request_rejected(
    request_record,
    descriptor,
):

    request_record = replace(
        request_record,
        execution_mode="integrated",
    )

    external = replace(
        descriptor,
        prediction_origin="external_model",
        supported_execution_modes=(
            "integrated",
        ),
    )

    assert validate_prediction_request(
        request_record,
        external,
    )


def test_integrated_external_metadata_accepted(
    request_record,
    descriptor,
):

    make_external_request(
        request_record
    )

    request_record = replace(
        request_record,
        execution_mode="integrated",
    )

    external = replace(
        descriptor,
        prediction_origin="external_model",
        supported_execution_modes=(
            "integrated",
        ),
    )

    assert validate_prediction_request(
        request_record,
        external,
    ) == []


def test_valid_prediction_response(
    response_record,
    request_record,
    descriptor,
):

    assert validate_prediction_response(
        response_record,
        request_record,
        descriptor,
    ) == []


def test_invalid_response_type(
    request_record,
    descriptor,
):

    assert validate_prediction_response(
        {},
        request_record,
        descriptor,
    )


@pytest.mark.parametrize(
    "field",
    [
        "request_id",
        "provider_id",
    ],
)
def test_response_identity_mismatch(
    response_record,
    request_record,
    descriptor,
    field,
):

    invalid = replace(
        response_record,
        **{field: "WRONG-ID"},
    )

    assert validate_prediction_response(
        invalid,
        request_record,
        descriptor,
    )


@pytest.mark.parametrize(
    "field",
    [
        "prediction",
        "model_capability",
    ],
)
def test_response_record_type_rejected(
    response_record,
    request_record,
    descriptor,
    field,
):

    invalid = replace(
        response_record,
        **{field: None},
    )

    assert validate_prediction_response(
        invalid,
        request_record,
        descriptor,
    )


def test_prediction_provider_id_mismatch(
    response_record,
    request_record,
    descriptor,
):

    response_record.prediction[
        "model_information"
    ]["provider_id"] = "WRONG-PROVIDER"

    assert validate_prediction_response(
        response_record,
        request_record,
        descriptor,
    )


def test_response_execution_mode_mismatch(
    response_record,
    request_record,
    descriptor,
):

    response_record.prediction[
        "execution_mode"
    ] = "hybrid"

    errors = validate_prediction_response(
        response_record,
        request_record,
        descriptor,
    )

    assert any(
        "execution mode mismatch" in error
        for error in errors
    )


def test_response_origin_mismatch(
    response_record,
    request_record,
    descriptor,
):

    reference = replace(
        descriptor,
        prediction_origin="reference_model",
    )

    errors = validate_prediction_response(
        response_record,
        request_record,
        reference,
    )

    assert any(
        "selected provider origin" in error
        for error in errors
    )


def test_response_model_identity_mismatch(
    response_record,
    request_record,
    descriptor,
):

    response_record.model_capability[
        "model_information"
    ]["model_id"] = "WRONG-MODEL"

    assert validate_prediction_response(
        response_record,
        request_record,
        descriptor,
    )


def test_response_model_version_mismatch(
    response_record,
    request_record,
    descriptor,
):

    response_record.model_capability[
        "model_information"
    ]["model_version"] = "WRONG-VERSION"

    assert validate_prediction_response(
        response_record,
        request_record,
        descriptor,
    )


def test_invalid_prediction_score_rejected(
    response_record,
    request_record,
    descriptor,
):

    response_record.prediction[
        "scores"
    ][0]["value"] = 2.0

    assert validate_prediction_response(
        response_record,
        request_record,
        descriptor,
    )


def test_invalid_capability_rejected(
    response_record,
    request_record,
    descriptor,
):

    response_record.model_capability[
        "verification_status"
    ] = "verified"

    assert validate_prediction_response(
        response_record,
        request_record,
        descriptor,
    )


def test_response_clinical_claim_rejected(
    response_record,
    request_record,
    descriptor,
):

    response_record.prediction[
        "is_clinical_assessment"
    ] = True

    assert validate_prediction_response(
        response_record,
        request_record,
        descriptor,
    )


def test_insufficient_input_response_accepted(
    response_record,
    request_record,
    descriptor,
):

    prediction = response_record.prediction

    prediction["prediction_status"] = (
        "insufficient_input"
    )

    prediction["prediction_generated_at"] = None

    prediction["failure_reason"] = (
        "insufficient_features"
    )

    for score in prediction["scores"]:
        score["value"] = None

    assert validate_prediction_response(
        response_record,
        request_record,
        descriptor,
    ) == []


def test_failed_prediction_response_accepted(
    response_record,
    request_record,
    descriptor,
):

    prediction = response_record.prediction

    prediction["prediction_status"] = "failed"
    prediction["prediction_generated_at"] = None
    prediction["failure_reason"] = "execution_error"

    for score in prediction["scores"]:
        score["value"] = None

    assert validate_prediction_response(
        response_record,
        request_record,
        descriptor,
    ) == []


def test_successful_provider_execution(
    provider,
    request_record,
):

    response = execute_prediction(
        provider,
        request_record,
    )

    assert isinstance(
        response,
        PredictionResponse,
    )

    assert provider.execution_count == 1

    assert response.prediction[
        "prediction_origin"
    ] == "simulated"


def test_invalid_provider_type(
    request_record,
):

    with pytest.raises(
        ProviderConfigurationError
    ):

        execute_prediction(
            object(),
            request_record,
        )


def test_invalid_request_execution(
    provider,
    request_record,
):

    invalid = replace(
        request_record,
        request_id="",
    )

    with pytest.raises(
        InvalidPredictionRequestError
    ):

        execute_prediction(
            provider,
            invalid,
        )

    assert provider.execution_count == 0


def test_unavailable_provider(
    provider,
    request_record,
    monkeypatch,
):

    monkeypatch.setattr(
        provider,
        "is_available",
        lambda: False,
    )

    with pytest.raises(
        ProviderUnavailableError
    ):

        execute_prediction(
            provider,
            request_record,
        )

    assert provider.execution_count == 0


def test_invalid_availability_type(
    provider,
    request_record,
    monkeypatch,
):

    monkeypatch.setattr(
        provider,
        "is_available",
        lambda: 1,
    )

    with pytest.raises(
        ProviderConfigurationError
    ):

        execute_prediction(
            provider,
            request_record,
        )

    assert provider.execution_count == 0


def test_availability_check_failure(
    provider,
    request_record,
    monkeypatch,
):

    def fail():

        raise RuntimeError(
            "Availability test failure"
        )

    monkeypatch.setattr(
        provider,
        "is_available",
        fail,
    )

    with pytest.raises(
        ProviderUnavailableError
    ):

        execute_prediction(
            provider,
            request_record,
        )

    assert provider.execution_count == 0


def test_provider_description_failure(
    provider,
    request_record,
    monkeypatch,
):

    def fail():

        raise RuntimeError(
            "Description test failure"
        )

    monkeypatch.setattr(
        provider,
        "describe",
        fail,
    )

    with pytest.raises(
        ProviderConfigurationError
    ):

        execute_prediction(
            provider,
            request_record,
        )


def test_invalid_provider_configuration(
    provider,
    request_record,
    monkeypatch,
):

    monkeypatch.setattr(
        provider,
        "describe",
        lambda: {},
    )

    with pytest.raises(
        ProviderConfigurationError
    ):

        execute_prediction(
            provider,
            request_record,
        )


def test_execution_failure_no_retry(
    provider,
    request_record,
    monkeypatch,
):

    def fail(request):

        provider.execution_count += 1

        raise RuntimeError(
            "Execution test failure"
        )

    monkeypatch.setattr(
        provider,
        "predict",
        fail,
    )

    with pytest.raises(
        ProviderExecutionError
    ):

        execute_prediction(
            provider,
            request_record,
        )

    assert provider.execution_count == 1


def test_explicit_provider_error_preserved(
    provider,
    request_record,
    monkeypatch,
):

    def fail(request):

        raise ProviderUnavailableError(
            "Provider became unavailable"
        )

    monkeypatch.setattr(
        provider,
        "predict",
        fail,
    )

    with pytest.raises(
        ProviderUnavailableError
    ):

        execute_prediction(
            provider,
            request_record,
        )


def test_invalid_provider_output_rejected(
    provider,
    request_record,
    monkeypatch,
):

    monkeypatch.setattr(
        provider,
        "predict",
        lambda request: None,
    )

    with pytest.raises(
        InvalidPredictionResponseError
    ):

        execute_prediction(
            provider,
            request_record,
        )


def test_input_preservation(
    provider,
    request_record,
):

    original = deepcopy(
        request_record
    )

    execute_prediction(
        provider,
        request_record,
    )

    assert request_record == original


def test_provider_input_mutation_rejected(
    provider,
    request_record,
    monkeypatch,
):

    original_predict = provider.predict

    original_request = deepcopy(
        request_record
    )

    def mutate(request):

        request.feature_set[
            "features"
        ][0]["value"] = 999

        return original_predict(
            request
        )

    monkeypatch.setattr(
        provider,
        "predict",
        mutate,
    )

    with pytest.raises(
        InvalidPredictionResponseError
    ):

        execute_prediction(
            provider,
            request_record,
        )

    assert request_record == original_request


def test_response_defensive_copy(
    provider,
    request_record,
    monkeypatch,
):

    raw_response = provider.predict(
        request_record
    )

    monkeypatch.setattr(
        provider,
        "predict",
        lambda request: raw_response,
    )

    validated = execute_prediction(
        provider,
        request_record,
    )

    raw_response.prediction[
        "scores"
    ][0]["value"] = 0.99

    assert validated.prediction[
        "scores"
    ][0]["value"] == 0.65


def test_missing_provider_not_replaced(
    provider,
    request_record,
    monkeypatch,
):

    alternative = ValidationFixtureProvider(
        load_json(PREDICTION_EXAMPLE_PATH),
        load_json(CAPABILITY_EXAMPLE_PATH),
    )

    monkeypatch.setattr(
        provider,
        "is_available",
        lambda: False,
    )

    with pytest.raises(
        ProviderUnavailableError
    ):

        execute_prediction(
            provider,
            request_record,
        )

    assert provider.execution_count == 0
    assert alternative.execution_count == 0
