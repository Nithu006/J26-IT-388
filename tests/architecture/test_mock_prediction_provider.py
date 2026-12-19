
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
    PredictionProvider,
    ProviderConfigurationError,
    ProviderUnavailableError,
    InvalidPredictionRequestError,
    execute_prediction,
)

from mock_prediction_provider import (
    MockPredictionProvider,
    load_config,
    validate_config,
    stable_digest,
)

from validate_mock_prediction_provider import (
    make_example_request,
    make_missing_request,
)

from validate_model_capability import (
    assess_explanation_methods,
)

from validate_observation_contract import (
    parse_datetime,
)


@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def request_record():
    return make_example_request()


@pytest.fixture
def provider():
    return MockPredictionProvider()


def test_valid_configuration(config):

    assert validate_config(config) == []


def test_six_scenarios(config):

    assert len(config["scenarios"]) == 6


def test_total_scenario_scores(config):

    assert sum(
        len(scores)
        for scores in config["scenarios"].values()
    ) == 36


@pytest.mark.parametrize(
    "field,value",
    [
        ("config_version", "unknown"),
        ("provider_id", ""),
        ("model_id", "   "),
        ("model_version", "invalid"),
        ("target_schema_version", "1"),
        ("minimum_available_features", 0),
        ("minimum_available_features", -1),
        ("minimum_available_features", True),
        ("minimum_available_features", 1.5),
        ("scenarios", {}),
        ("scenarios", None),
    ],
)
def test_invalid_configuration(
    config,
    field,
    value,
):

    config[field] = value

    assert validate_config(config)

    with pytest.raises(
        ProviderConfigurationError
    ):
        MockPredictionProvider(config=config)


def test_missing_configuration_field(config):

    del config["provider_id"]

    assert validate_config(config)


def test_unknown_configuration_field(config):

    config["unknown"] = True

    assert validate_config(config)


@pytest.mark.parametrize(
    "score",
    [
        -0.1,
        1.1,
        None,
        True,
        "0.5",
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_scenario_score(
    config,
    score,
):

    config["scenarios"][
        "gradual_increase"
    ][0] = score

    assert validate_config(config)


def test_empty_scenario(config):

    config["scenarios"]["gradual_increase"] = []

    assert validate_config(config)


def test_unknown_scenario():

    with pytest.raises(
        ProviderConfigurationError
    ):
        MockPredictionProvider(
            scenario_name="unknown"
        )


@pytest.mark.parametrize(
    "index",
    [-1, 6, True, 1.5, "1"],
)
def test_invalid_sequence_index(index):

    with pytest.raises(
        ProviderConfigurationError
    ):
        MockPredictionProvider(
            sequence_index=index
        )


def test_invalid_availability():

    with pytest.raises(
        ProviderConfigurationError
    ):
        MockPredictionProvider(
            available=1
        )


def test_provider_interface(provider):

    assert isinstance(
        provider,
        PredictionProvider,
    )


def test_provider_descriptor(provider):

    descriptor = provider.describe()

    assert descriptor.provider_id == (
        "c4-mock-provider"
    )

    assert descriptor.prediction_origin == (
        "simulated"
    )

    assert descriptor.supported_execution_modes == (
        "standalone",
    )


def test_provider_available(provider):

    assert provider.is_available() is True


def test_unavailable_provider(request_record):

    provider = MockPredictionProvider(
        available=False
    )

    with pytest.raises(
        ProviderUnavailableError
    ):
        execute_prediction(
            provider,
            request_record,
        )

    assert provider.execution_count == 0


@pytest.mark.parametrize(
    "mode",
    ["hybrid", "integrated"],
)
def test_unsupported_execution_mode(
    provider,
    request_record,
    mode,
):

    request_record = replace(
        request_record,
        execution_mode=mode,
    )

    with pytest.raises(
        InvalidPredictionRequestError
    ):
        execute_prediction(
            provider,
            request_record,
        )


def test_invalid_request(
    provider,
    request_record,
):

    request_record = replace(
        request_record,
        request_id="",
    )

    with pytest.raises(
        InvalidPredictionRequestError
    ):
        execute_prediction(
            provider,
            request_record,
        )


def test_generated_prediction(
    provider,
    request_record,
):

    response = execute_prediction(
        provider,
        request_record,
    )

    assert response.prediction[
        "prediction_status"
    ] == "generated"

    assert response.prediction[
        "scores"
    ][0]["value"] == 0.20


def test_deterministic_response(
    provider,
    request_record,
):

    first = execute_prediction(
        provider,
        request_record,
    )

    second = execute_prediction(
        provider,
        request_record,
    )

    assert first == second


def test_deterministic_across_instances(
    request_record,
):

    first = execute_prediction(
        MockPredictionProvider(),
        request_record,
    )

    second = execute_prediction(
        MockPredictionProvider(),
        request_record,
    )

    assert first == second


def test_request_id_not_prediction_identity(
    provider,
    request_record,
):

    first = execute_prediction(
        provider,
        request_record,
    )

    second = execute_prediction(
        provider,
        replace(
            request_record,
            request_id="ANOTHER-REQUEST",
        ),
    )

    assert first.request_id != second.request_id

    assert first.prediction == second.prediction


def test_different_sequence_positions(
    request_record,
):

    first = execute_prediction(
        MockPredictionProvider(
            sequence_index=0
        ),
        request_record,
    )

    second = execute_prediction(
        MockPredictionProvider(
            sequence_index=1
        ),
        request_record,
    )

    assert first.prediction[
        "prediction_id"
    ] != second.prediction["prediction_id"]

    assert second.prediction[
        "scores"
    ][0]["value"] == 0.28


@pytest.mark.parametrize(
    "scenario",
    [
        "gradual_increase",
        "gradual_decrease",
        "stable_low",
        "sudden_increase_recovery",
        "fluctuating",
        "persistent_elevated",
    ],
)
@pytest.mark.parametrize(
    "index",
    range(6),
)
def test_configured_scenario_scores(
    config,
    request_record,
    scenario,
    index,
):

    provider = MockPredictionProvider(
        scenario_name=scenario,
        sequence_index=index,
        config=config,
    )

    response = execute_prediction(
        provider,
        request_record,
    )

    assert response.prediction[
        "scores"
    ][0]["value"] == config[
        "scenarios"
    ][scenario][index]


def test_all_missing_features(
    provider,
    request_record,
):

    missing = make_missing_request(
        request_record
    )

    response = execute_prediction(
        provider,
        missing,
    )

    prediction = response.prediction

    assert prediction["prediction_status"] == (
        "insufficient_input"
    )

    assert prediction["scores"][0]["value"] is None

    assert prediction[
        "prediction_generated_at"
    ] is None

    assert prediction["failure_reason"] == (
        "insufficient_features"
    )

    assert prediction["input_information"][
        "available_feature_count"
    ] == 0


@pytest.mark.parametrize(
    "modalities",
    [
        {"text"},
        {"image"},
        {"behavior"},
        {"text", "image"},
        {"text", "behavior"},
        {"image", "behavior"},
    ],
)
def test_partial_input(
    provider,
    request_record,
    modalities,
):

    partial = make_missing_request(
        request_record,
        modalities,
    )

    response = execute_prediction(
        provider,
        partial,
    )

    prediction = response.prediction

    assert prediction["prediction_status"] == (
        "generated"
    )

    assert not (
        set(
            prediction["input_information"][
                "available_modalities"
            ]
        )
        & modalities
    )


def test_zero_is_available(
    provider,
    request_record,
):

    for index, feature in enumerate(
        request_record.feature_set["features"]
    ):

        if index != 5:

            feature.update({
                "value": None,
                "value_status": "missing",
                "evidence_ids": [],
                "extraction_status": "not_computed",
                "missing_reason": "not_computed",
            })

    response = execute_prediction(
        provider,
        request_record,
    )

    assert response.prediction[
        "prediction_status"
    ] == "generated"

    assert response.prediction[
        "input_information"
    ]["available_feature_count"] == 1


def test_configured_minimum(
    config,
    request_record,
):

    config["minimum_available_features"] = 6

    response = execute_prediction(
        MockPredictionProvider(config=config),
        request_record,
    )

    assert response.prediction[
        "prediction_status"
    ] == "insufficient_input"


def test_feature_values_not_used_for_scoring(
    provider,
    request_record,
):

    first = execute_prediction(
        provider,
        request_record,
    )

    modified = deepcopy(request_record)

    modified.feature_set["features"][0][
        "value"
    ] = 0.75

    second = execute_prediction(
        provider,
        modified,
    )

    assert first.prediction["scores"] == (
        second.prediction["scores"]
    )

    assert first.prediction["prediction_id"] != (
        second.prediction["prediction_id"]
    )


def test_prediction_timestamp(
    provider,
    request_record,
):

    response = execute_prediction(
        provider,
        request_record,
    )

    generated = parse_datetime(
        response.prediction[
            "prediction_generated_at"
        ]
    )

    feature_generated = parse_datetime(
        request_record.feature_set[
            "feature_set_generated_at"
        ]
    )

    assert (
        generated - feature_generated
    ).total_seconds() == 1


def test_prediction_provenance(
    provider,
    request_record,
):

    prediction = execute_prediction(
        provider,
        request_record,
    ).prediction

    assert prediction["data_origin"] == "synthetic"

    assert prediction["prediction_origin"] == (
        "simulated"
    )

    assert prediction["execution_mode"] == (
        "standalone"
    )

    assert prediction["is_clinical_assessment"] is False

    assert prediction["model_information"][
        "is_trained_model"
    ] is False


def test_no_probability_or_uncertainty_claim(
    provider,
    request_record,
):

    score = execute_prediction(
        provider,
        request_record,
    ).prediction["scores"][0]

    assert score["score_semantics"] == (
        "normalized_score"
    )

    assert score["calibration_status"] == (
        "not_applicable"
    )

    assert score["uncertainty"]["status"] == (
        "not_estimated"
    )


def test_model_capability_alignment(
    provider,
    request_record,
):

    response = execute_prediction(
        provider,
        request_record,
    )

    prediction_model = response.prediction[
        "model_information"
    ]

    capability_model = response.model_capability[
        "model_information"
    ]

    assert prediction_model["model_id"] == (
        capability_model["model_id"]
    )

    assert prediction_model["model_version"] == (
        capability_model["model_version"]
    )

    assert response.model_capability[
        "input_information"
    ]["feature_names"] == (
        request_record.feature_set["feature_order"]
    )


def test_no_actual_explanation_eligibility(
    provider,
    request_record,
):

    capability = execute_prediction(
        provider,
        request_record,
    ).model_capability

    assert capability[
        "supported_explanation_methods"
    ] == []

    assert not any(
        item["eligible"]
        for item in assess_explanation_methods(
            capability
        )
    )


def test_input_preservation(
    provider,
    request_record,
):

    original = deepcopy(request_record)

    execute_prediction(
        provider,
        request_record,
    )

    assert request_record == original


def test_configuration_defensive_copy(
    config,
    request_record,
):

    provider = MockPredictionProvider(
        config=config
    )

    config["scenarios"][
        "gradual_increase"
    ][0] = 0.99

    response = execute_prediction(
        provider,
        request_record,
    )

    assert response.prediction[
        "scores"
    ][0]["value"] == 0.20


def test_response_isolation(
    provider,
    request_record,
):

    first = execute_prediction(
        provider,
        request_record,
    )

    first.prediction["scores"][0]["value"] = 0.99

    second = execute_prediction(
        provider,
        request_record,
    )

    assert second.prediction[
        "scores"
    ][0]["value"] == 0.20


def test_execution_count(
    provider,
    request_record,
):

    execute_prediction(
        provider,
        request_record,
    )

    assert provider.execution_count == 1


def test_stable_digest_key_order():

    assert stable_digest({
        "a": 1,
        "b": 2,
    }) == stable_digest({
        "b": 2,
        "a": 1,
    })
