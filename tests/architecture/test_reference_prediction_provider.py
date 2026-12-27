from __future__ import annotations

import shutil
import sys

from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts" / "architecture"),
)

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts" / "modeling"),
)


from reference_prediction_provider import (
    MODEL_FAMILIES,
    ReferencePredictionProvider,
)

from reference_inference import (
    RELEASE_DIR,
    ReferenceInferenceEngine,
    ReferenceInferenceError,
)

from validate_reference_prediction_provider import (
    build_reference_request,
    build_mock_request,
    assess_reference_provider,
)

from prediction_provider import (
    ProviderConfigurationError,
    ProviderUnavailableError,
    ProviderExecutionError,
    InvalidPredictionRequestError,
    validate_provider_descriptor,
    validate_prediction_response,
    execute_prediction,
)

from validate_model_capability import (
    validate_model_capability,
    assess_explanation_methods,
)

from validate_prediction_contract import (
    validate_prediction,
)

from validate_feature_contract import (
    validate_feature_set,
)

from mock_prediction_provider import (
    MockPredictionProvider,
)

from integration_gateway import (
    IntegrationGateway,
    GatewayRegistrationError,
    stable_digest as gateway_digest,
)

from execution_mode_manager import (
    ExecutionModeManager,
    ModePolicyError,
    ManagedExecutionError,
)


MODEL_IDS = tuple(MODEL_FAMILIES)


@pytest.fixture(scope="module", params=MODEL_IDS)
def provider(request):

    return ReferencePredictionProvider(
        model_id=request.param
    )


@pytest.fixture
def canonical_request(provider):

    return build_reference_request(
        provider
    )


@pytest.fixture
def manager(provider):

    gateway = IntegrationGateway()

    gateway.register_provider(
        provider
    )

    return ExecutionModeManager(
        gateway
    )


def test_default_reference_selection():

    selected = ReferencePredictionProvider()

    assert selected.model_id == (
        "c4-reference-logistic"
    )


def test_descriptor(provider):

    descriptor = provider.describe()

    assert validate_provider_descriptor(
        descriptor
    ) == []

    assert descriptor.prediction_origin == (
        "reference_model"
    )

    assert descriptor.provider_id == (
        f"{provider.model_id}-provider"
    )

    assert descriptor.supported_execution_modes == (
        "standalone",
    )


def test_availability(provider):

    assert provider.is_available() is True


def test_canonical_fixture(provider, canonical_request):

    assert validate_feature_set(
        canonical_request.feature_set,
        canonical_request.observation,
    ) == []

    assert (
        canonical_request.feature_set["feature_schema_id"]
        == "c4-reference-features"
    )

    assert len(
        canonical_request.feature_set["features"]
    ) == 12


def test_complete_prediction(provider, canonical_request):

    before = provider.trained_model_execution_count

    response = execute_prediction(
        provider,
        canonical_request,
    )

    prediction = response.prediction

    assert prediction["prediction_status"] == "generated"

    assert prediction["prediction_origin"] == (
        "reference_model"
    )

    assert prediction["failure_reason"] is None

    assert prediction["prediction_generated_at"] is not None

    assert prediction["model_information"][
        "model_id"
    ] == provider.model_id

    assert prediction["model_information"][
        "is_trained_model"
    ] is True

    assert prediction["input_information"][
        "available_feature_count"
    ] == 12

    assert 0 <= prediction["scores"][0]["value"] <= 1

    assert provider.trained_model_execution_count == (
        before + 1
    )


def test_partial_prediction(provider):

    request = build_reference_request(
        provider,
        missing_indices=(1, 4, 8),
    )

    response = execute_prediction(
        provider,
        request,
    )

    prediction = response.prediction

    inputs = prediction["input_information"]

    assert prediction["prediction_status"] == "generated"

    assert inputs["available_feature_count"] == 9

    assert inputs["missing_feature_count"] == 3

    assert sum(
        inputs["feature_availability_mask"]
    ) == 9


def test_all_missing_prediction(provider, monkeypatch):

    request = build_reference_request(
        provider,
        missing_indices=range(12),
    )

    def unexpected_model_execution(*args, **kwargs):

        pytest.fail(
            "All-missing input triggered numerical inference."
        )

    # Instrument the numerical prediction method,
    # not the complete inference engine.
    monkeypatch.setattr(
        provider._engine,
        "_predict_probability",
        unexpected_model_execution,
    )

    provider_before = provider.execution_count

    trained_before = (
        provider.trained_model_execution_count
    )

    response = execute_prediction(
        provider,
        request,
    )

    prediction = response.prediction

    assert prediction["prediction_status"] == (
        "insufficient_input"
    )

    assert prediction["scores"][0]["value"] is None

    assert prediction["prediction_generated_at"] is None

    assert prediction["failure_reason"] == (
        "insufficient_features"
    )

    assert prediction["input_information"][
        "available_feature_count"
    ] == 0

    assert prediction["model_information"][
        "is_trained_model"
    ] is True

    assert provider.execution_count == (
        provider_before + 1
    )

    assert provider.trained_model_execution_count == (
        trained_before
    )


def test_prediction_contract(provider, canonical_request):

    response = execute_prediction(
        provider,
        canonical_request,
    )

    errors = validate_prediction(
        response.prediction,
        canonical_request.feature_set,
        canonical_request.observation,
    )

    assert errors == []


def test_capability_contract(provider, canonical_request):

    response = execute_prediction(
        provider,
        canonical_request,
    )

    capability = response.model_capability

    assert validate_model_capability(
        capability
    ) == []

    assert capability["model_information"][
        "model_family"
    ] == MODEL_FAMILIES[provider.model_id]

    assert capability["input_information"][
        "feature_names"
    ] == list(provider.feature_names)

    assert capability["input_information"][
        "preprocessing_id"
    ] == "c4-reference-preprocessor"


def test_explanation_boundary(provider, canonical_request):

    response = execute_prediction(
        provider,
        canonical_request,
    )

    capability = response.model_capability

    assert capability["verification_status"] == (
        "not_runtime_verified"
    )

    assert capability[
        "supported_explanation_methods"
    ] == []

    assessments = assess_explanation_methods(
        capability
    )

    assert not any(
        item["ready_for_runtime_verification"]
        for item in assessments
    )

    assert not any(
        item["runtime_verified"]
        for item in assessments
    )


def test_model_alignment(provider, canonical_request):

    response = execute_prediction(
        provider,
        canonical_request,
    )

    assert validate_prediction_response(
        response,
        canonical_request,
        provider.describe(),
    ) == []


def test_numerical_equivalence(provider, canonical_request):

    engine = ReferenceInferenceEngine(
        model_id=provider.model_id
    )

    expected = engine.predict(
        canonical_request.feature_set
    )

    response = execute_prediction(
        provider,
        canonical_request,
    )

    assert response.prediction["scores"][0][
        "value"
    ] == pytest.approx(
        expected.probability,
        rel=1e-10,
        abs=1e-12,
    )


def test_prediction_semantics(provider, canonical_request):

    response = execute_prediction(
        provider,
        canonical_request,
    )

    prediction = response.prediction
    score = prediction["scores"][0]

    assert score["target_id"] == "REF-TARGET001"

    assert score["target_name"] == (
        "synthetic_elevated_state"
    )

    assert score["score_semantics"] == (
        "probability"
    )

    assert score["calibration_status"] == (
        "not_evaluated"
    )

    assert score["uncertainty"]["status"] == (
        "not_estimated"
    )

    assert prediction["data_origin"] == "synthetic"

    assert prediction["is_clinical_assessment"] is False


def test_deterministic_response(
    provider,
    canonical_request,
):

    first = execute_prediction(
        provider,
        canonical_request,
    )

    second = execute_prediction(
        provider,
        canonical_request,
    )

    assert first == second


def test_request_preservation(
    provider,
    canonical_request,
):

    original = deepcopy(
        canonical_request
    )

    execute_prediction(
        provider,
        canonical_request,
    )

    assert canonical_request == original


def test_response_defensive_copy(
    provider,
    canonical_request,
):

    first = execute_prediction(
        provider,
        canonical_request,
    )

    original_probability = first.prediction[
        "scores"
    ][0]["value"]

    first.prediction["scores"][0]["value"] = -1

    second = execute_prediction(
        provider,
        canonical_request,
    )

    assert second.prediction["scores"][0][
        "value"
    ] == original_probability


def test_capability_identity_stability(provider):

    complete = execute_prediction(
        provider,
        build_reference_request(provider),
    )

    partial = execute_prediction(
        provider,
        build_reference_request(
            provider,
            missing_indices=(1, 4, 8),
        ),
    )

    assert complete.model_capability == (
        partial.model_capability
    )

    assert complete.prediction["prediction_id"] != (
        partial.prediction["prediction_id"]
    )


def test_legacy_demo_schema_rejection(provider):

    before = provider.execution_count

    with pytest.raises(
        InvalidPredictionRequestError
    ):

        execute_prediction(
            provider,
            build_mock_request(),
        )

    assert provider.execution_count == before


def test_reference_unit_enforcement(
    provider,
    canonical_request,
):

    canonical_request.feature_set[
        "features"
    ][0]["unit"] = "incorrect_unit"

    with pytest.raises(
        InvalidPredictionRequestError
    ):

        execute_prediction(
            provider,
            canonical_request,
        )


def test_reference_range_enforcement(
    provider,
    canonical_request,
):

    feature = canonical_request.feature_set[
        "features"
    ][0]

    definition = provider.feature_definitions[0]

    feature["value"] = (
        definition["maximum"] + 1
    )

    with pytest.raises(
        InvalidPredictionRequestError
    ):

        execute_prediction(
            provider,
            canonical_request,
        )


def test_fixture_extraction_enforcement(
    provider,
    canonical_request,
):

    feature = canonical_request.feature_set[
        "features"
    ][0]

    feature["extraction_method"] = (
        "unsupported_extractor"
    )

    feature["extraction_status"] = "computed"

    with pytest.raises(
        InvalidPredictionRequestError
    ):

        execute_prediction(
            provider,
            canonical_request,
        )


@pytest.mark.parametrize(
    "mode",
    ["hybrid", "integrated"],
)
def test_unsupported_provider_modes(
    provider,
    canonical_request,
    mode,
):

    request = replace(
        canonical_request,
        execution_mode=mode,
    )

    with pytest.raises(
        InvalidPredictionRequestError
    ):

        execute_prediction(
            provider,
            request,
        )


def test_provider_unavailability(
    provider,
    canonical_request,
    monkeypatch,
):

    monkeypatch.setattr(
        provider,
        "is_available",
        lambda: False,
    )

    before = provider.execution_count

    with pytest.raises(
        ProviderUnavailableError
    ):

        execute_prediction(
            provider,
            canonical_request,
        )

    assert provider.execution_count == before


def test_model_execution_failure(
    provider,
    canonical_request,
    monkeypatch,
):

    def fail(*args, **kwargs):

        raise ReferenceInferenceError(
            "Injected numerical failure."
        )

    monkeypatch.setattr(
        provider._engine,
        "predict",
        fail,
    )

    with pytest.raises(
        ProviderExecutionError
    ):

        execute_prediction(
            provider,
            canonical_request,
        )


def test_modified_response_rejection(
    provider,
    canonical_request,
):

    response = execute_prediction(
        provider,
        canonical_request,
    )

    response.prediction["scores"][0]["value"] = 5

    assert validate_prediction_response(
        response,
        canonical_request,
        provider.describe(),
    )


def test_gateway_registration(provider):

    gateway = IntegrationGateway()

    route = gateway.register_provider(
        provider
    )

    assert route == provider.describe().provider_id

    assert len(gateway.list_providers()) == 1


def test_duplicate_registration_rejection(provider):

    gateway = IntegrationGateway()

    gateway.register_provider(provider)

    with pytest.raises(GatewayRegistrationError):

        gateway.register_provider(provider)


def test_managed_prediction(
    provider,
    canonical_request,
    manager,
):

    route = provider.describe().provider_id

    result = manager.execute_prediction(
        route,
        canonical_request,
    )

    assert result.result.response.provider_id == route

    assert result.context.active_mode == "standalone"

    assert result.context.fallback_used is False


def test_gateway_receipt_integrity(
    provider,
    canonical_request,
    manager,
):

    result = manager.execute_prediction(
        provider.describe().provider_id,
        canonical_request,
    )

    receipt = result.result.receipt

    assert receipt.execution_status == "completed"

    assert receipt.route_id == (
        provider.describe().provider_id
    )

    assert receipt.request_id == (
        canonical_request.request_id
    )

    assert receipt.input_digest == gateway_digest(
        asdict(canonical_request)
    )

    assert receipt.output_digest == gateway_digest(
        asdict(result.result.response)
    )

    assert receipt.fallback_used is False

    assert receipt.retry_count == 0

    assert result.context.gateway_receipt_ids == (
        receipt.receipt_id,
    )


def test_deterministic_managed_execution(
    provider,
    canonical_request,
    manager,
):

    route = provider.describe().provider_id

    first = manager.execute_prediction(
        route,
        canonical_request,
    )

    second = manager.execute_prediction(
        route,
        canonical_request,
    )

    assert first == second


def test_upstream_independence(
    provider,
    canonical_request,
    manager,
):

    before = manager.get_snapshot()

    assert all(
        item.status == "unknown"
        for item in before.dependencies
    )

    manager.execute_prediction(
        provider.describe().provider_id,
        canonical_request,
    )

    assert manager.get_snapshot() == before


def test_hybrid_mode_policy(
    provider,
    canonical_request,
    manager,
):

    manager.transition_to(
        "hybrid",
        "Synthetic provider isolation test.",
    )

    request = replace(
        canonical_request,
        execution_mode="hybrid",
    )

    with pytest.raises(ModePolicyError):

        manager.execute_prediction(
            provider.describe().provider_id,
            request,
        )


def test_no_mock_fallback(
    provider,
    canonical_request,
    monkeypatch,
):

    gateway = IntegrationGateway()

    mock = MockPredictionProvider()

    gateway.register_provider(mock)

    gateway.register_provider(provider)

    manager = ExecutionModeManager(gateway)

    attempts = []

    def fail(*args, **kwargs):

        attempts.append(1)

        raise ReferenceInferenceError(
            "Injected reference provider failure."
        )

    monkeypatch.setattr(
        provider._engine,
        "predict",
        fail,
    )

    with pytest.raises(
        ManagedExecutionError
    ):

        manager.execute_prediction(
            provider.describe().provider_id,
            canonical_request,
        )

    assert len(attempts) == 1

    assert mock.execution_count == 0

    assert manager.active_mode == "standalone"


def test_unknown_model_rejection():

    with pytest.raises(
        ProviderConfigurationError
    ):

        ReferencePredictionProvider(
            model_id="unknown-model"
        )


def test_invalid_availability():

    with pytest.raises(
        ProviderConfigurationError
    ):

        ReferencePredictionProvider(
            available="true"
        )


def test_tampered_release_rejection(tmp_path):

    release = tmp_path / "v1.0.0"

    shutil.copytree(
        RELEASE_DIR,
        release,
    )

    path = (
        release
        / "preprocessing"
        / "preprocessing_parameters.json"
    )

    path.write_bytes(
        path.read_bytes() + b"\n"
    )

    with pytest.raises(
        ProviderConfigurationError
    ):

        ReferencePredictionProvider(
            release_dir=release
        )


def test_complete_standalone_integration():

    report = assess_reference_provider()

    assert report["registered_provider_count"] == 5

    assert report["reference_provider_count"] == 4

    assert report["reference_cases_validated"] == 12

    assert report[
        "canonical_trained_model_executions"
    ] == 8

    assert report["insufficient_input_results"] == 4

    assert report["canonical_validation"]

    assert report["numerical_equivalence"]

    assert report["registry_preservation"]

    assert report["mock_provider_preservation"]

    assert report["dependency_state_preservation"]

    assert report["receipt_linkage"]

    assert report["automatic_fallback"] is False

    assert report["actual_explanation_generation"] is False

    assert report["test_predictive_evaluation"] is False

    assert report["is_clinical_assessment"] is False

    assert report["overall_status"] == (
        "PASS_WITH_LIMITATIONS"
    )


def test_explicit_mock_execution():

    gateway = IntegrationGateway()

    mock = MockPredictionProvider()

    route = gateway.register_provider(mock)

    manager = ExecutionModeManager(gateway)

    result = manager.execute_prediction(
        route,
        build_mock_request(),
    )

    prediction = (
        result.result.response.prediction
    )

    assert prediction["prediction_origin"] == "simulated"

    assert prediction["model_information"][
        "is_trained_model"
    ] is False

    assert mock.execution_count == 1