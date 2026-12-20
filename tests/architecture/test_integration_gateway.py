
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


from integration_gateway import (
    INTERFACE_VERSION,
    IntegrationGateway,
    ExecutionReceipt,
    GatewayPredictionResult,
    GatewayAdaptationResult,
    GatewayBundleResult,
    GatewayConfigurationError,
    GatewayRegistrationError,
    GatewayRoutingError,
    GatewayRequestError,
    GatewayDescriptorError,
    GatewayExecutionError,
    GatewayBundleError,
    build_receipt,
    stable_digest,
    load_config,
    validate_config,
)

from validate_integration_gateway import (
    make_standalone_gateway,
    make_registered_adapter,
    make_external_bundle_gateway,
)

from mock_prediction_provider import (
    MockPredictionProvider,
)

from validate_mock_prediction_provider import (
    make_missing_request,
)

from external_adapter import (
    AdapterContext,
)

from mock_prediction_provider import (
    load_config as load_mock_config,
)

@pytest.fixture
def standalone():

    return make_standalone_gateway()


@pytest.fixture
def adaptation():

    gateway = IntegrationGateway()

    (
        adapter,
        adapter_id,
        record,
        context,
        expected,
    ) = make_registered_adapter(
        gateway,
        case_index=0,
    )

    return (
        gateway,
        adapter,
        adapter_id,
        record,
        context,
        expected,
    )


@pytest.fixture
def bundle_case():

    return make_external_bundle_gateway()


# ==================================================
# 1. Configuration validation
# ==================================================

def test_interface_version():

    assert INTERFACE_VERSION == (
        "integration-gateway-v1.0.0"
    )


def test_valid_configuration():

    assert validate_config(
        load_config()
    ) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("config_version", "unknown"),
        ("interface_version", "unknown"),
        ("routing_strategy", "automatic"),
        ("default_execution_mode", "integrated"),
        ("supported_execution_modes", []),
        ("allow_silent_fallback", True),
        ("allow_automatic_retry", True),
        ("allow_duplicate_registration", True),
        ("require_contract_validation", False),
        ("require_descriptor_consistency", False),
        ("record_execution_receipts", False),
        ("record_raw_payloads_in_receipts", True),
        ("supported_operations", []),
        ("allow_silent_fallback", 0),
        ("require_contract_validation", 1),
    ],
)
def test_invalid_configuration(
    field,
    value,
):

    config = load_config()

    config[field] = value

    assert validate_config(config)

    with pytest.raises(
        GatewayConfigurationError
    ):

        IntegrationGateway(config=config)


def test_missing_configuration_field():

    config = load_config()

    del config["routing_strategy"]

    assert validate_config(config)


def test_unknown_configuration_field():

    config = load_config()

    config["unexpected"] = True

    assert validate_config(config)


@pytest.mark.parametrize(
    "value",
    [[], "invalid", 1, False],
)
def test_invalid_configuration_type(value):

    assert validate_config(value)

    with pytest.raises(
        GatewayConfigurationError
    ):

        IntegrationGateway(config=value)


def test_configuration_defensive_copy():

    config = load_config()

    gateway = IntegrationGateway(
        config=config
    )

    config["allow_silent_fallback"] = True

    assert gateway._config[
        "allow_silent_fallback"
    ] is False


# ==================================================
# 2. Provider registry
# ==================================================

def test_empty_gateway():

    gateway = IntegrationGateway()

    assert gateway.list_providers() == ()

    assert gateway.list_adapters() == ()


def test_provider_registration(standalone):

    gateway, provider, provider_id, _ = (
        standalone
    )

    assert provider_id == "c4-mock-provider"

    assert len(gateway.list_providers()) == 1

    assert gateway.get_provider_descriptor(
        provider_id
    ) == provider.describe()


def test_duplicate_provider_rejected(
    standalone,
):

    gateway, provider, _, _ = standalone

    with pytest.raises(
        GatewayRegistrationError
    ):

        gateway.register_provider(provider)


def test_duplicate_provider_not_replaced(
    standalone,
):

    gateway, original, provider_id, request = (
        standalone
    )

    replacement = MockPredictionProvider(
        sequence_index=5
    )

    with pytest.raises(
        GatewayRegistrationError
    ):

        gateway.register_provider(
            replacement
        )

    result = gateway.execute_prediction(
        provider_id,
        request,
    )

    assert result.response.prediction[
        "scores"
    ][0]["value"] == 0.20

    assert original.execution_count == 1

    assert replacement.execution_count == 0


def test_invalid_provider_registration():

    gateway = IntegrationGateway()

    with pytest.raises(
        GatewayRegistrationError
    ):

        gateway.register_provider(object())


def test_invalid_provider_descriptor(
    monkeypatch,
):

    gateway = IntegrationGateway()

    provider = MockPredictionProvider()

    invalid = replace(
        provider.describe(),
        provider_id="",
    )

    monkeypatch.setattr(
        provider,
        "describe",
        lambda: invalid,
    )

    with pytest.raises(
        GatewayRegistrationError
    ):

        gateway.register_provider(provider)


def test_provider_descriptor_exception(
    monkeypatch,
):

    gateway = IntegrationGateway()

    provider = MockPredictionProvider()

    def fail():

        raise RuntimeError(
            "Descriptor failure."
        )

    monkeypatch.setattr(
        provider,
        "describe",
        fail,
    )

    with pytest.raises(
        GatewayRegistrationError
    ):

        gateway.register_provider(provider)


def test_unregister_provider(standalone):

    gateway, _, provider_id, request = (
        standalone
    )

    gateway.unregister_provider(
        provider_id
    )

    assert gateway.list_providers() == ()

    with pytest.raises(
        GatewayRoutingError
    ):

        gateway.execute_prediction(
            provider_id,
            request,
        )


def test_provider_reregistration(standalone):

    gateway, provider, provider_id, _ = (
        standalone
    )

    gateway.unregister_provider(
        provider_id
    )

    assert gateway.register_provider(
        provider
    ) == provider_id


@pytest.mark.parametrize(
    "route_id",
    ["unknown", "", None, [], 123],
)
def test_unknown_provider_lookup(
    standalone,
    route_id,
):

    gateway, _, _, _ = standalone

    with pytest.raises(
        GatewayRoutingError
    ):

        gateway.get_provider_descriptor(
            route_id
        )


# ==================================================
# 3. Adapter registry
# ==================================================

def test_adapter_registration(adaptation):

    gateway, adapter, adapter_id, _, _, _ = (
        adaptation
    )

    assert len(gateway.list_adapters()) == 1

    assert gateway.get_adapter_descriptor(
        adapter_id
    ) == adapter.describe()


def test_register_all_six_adapters():

    gateway = IntegrationGateway()

    for index in range(6):

        make_registered_adapter(
            gateway,
            index,
        )

    descriptors = gateway.list_adapters()

    assert len(descriptors) == 6

    identifiers = [
        item.adapter_id
        for item in descriptors
    ]

    assert len(set(identifiers)) == 6

    assert identifiers == sorted(
        identifiers
    )


def test_duplicate_adapter_rejected(
    adaptation,
):

    gateway, adapter, _, _, _, _ = (
        adaptation
    )

    with pytest.raises(
        GatewayRegistrationError
    ):

        gateway.register_adapter(adapter)


def test_invalid_adapter_registration():

    gateway = IntegrationGateway()

    with pytest.raises(
        GatewayRegistrationError
    ):

        gateway.register_adapter(object())


def test_unregister_adapter(adaptation):

    gateway, _, adapter_id, record, context, _ = (
        adaptation
    )

    gateway.unregister_adapter(
        adapter_id
    )

    assert gateway.list_adapters() == ()

    with pytest.raises(
        GatewayRoutingError
    ):

        gateway.execute_adapter(
            adapter_id,
            record,
            context,
        )


@pytest.mark.parametrize(
    "route_id",
    ["unknown", "", None, [], 123],
)
def test_unknown_adapter_lookup(
    adaptation,
    route_id,
):

    gateway, _, _, _, _, _ = adaptation

    with pytest.raises(
        GatewayRoutingError
    ):

        gateway.get_adapter_descriptor(
            route_id
        )


def test_provider_adapter_registry_isolation(
    standalone,
):

    gateway, _, provider_id, _ = standalone

    make_registered_adapter(
        gateway,
        case_index=0,
    )

    gateway.unregister_provider(
        provider_id
    )

    assert gateway.list_providers() == ()

    assert len(gateway.list_adapters()) == 1


# ==================================================
# 4. Descriptor consistency
# ==================================================

def test_changed_provider_descriptor(
    standalone,
    monkeypatch,
):

    gateway, provider, provider_id, request = (
        standalone
    )

    changed = replace(
        provider.describe(),
        provider_version="99.0.0",
    )

    monkeypatch.setattr(
        provider,
        "describe",
        lambda: changed,
    )

    with pytest.raises(
        GatewayDescriptorError
    ):

        gateway.execute_prediction(
            provider_id,
            request,
        )

    assert provider.execution_count == 0


def test_changed_adapter_descriptor(
    adaptation,
    monkeypatch,
):

    gateway, adapter, adapter_id, record, context, _ = (
        adaptation
    )

    changed = replace(
        adapter.describe(),
        mapping_version="99.0.0",
    )

    monkeypatch.setattr(
        adapter,
        "describe",
        lambda: changed,
    )

    with pytest.raises(
        GatewayDescriptorError
    ):

        gateway.execute_adapter(
            adapter_id,
            record,
            context,
        )

    assert adapter.execution_count == 0


def test_provider_descriptor_changes_after_execution(
    standalone,
    monkeypatch,
):

    gateway, provider, provider_id, request = (
        standalone
    )

    original = provider.describe()

    changed = replace(
        original,
        provider_version="99.0.0",
    )

    def describe():

        if provider.execution_count:

            return changed

        return original

    monkeypatch.setattr(
        provider,
        "describe",
        describe,
    )

    with pytest.raises(
        GatewayDescriptorError
    ):

        gateway.execute_prediction(
            provider_id,
            request,
        )

    assert provider.execution_count == 1


# ==================================================
# 5. Prediction execution
# ==================================================

def test_successful_prediction(standalone):

    gateway, _, provider_id, request = (
        standalone
    )

    result = gateway.execute_prediction(
        provider_id,
        request,
    )

    assert isinstance(
        result,
        GatewayPredictionResult,
    )

    assert result.response.prediction[
        "prediction_status"
    ] == "generated"

    assert result.response.prediction[
        "prediction_origin"
    ] == "simulated"

    assert result.response.prediction[
        "scores"
    ][0]["value"] == 0.20


def test_prediction_receipt(standalone):

    gateway, _, provider_id, request = (
        standalone
    )

    result = gateway.execute_prediction(
        provider_id,
        request,
    )

    receipt = result.receipt

    assert isinstance(
        receipt,
        ExecutionReceipt,
    )

    assert receipt.operation == "prediction"

    assert receipt.route_id == provider_id

    assert receipt.request_id == (
        request.request_id
    )

    assert receipt.execution_mode == (
        "standalone"
    )

    assert receipt.execution_status == (
        "completed"
    )

    assert receipt.fallback_used is False

    assert receipt.retry_count == 0


def test_prediction_digest_integrity(
    standalone,
):

    gateway, _, provider_id, request = (
        standalone
    )

    result = gateway.execute_prediction(
        provider_id,
        request,
    )

    assert result.receipt.input_digest == (
        stable_digest(asdict(request))
    )

    assert result.receipt.output_digest == (
        stable_digest(
            asdict(result.response)
        )
    )


def test_deterministic_prediction(
    standalone,
):

    gateway, _, provider_id, request = (
        standalone
    )

    first = gateway.execute_prediction(
        provider_id,
        request,
    )

    second = gateway.execute_prediction(
        provider_id,
        request,
    )

    assert first == second


def test_request_identity_in_receipt(
    standalone,
):

    gateway, _, provider_id, request = (
        standalone
    )

    first = gateway.execute_prediction(
        provider_id,
        request,
    )

    second = gateway.execute_prediction(
        provider_id,
        replace(
            request,
            request_id="TEST-OTHER-REQUEST",
        ),
    )

    assert first.receipt.receipt_id != (
        second.receipt.receipt_id
    )


def test_prediction_input_preservation(
    standalone,
):

    gateway, _, provider_id, request = (
        standalone
    )

    original = deepcopy(request)

    gateway.execute_prediction(
        provider_id,
        request,
    )

    assert request == original


def test_prediction_response_isolation(
    standalone,
):

    gateway, _, provider_id, request = (
        standalone
    )

    result = gateway.execute_prediction(
        provider_id,
        request,
    )

    result.response.prediction[
        "scores"
    ][0]["value"] = 0.99

    repeated = gateway.execute_prediction(
        provider_id,
        request,
    )

    assert repeated.response.prediction[
        "scores"
    ][0]["value"] == 0.20


def test_missing_input_outcome(standalone):

    gateway, _, provider_id, request = (
        standalone
    )

    missing = make_missing_request(
        request
    )

    result = gateway.execute_prediction(
        provider_id,
        missing,
    )

    assert result.response.prediction[
        "prediction_status"
    ] == "insufficient_input"

    assert result.response.prediction[
        "scores"
    ][0]["value"] is None

    assert result.receipt.execution_status == (
        "completed"
    )


@pytest.mark.parametrize(
    "mode",
    ["hybrid", "integrated"],
)
def test_unsupported_provider_mode(
    standalone,
    mode,
):

    gateway, provider, provider_id, request = (
        standalone
    )

    with pytest.raises(
        GatewayRoutingError
    ):

        gateway.execute_prediction(
            provider_id,
            replace(
                request,
                execution_mode=mode,
            ),
        )

    assert provider.execution_count == 0


@pytest.mark.parametrize(
    "mode",
    ["unknown", "", None, 123],
)
def test_invalid_execution_mode(
    standalone,
    mode,
):

    gateway, _, provider_id, request = (
        standalone
    )

    with pytest.raises(
        GatewayRequestError
    ):

        gateway.execute_prediction(
            provider_id,
            replace(
                request,
                execution_mode=mode,
            ),
        )


def test_invalid_prediction_request(
    standalone,
):

    gateway, _, provider_id, _ = (
        standalone
    )

    with pytest.raises(
        GatewayRequestError
    ):

        gateway.execute_prediction(
            provider_id,
            object(),
        )


def test_empty_prediction_request_id(
    standalone,
):

    gateway, _, provider_id, request = (
        standalone
    )

    with pytest.raises(
        GatewayRequestError
    ):

        gateway.execute_prediction(
            provider_id,
            replace(
                request,
                request_id="",
            ),
        )


def test_invalid_canonical_prediction_input(
    standalone,
):

    gateway, provider, provider_id, request = (
        standalone
    )

    invalid = deepcopy(request)

    invalid.feature_set[
        "participant_id"
    ] = "WRONG-PARTICIPANT"

    with pytest.raises(
        GatewayExecutionError
    ) as captured:

        gateway.execute_prediction(
            provider_id,
            invalid,
        )

    assert captured.value.cause_type == (
        "InvalidPredictionRequestError"
    )

    assert provider.execution_count == 0


# ==================================================
# 6. Failure handling
# ==================================================

def test_unavailable_provider(standalone):

    _, _, _, request = standalone

    gateway = IntegrationGateway()

    provider = MockPredictionProvider(
        available=False
    )

    provider_id = gateway.register_provider(
        provider
    )

    with pytest.raises(
        GatewayExecutionError
    ) as captured:

        gateway.execute_prediction(
            provider_id,
            request,
        )

    assert captured.value.cause_type == (
        "ProviderUnavailableError"
    )

    assert captured.value.route_id == (
        provider_id
    )

    assert provider.execution_count == 0


def test_provider_failure_no_retry(
    standalone,
    monkeypatch,
):

    gateway, provider, provider_id, request = (
        standalone
    )

    calls = []

    def fail(request):

        calls.append(request.request_id)

        raise RuntimeError(
            "Test provider failure."
        )

    monkeypatch.setattr(
        provider,
        "predict",
        fail,
    )

    with pytest.raises(
        GatewayExecutionError
    ) as captured:

        gateway.execute_prediction(
            provider_id,
            request,
        )

    assert captured.value.cause_type == (
        "ProviderExecutionError"
    )

    assert len(calls) == 1


def test_no_automatic_provider_fallback(
    standalone,
):

    _, _, _, request = standalone

    gateway = IntegrationGateway()

    unavailable = MockPredictionProvider(
        available=False
    )

    alternative_config = load_mock_config()

    alternative_config["provider_id"] = (
        "test-alternative-provider"
    )

    alternative = MockPredictionProvider(
        config=alternative_config
    )

    selected_id = gateway.register_provider(
        unavailable
    )

    gateway.register_provider(
        alternative
    )

    with pytest.raises(
        GatewayExecutionError
    ):

        gateway.execute_prediction(
            selected_id,
            request,
        )

    assert alternative.execution_count == 0


# ==================================================
# 7. Adapter execution
# ==================================================

@pytest.mark.parametrize(
    "case_index",
    range(6),
)
def test_all_adapter_cases(case_index):

    gateway = IntegrationGateway()

    (
        adapter,
        adapter_id,
        record,
        context,
        expected,
    ) = make_registered_adapter(
        gateway,
        case_index,
    )

    result = gateway.execute_adapter(
        adapter_id,
        record,
        context,
    )

    assert isinstance(
        result,
        GatewayAdaptationResult,
    )

    assert result.result.canonical_record == (
        expected
    )

    assert result.receipt.operation == (
        "adaptation"
    )

    assert result.receipt.execution_mode is None

    assert result.receipt.route_id == (
        adapter_id
    )

    assert adapter.execution_count == 1


def test_adapter_digest_integrity(
    adaptation,
):

    gateway, _, adapter_id, record, context, _ = (
        adaptation
    )

    result = gateway.execute_adapter(
        adapter_id,
        record,
        context,
    )

    assert result.receipt.input_digest == (
        stable_digest({
            "record": asdict(record),
            "context": asdict(context),
        })
    )

    assert result.receipt.output_digest == (
        stable_digest(
            asdict(result.result)
        )
    )


def test_adapter_determinism(adaptation):

    gateway, _, adapter_id, record, context, _ = (
        adaptation
    )

    first = gateway.execute_adapter(
        adapter_id,
        record,
        context,
    )

    second = gateway.execute_adapter(
        adapter_id,
        record,
        context,
    )

    assert first == second


def test_adapter_input_preservation(
    adaptation,
):

    gateway, _, adapter_id, record, context, _ = (
        adaptation
    )

    original_record = deepcopy(record)

    original_context = deepcopy(context)

    gateway.execute_adapter(
        adapter_id,
        record,
        context,
    )

    assert record == original_record

    assert context == original_context


def test_adapter_response_isolation(
    adaptation,
):

    gateway, _, adapter_id, record, context, expected = (
        adaptation
    )

    result = gateway.execute_adapter(
        adapter_id,
        record,
        context,
    )

    result.result.canonical_record[
        "participant_id"
    ] = "MODIFIED"

    repeated = gateway.execute_adapter(
        adapter_id,
        record,
        context,
    )

    assert repeated.result.canonical_record == (
        expected
    )


def test_unsupported_source_version(
    adaptation,
):

    gateway, adapter, adapter_id, record, context, _ = (
        adaptation
    )

    invalid = replace(
        record,
        source_schema_version="99.0.0",
    )

    with pytest.raises(
        GatewayExecutionError
    ) as captured:

        gateway.execute_adapter(
            adapter_id,
            invalid,
            context,
        )

    assert captured.value.cause_type == (
        "UnsupportedExternalInputError"
    )

    assert adapter.execution_count == 0


def test_synthetic_source_rejected(
    adaptation,
):

    gateway, _, adapter_id, record, context, _ = (
        adaptation
    )

    invalid = replace(
        record,
        data_origin="synthetic",
    )

    with pytest.raises(
        GatewayExecutionError
    ) as captured:

        gateway.execute_adapter(
            adapter_id,
            invalid,
            context,
        )

    assert captured.value.cause_type == (
        "InvalidExternalInputError"
    )


def test_unavailable_adapter():

    gateway = IntegrationGateway()

    (
        adapter,
        adapter_id,
        record,
        context,
        _,
    ) = make_registered_adapter(
        gateway,
        case_index=0,
        available=False,
    )

    with pytest.raises(
        GatewayExecutionError
    ) as captured:

        gateway.execute_adapter(
            adapter_id,
            record,
            context,
        )

    assert captured.value.cause_type == (
        "AdapterUnavailableError"
    )

    assert adapter.execution_count == 0


def test_invalid_adapter_context(
    adaptation,
):

    gateway, _, adapter_id, record, _, _ = (
        adaptation
    )

    with pytest.raises(
        GatewayRequestError
    ):

        gateway.execute_adapter(
            adapter_id,
            record,
            context={},
        )


def test_invalid_external_record(
    adaptation,
):

    gateway, _, adapter_id, _, _, _ = (
        adaptation
    )

    with pytest.raises(
        GatewayRequestError
    ):

        gateway.execute_adapter(
            adapter_id,
            object(),
        )


def test_adapter_failure_no_retry(
    adaptation,
    monkeypatch,
):

    gateway, adapter, adapter_id, record, context, _ = (
        adaptation
    )

    calls = []

    def fail(record, context):

        calls.append(record.request_id)

        raise RuntimeError(
            "Adapter execution failure."
        )

    monkeypatch.setattr(
        adapter,
        "adapt",
        fail,
    )

    with pytest.raises(
        GatewayExecutionError
    ) as captured:

        gateway.execute_adapter(
            adapter_id,
            record,
            context,
        )

    assert captured.value.cause_type == (
        "AdapterExecutionError"
    )

    assert len(calls) == 1


# ==================================================
# 8. External prediction bundles
# ==================================================

def test_successful_external_bundle(
    bundle_case,
):

    (
        gateway,
        request,
        prediction_adapter,
        capability_adapter,
        expected_prediction,
        expected_capability,
    ) = bundle_case

    result = (
        gateway.execute_external_prediction_bundle(
            request
        )
    )

    assert isinstance(
        result,
        GatewayBundleResult,
    )

    assert result.bundle_id == (
        request.bundle_id
    )

    assert result.prediction == (
        expected_prediction
    )

    assert result.model_capability == (
        expected_capability
    )

    assert len(result.receipts) == 2

    assert prediction_adapter.execution_count == 1

    assert capability_adapter.execution_count == 1


def test_bundle_receipt_order(bundle_case):

    gateway, request, _, _, _, _ = (
        bundle_case
    )

    result = (
        gateway.execute_external_prediction_bundle(
            request
        )
    )

    assert result.receipts[0].route_id == (
        request.prediction_adapter_id
    )

    assert result.receipts[1].route_id == (
        request.capability_adapter_id
    )


def test_bundle_digest(bundle_case):

    gateway, request, _, _, _, _ = (
        bundle_case
    )

    result = (
        gateway.execute_external_prediction_bundle(
            request
        )
    )

    expected = stable_digest({
        "bundle_id": result.bundle_id,
        "prediction": result.prediction,
        "model_capability": result.model_capability,
        "receipts": [
            asdict(receipt)
            for receipt in result.receipts
        ],
    })

    assert result.bundle_digest == expected


def test_bundle_determinism(bundle_case):

    gateway, request, _, _, _, _ = (
        bundle_case
    )

    first = (
        gateway.execute_external_prediction_bundle(
            request
        )
    )

    second = (
        gateway.execute_external_prediction_bundle(
            request
        )
    )

    assert first == second


def test_bundle_input_preservation(
    bundle_case,
):

    gateway, request, _, _, _, _ = (
        bundle_case
    )

    original = deepcopy(request)

    gateway.execute_external_prediction_bundle(
        request
    )

    assert request == original


def test_bundle_response_isolation(
    bundle_case,
):

    gateway, request, _, _, expected, _ = (
        bundle_case
    )

    result = (
        gateway.execute_external_prediction_bundle(
            request
        )
    )

    result.prediction[
        "scores"
    ][0]["value"] = 0.99

    repeated = (
        gateway.execute_external_prediction_bundle(
            request
        )
    )

    assert repeated.prediction == expected


@pytest.mark.parametrize(
    "field,value",
    [
        ("bundle_id", ""),
        ("prediction_adapter_id", ""),
        ("capability_adapter_id", ""),
        ("observation", None),
        ("feature_set", None),
        ("prediction_record", None),
        ("capability_record", None),
    ],
)
def test_invalid_bundle_request(
    bundle_case,
    field,
    value,
):

    gateway, request, first, second, _, _ = (
        bundle_case
    )

    invalid = replace(
        request,
        **{field: value},
    )

    with pytest.raises(
        GatewayRequestError
    ):

        gateway.execute_external_prediction_bundle(
            invalid
        )

    assert first.execution_count == 0

    assert second.execution_count == 0


def test_wrong_bundle_record_type(
    bundle_case,
):

    gateway, request, first, second, _, _ = (
        bundle_case
    )

    invalid = replace(
        request,
        capability_record=replace(
            request.capability_record,
            record_type="prediction",
        ),
    )

    with pytest.raises(
        GatewayRequestError
    ):

        gateway.execute_external_prediction_bundle(
            invalid
        )

    assert first.execution_count == 0

    assert second.execution_count == 0


def test_wrong_bundle_source_component(
    bundle_case,
):

    gateway, request, _, _, _, _ = (
        bundle_case
    )

    invalid = replace(
        request,
        prediction_record=replace(
            request.prediction_record,
            source_component="C1",
        ),
    )

    with pytest.raises(
        GatewayRequestError
    ):

        gateway.execute_external_prediction_bundle(
            invalid
        )


def test_synthetic_bundle_rejected(
    bundle_case,
):

    gateway, request, _, _, _, _ = (
        bundle_case
    )

    invalid = replace(
        request,
        prediction_record=replace(
            request.prediction_record,
            data_origin="synthetic",
        ),
    )

    with pytest.raises(
        GatewayRequestError
    ):

        gateway.execute_external_prediction_bundle(
            invalid
        )


def test_unknown_bundle_adapter(
    bundle_case,
):

    gateway, request, first, second, _, _ = (
        bundle_case
    )

    invalid = replace(
        request,
        capability_adapter_id="unknown",
    )

    with pytest.raises(
        GatewayRoutingError
    ):

        gateway.execute_external_prediction_bundle(
            invalid
        )

    assert first.execution_count == 0

    assert second.execution_count == 0


def test_incompatible_bundle_adapter(
    bundle_case,
):

    gateway, request, first, second, _, _ = (
        bundle_case
    )

    invalid = replace(
        request,
        capability_adapter_id=(
            request.prediction_adapter_id
        ),
    )

    with pytest.raises(
        GatewayRoutingError
    ):

        gateway.execute_external_prediction_bundle(
            invalid
        )

    assert first.execution_count == 0

    assert second.execution_count == 0


def test_prediction_bundle_failure(
    bundle_case,
):

    gateway, request, _, second, _, _ = (
        bundle_case
    )

    invalid = deepcopy(request)

    invalid.prediction_record.payload[
        "test_record"
    ]["participant_id"] = "WRONG-PARTICIPANT"

    with pytest.raises(
        GatewayBundleError
    ) as captured:

        gateway.execute_external_prediction_bundle(
            invalid
        )

    assert captured.value.stage == (
        "prediction_adaptation"
    )

    assert captured.value.completed_receipts == ()

    assert second.execution_count == 0


def test_capability_bundle_failure():

    (
        gateway,
        request,
        first,
        second,
        _,
        _,
    ) = make_external_bundle_gateway(
        capability_available=False
    )

    with pytest.raises(
        GatewayBundleError
    ) as captured:

        gateway.execute_external_prediction_bundle(
            request
        )

    assert captured.value.stage == (
        "capability_adaptation"
    )

    assert len(
        captured.value.completed_receipts
    ) == 1

    assert first.execution_count == 1

    assert second.execution_count == 0


def test_bundle_model_identity_mismatch(
    bundle_case,
):

    gateway, request, _, _, _, _ = (
        bundle_case
    )

    invalid = deepcopy(request)

    invalid.capability_record.payload[
        "test_record"
    ]["model_information"][
        "model_id"
    ] = "WRONG-MODEL"

    with pytest.raises(
        GatewayBundleError
    ) as captured:

        gateway.execute_external_prediction_bundle(
            invalid
        )

    assert captured.value.stage == (
        "capability_adaptation"
    )

    assert len(
        captured.value.completed_receipts
    ) == 1


def test_bundle_feature_order_mismatch(
    bundle_case,
):

    gateway, request, _, _, _, _ = (
        bundle_case
    )

    invalid = deepcopy(request)

    invalid.capability_record.payload[
        "test_record"
    ]["input_information"][
        "feature_names"
    ].reverse()

    with pytest.raises(
        GatewayBundleError
    ):

        gateway.execute_external_prediction_bundle(
            invalid
        )


# ==================================================
# 9. Receipt and digest integrity
# ==================================================

def test_receipt_determinism():

    arguments = {
        "operation": "prediction",
        "request_id": "TEST-REQ001",
        "route_id": "test-provider",
        "route_version": "1.0.0",
        "execution_mode": "standalone",
        "input_digest": "a" * 64,
        "output_digest": "b" * 64,
    }

    first = build_receipt(**arguments)

    second = build_receipt(**arguments)

    assert first == second

    assert first.receipt_id.startswith(
        "GW-RCP-"
    )


def test_receipt_changes_with_output():

    arguments = {
        "operation": "prediction",
        "request_id": "TEST-REQ001",
        "route_id": "test-provider",
        "route_version": "1.0.0",
        "execution_mode": "standalone",
        "input_digest": "a" * 64,
        "output_digest": "b" * 64,
    }

    first = build_receipt(**arguments)

    arguments["output_digest"] = "c" * 64

    second = build_receipt(**arguments)

    assert first.receipt_id != (
        second.receipt_id
    )


def test_receipt_has_no_raw_payload(
    standalone,
):

    gateway, _, provider_id, request = (
        standalone
    )

    result = gateway.execute_prediction(
        provider_id,
        request,
    )

    receipt = asdict(result.receipt)

    for field in (
        "payload",
        "observation",
        "feature_set",
        "prediction",
        "evidence",
    ):

        assert field not in receipt


def test_digest_key_order():

    assert stable_digest({
        "a": 1,
        "b": 2,
    }) == stable_digest({
        "b": 2,
        "a": 1,
    })
