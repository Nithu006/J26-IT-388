
from __future__ import annotations

import sys

from copy import deepcopy
from dataclasses import replace

from integration_gateway import (
    INTERFACE_VERSION,
    IntegrationGateway,
    ExternalPredictionBundleRequest,
    GatewayRegistrationError,
    GatewayRoutingError,
    GatewayExecutionError,
    GatewayBundleError,
)

from mock_prediction_provider import (
    MockPredictionProvider,
)

from validate_mock_prediction_provider import (
    make_example_request,
    make_missing_request,
)

from external_adapter import (
    AdapterContext,
    FieldMappingAdapter,
)

from validate_external_adapter import (
    make_test_cases,
    make_test_adapter,
)


def require(condition, message):

    if not condition:
        raise ValueError(message)


# ==================================================
# 1. Standalone gateway fixture
# ==================================================

def make_standalone_gateway():

    gateway = IntegrationGateway()

    provider = MockPredictionProvider(
        scenario_name="gradual_increase",
        sequence_index=0,
    )

    provider_id = gateway.register_provider(
        provider
    )

    request = make_example_request()

    return (
        gateway,
        provider,
        provider_id,
        request,
    )


# ==================================================
# 2. External adapter fixtures
# ==================================================

def make_registered_adapter(
    gateway,
    case_index,
    available=True,
):

    cases = make_test_cases()

    (
        component,
        record_type,
        expected,
        context,
    ) = cases[case_index]

    original_adapter, record = (
        make_test_adapter(
            component,
            record_type,
            expected,
            available=available,
        )
    )

    # Step 9 test adapters identify components.
    # The gateway requires a distinct route ID
    # for each separately registered adapter.

    descriptor = replace(
        original_adapter.describe(),
        adapter_id=(
            f"test-{component.lower()}"
            f"-{record_type}-adapter"
        ),
    )

    mapping = {
        field: f"test_record.{field}"
        for field in expected
    }

    adapter = FieldMappingAdapter(
        descriptor=descriptor,
        mappings={
            record_type: mapping,
        },
        available=available,
    )

    adapter_id = gateway.register_adapter(
        adapter
    )

    return (
        adapter,
        adapter_id,
        record,
        context,
        expected,
    )


# ==================================================
# 3. External bundle fixture
# ==================================================

def make_external_bundle_gateway(
    capability_available=True,
):

    gateway = IntegrationGateway()

    (
        prediction_adapter,
        prediction_adapter_id,
        prediction_record,
        prediction_context,
        expected_prediction,
    ) = make_registered_adapter(
        gateway,
        case_index=4,
    )

    (
        capability_adapter,
        capability_adapter_id,
        capability_record,
        _,
        expected_capability,
    ) = make_registered_adapter(
        gateway,
        case_index=5,
        available=capability_available,
    )

    request = ExternalPredictionBundleRequest(
        bundle_id="TEST-GW-BUNDLE001",
        prediction_adapter_id=(
            prediction_adapter_id
        ),
        capability_adapter_id=(
            capability_adapter_id
        ),
        prediction_record=prediction_record,
        capability_record=capability_record,
        observation=deepcopy(
            prediction_context.observation
        ),
        feature_set=deepcopy(
            prediction_context.feature_set
        ),
    )

    return (
        gateway,
        request,
        prediction_adapter,
        capability_adapter,
        expected_prediction,
        expected_capability,
    )


# ==================================================
# 4. Validation pipeline
# ==================================================

def main():

    print("=" * 60)
    print("C4 - INTEGRATION GATEWAY VALIDATION")
    print("=" * 60)

    try:

        (
            gateway,
            provider,
            provider_id,
            request,
        ) = make_standalone_gateway()

        original_request = deepcopy(request)

        require(
            len(gateway.list_providers()) == 1,
            "Provider registration failed.",
        )

        print("\nProvider registration: PASSED")

        first = gateway.execute_prediction(
            provider_id,
            request,
        )

        second = gateway.execute_prediction(
            provider_id,
            request,
        )

        require(
            first == second,
            "Deterministic gateway execution failed.",
        )

        require(
            request == original_request,
            "Prediction request changed.",
        )

        require(
            first.response.prediction[
                "scores"
            ][0]["value"] == 0.20,
            "Unexpected mock score.",
        )

        require(
            first.receipt.fallback_used is False,
            "Unexpected fallback.",
        )

        require(
            first.receipt.retry_count == 0,
            "Unexpected retry.",
        )

        print("Standalone prediction: PASSED")
        print("Deterministic execution: PASSED")
        print("Execution receipt: PASSED")

        missing_request = make_missing_request(
            request
        )

        missing_result = (
            gateway.execute_prediction(
                provider_id,
                missing_request,
            )
        )

        require(
            missing_result.response.prediction[
                "prediction_status"
            ] == "insufficient_input",
            "Missing input outcome was not preserved.",
        )

        require(
            missing_result.receipt.execution_status
            == "completed",
            "Gateway execution status mismatch.",
        )

        print("Insufficient input handling: PASSED")

        try:

            gateway.register_provider(
                provider
            )

        except GatewayRegistrationError:

            pass

        else:

            raise ValueError(
                "Duplicate registration accepted."
            )

        print("Duplicate registration rejection: PASSED")

        try:

            gateway.execute_prediction(
                "unknown-provider",
                request,
            )

        except GatewayRoutingError:

            pass

        else:

            raise ValueError(
                "Unknown provider accepted."
            )

        print("Unknown route rejection: PASSED")

        # Unavailable provider in a separate gateway.

        unavailable_gateway = IntegrationGateway()

        unavailable_provider = (
            MockPredictionProvider(
                available=False
            )
        )

        unavailable_id = (
            unavailable_gateway.register_provider(
                unavailable_provider
            )
        )

        try:

            unavailable_gateway.execute_prediction(
                unavailable_id,
                request,
            )

        except GatewayExecutionError as error:

            require(
                error.cause_type
                == "ProviderUnavailableError",
                "Unexpected provider failure type.",
            )

        else:

            raise ValueError(
                "Unavailable provider accepted."
            )

        print("Unavailable provider handling: PASSED")

        # All six Step 9 adapter cases.

        adapter_count = 0

        for case_index in range(6):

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

            original_record = deepcopy(record)

            original_context = deepcopy(context)

            result = gateway.execute_adapter(
                adapter_id,
                record,
                context,
            )

            require(
                result.result.canonical_record
                == expected,
                "Canonical adapter output mismatch.",
            )

            require(
                record == original_record
                and context == original_context,
                "Adapter input changed.",
            )

            require(
                result.receipt.operation
                == "adaptation",
                "Invalid adapter receipt.",
            )

            adapter_count += 1

            print(
                f"{record.source_component} / "
                f"{record.record_type}: PASSED"
            )

        require(
            len(gateway.list_adapters()) == 6,
            "Adapter registry count mismatch.",
        )

        # External prediction and capability bundle.

        (
            bundle_gateway,
            bundle_request,
            prediction_adapter,
            capability_adapter,
            expected_prediction,
            expected_capability,
        ) = make_external_bundle_gateway()

        original_bundle = deepcopy(
            bundle_request
        )

        bundle = (
            bundle_gateway
            .execute_external_prediction_bundle(
                bundle_request
            )
        )

        require(
            bundle.prediction
            == expected_prediction,
            "Bundle prediction mismatch.",
        )

        require(
            bundle.model_capability
            == expected_capability,
            "Bundle capability mismatch.",
        )

        require(
            len(bundle.receipts) == 2,
            "Bundle receipt count mismatch.",
        )

        require(
            bundle_request == original_bundle,
            "Bundle request changed.",
        )

        require(
            prediction_adapter.execution_count == 1
            and capability_adapter.execution_count == 1,
            "Unexpected bundle execution count.",
        )

        print("External prediction bundle: PASSED")
        print("Model alignment: PASSED")

        # Partial bundle failure must not return
        # a successful complete bundle.

        (
            failing_gateway,
            failing_request,
            first_adapter,
            second_adapter,
            _,
            _,
        ) = make_external_bundle_gateway(
            capability_available=False
        )

        try:

            failing_gateway.execute_external_prediction_bundle(
                failing_request
            )

        except GatewayBundleError as error:

            require(
                error.stage
                == "capability_adaptation",
                "Unexpected bundle failure stage.",
            )

            require(
                len(error.completed_receipts) == 1,
                "Completed receipt was not preserved.",
            )

            require(
                first_adapter.execution_count == 1
                and second_adapter.execution_count == 0,
                "Unexpected failed bundle execution.",
            )

        else:

            raise ValueError(
                "Incomplete bundle was accepted."
            )

        print("Partial bundle failure handling: PASSED")

        print("\nVALIDATION PASSED")

        print(
            "Gateway interface:",
            INTERFACE_VERSION,
        )

        print(
            "Registered providers:",
            len(gateway.list_providers()),
        )

        print(
            "Registered adapters:",
            len(gateway.list_adapters()),
        )

        print(
            "Adapter cases validated:",
            adapter_count,
        )

        print(
            "Standalone example score:",
            first.response.prediction[
                "scores"
            ][0]["value"],
        )

        print(
            "Bundle receipts:",
            len(bundle.receipts),
        )

        print("Routing strategy: explicit")
        print("Silent fallback: disabled")
        print("Automatic retry: disabled")
        print("Actual upstream compatibility: NOT VERIFIED")
        print("Actual trained model execution: false")
        print("Clinical assessment: false")

        return 0

    except Exception as error:

        print(
            f"\nVALIDATION FAILED: {error}"
        )

        # Show underlying errors when execution
        # exceptions contain a chained cause.

        cause = error.__cause__

        while cause is not None:

            print(
                f"CAUSE: {type(cause).__name__}: "
                f"{cause}"
            )

            cause = cause.__cause__

        return 1


if __name__ == "__main__":
    sys.exit(main())
