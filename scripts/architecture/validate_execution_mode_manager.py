
from __future__ import annotations

import sys

from copy import deepcopy
from dataclasses import replace

from execution_mode_manager import (
    INTERFACE_VERSION,
    ExecutionModeManager,
    DependencyReadinessError,
    ModePolicyError,
    ManagedExecutionError,
    load_config,
    validate_config,
)

from integration_gateway import (
    IntegrationGateway,
)

from mock_prediction_provider import (
    MockPredictionProvider,
)

from validate_integration_gateway import (
    make_standalone_gateway,
    make_registered_adapter,
    make_external_bundle_gateway,
)

from validate_mock_prediction_provider import (
    make_example_request,
    make_missing_request,
)


def require(condition, message):

    if not condition:

        raise ValueError(message)


# ==================================================
# 1. Test fixture helpers
# ==================================================

def declare_fixture_readiness(
    manager,
    component_id,
):

    return manager.set_dependency_readiness(
        component_id=component_id,
        status="verified",
        reason=(
            "Hypothetical integration "
            "test fixture only."
        ),
        evidence_reference=(
            f"TEST-FIXTURE-{component_id}"
        ),
    )


def make_standalone_manager():

    (
        gateway,
        provider,
        provider_id,
        request,
    ) = make_standalone_gateway()

    manager = ExecutionModeManager(
        gateway
    )

    return (
        manager,
        gateway,
        provider,
        provider_id,
        request,
    )


def make_integrated_manager(
    capability_available=True,
):

    (
        gateway,
        request,
        prediction_adapter,
        capability_adapter,
        expected_prediction,
        expected_capability,
    ) = make_external_bundle_gateway(
        capability_available=(
            capability_available
        )
    )

    manager = ExecutionModeManager(
        gateway
    )

    declare_fixture_readiness(
        manager,
        "C3",
    )

    manager.transition_to(
        "integrated",
        reason=(
            "Hypothetical integrated "
            "mode validation."
        ),
    )

    return (
        manager,
        gateway,
        request,
        prediction_adapter,
        capability_adapter,
        expected_prediction,
        expected_capability,
    )


# ==================================================
# 2. Validation pipeline
# ==================================================

def main():

    print("=" * 60)
    print("C4 - EXECUTION MODE MANAGER VALIDATION")
    print("=" * 60)

    print(
        "\nExternal readiness declarations: "
        "TEST FIXTURES ONLY"
    )

    try:

        require(
            validate_config(load_config()) == [],
            "Invalid configuration.",
        )

        print("Configuration: PASSED")

        (
            manager,
            gateway,
            provider,
            provider_id,
            request,
        ) = make_standalone_manager()

        require(
            manager.active_mode == "standalone",
            "Incorrect default mode.",
        )

        require(
            all(
                item.status == "unknown"
                for item in (
                    manager.get_snapshot()
                    .dependencies
                )
            ),
            "Unexpected initial readiness.",
        )

        print("Default standalone mode: PASSED")
        print("Initial dependency state: PASSED")

        first = manager.execute_prediction(
            provider_id,
            request,
        )

        second = manager.execute_prediction(
            provider_id,
            request,
        )

        require(
            first == second,
            "Non-deterministic execution context.",
        )

        require(
            first.result.response.prediction[
                "scores"
            ][0]["value"] == 0.20,
            "Unexpected standalone score.",
        )

        require(
            first.context.active_mode
            == "standalone",
            "Incorrect execution context.",
        )

        require(
            first.context.gateway_receipt_ids
            == (
                first.result.receipt.receipt_id,
            ),
            "Receipt linkage failed.",
        )

        print("Standalone prediction: PASSED")
        print("Deterministic context: PASSED")
        print("Gateway receipt linkage: PASSED")

        missing = manager.execute_prediction(
            provider_id,
            make_missing_request(request),
        )

        require(
            missing.result.response.prediction[
                "prediction_status"
            ] == "insufficient_input",
            "Missing input outcome changed.",
        )

        print("Insufficient input handling: PASSED")

        try:

            manager.transition_to(
                "integrated",
                reason="Unverified transition test.",
            )

        except DependencyReadinessError:

            pass

        else:

            raise ValueError(
                "Unverified integrated "
                "transition accepted."
            )

        require(
            manager.active_mode == "standalone",
            "Rejected transition changed mode.",
        )

        require(
            manager.get_transition_history() == (),
            "Rejected transition changed history.",
        )

        print("Unverified transition rejection: PASSED")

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

        try:

            manager.execute_adapter(
                adapter_id,
                record,
                context,
            )

        except ModePolicyError:

            pass

        else:

            raise ValueError(
                "Standalone adapter execution "
                "was accepted."
            )

        print("Standalone adapter isolation: PASSED")

        transition = manager.transition_to(
            "hybrid",
            reason="Test hybrid execution policy.",
        )

        require(
            transition.previous_mode
            == "standalone",
            "Incorrect previous mode.",
        )

        require(
            manager.active_mode == "hybrid",
            "Hybrid transition failed.",
        )

        print("Explicit hybrid transition: PASSED")

        require(
            not manager.assess_provider(
                provider_id
            )["eligible"],
            "Standalone-only mock provider "
            "accepted in hybrid mode.",
        )

        print("Provider mode compatibility: PASSED")

        try:

            manager.execute_adapter(
                adapter_id,
                record,
                context,
            )

        except DependencyReadinessError:

            pass

        else:

            raise ValueError(
                "Unverified external adapter "
                "was executed."
            )

        print("Adapter readiness enforcement: PASSED")

        declare_fixture_readiness(
            manager,
            "C1",
        )

        adapted = manager.execute_adapter(
            adapter_id,
            record,
            context,
        )

        require(
            adapted.result.result.canonical_record
            == expected,
            "Unexpected hybrid adapter output.",
        )

        require(
            adapted.context.active_mode
            == "hybrid",
            "Incorrect hybrid context.",
        )

        print("Hybrid adapter execution: PASSED")

        # Integrated mode with hypothetical
        # C3 prediction and capability records.

        (
            integrated,
            _,
            bundle_request,
            prediction_adapter,
            capability_adapter,
            expected_prediction,
            expected_capability,
        ) = make_integrated_manager()

        require(
            expected_prediction["execution_mode"]
            == "integrated",
            "Step 10 bundle fixture must use "
            "integrated execution mode.",
        )

        original_bundle = deepcopy(
            bundle_request
        )

        bundle = (
            integrated
            .execute_external_prediction_bundle(
                bundle_request
            )
        )

        require(
            bundle.result.prediction
            == expected_prediction,
            "Integrated prediction mismatch.",
        )

        require(
            bundle.result.model_capability
            == expected_capability,
            "Integrated capability mismatch.",
        )

        require(
            len(
                bundle.context.gateway_receipt_ids
            ) == 2,
            "Bundle receipt linkage failed.",
        )

        require(
            bundle_request == original_bundle,
            "Bundle request changed.",
        )

        print("Integrated fixture execution: PASSED")
        print("Integrated bundle provenance: PASSED")

        integrated.set_dependency_readiness(
            component_id="C3",
            status="unavailable",
            reason="Simulated dependency outage.",
        )

        try:

            integrated.execute_external_prediction_bundle(
                bundle_request
            )

        except DependencyReadinessError:

            pass

        else:

            raise ValueError(
                "Execution continued after "
                "dependency readiness loss."
            )

        require(
            integrated.active_mode == "integrated",
            "Unexpected automatic mode transition.",
        )

        require(
            prediction_adapter.execution_count == 1
            and capability_adapter.execution_count == 1,
            "Blocked bundle was executed.",
        )

        print("Dependency readiness loss: PASSED")
        print("No automatic fallback: PASSED")

        integrated.transition_to(
            "standalone",
            reason="Explicit recovery transition.",
        )

        require(
            integrated.active_mode == "standalone",
            "Explicit recovery failed.",
        )

        print("Explicit recovery transition: PASSED")

        # Runtime provider unavailability.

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

        unavailable_manager = (
            ExecutionModeManager(
                unavailable_gateway
            )
        )

        try:

            unavailable_manager.execute_prediction(
                unavailable_id,
                make_example_request(),
            )

        except ManagedExecutionError:

            pass

        else:

            raise ValueError(
                "Unavailable provider accepted."
            )

        require(
            unavailable_manager.active_mode
            == "standalone",
            "Failure changed active mode.",
        )

        require(
            unavailable_provider.execution_count
            == 0,
            "Unavailable provider was executed.",
        )

        print("Runtime unavailability handling: PASSED")

        print("\nVALIDATION PASSED")
        print("Interface version:", INTERFACE_VERSION)
        print("Supported modes: 3")
        print("Default mode: standalone")
        print("Supported external dependencies: 3")
        print("Standalone example score: 0.2")
        print("Integrated bundle receipts: 2")
        print("Automatic transitions: disabled")
        print("Silent fallback: disabled")
        print("Automatic retry: disabled")
        print("Actual upstream readiness: NOT VERIFIED")
        print("Actual trained model execution: false")
        print("Clinical assessment: false")

        return 0

    except Exception as error:

        print(
            f"\nVALIDATION FAILED: {error}"
        )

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
