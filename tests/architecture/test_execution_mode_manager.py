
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


from execution_mode_manager import (
    INTERFACE_VERSION,
    SUPPORTED_MODES,
    SUPPORTED_DEPENDENCIES,
    READINESS_STATES,
    ExecutionModeManager,
    ModeConfigurationError,
    InvalidModeError,
    ModeTransitionError,
    DependencyReadinessError,
    ModePolicyError,
    ModeRequestError,
    ManagedExecutionError,
    ManagedPredictionResult,
    ManagedAdaptationResult,
    ManagedBundleResult,
    load_config,
    validate_config,
)

from integration_gateway import (
    IntegrationGateway,
    GatewayRoutingError,
)

from mock_prediction_provider import (
    MockPredictionProvider,
    load_config as load_mock_config,
)

from validate_execution_mode_manager import (
    make_standalone_manager,
    make_integrated_manager,
    declare_fixture_readiness,
)

from validate_integration_gateway import (
    make_registered_adapter,
)

from validate_mock_prediction_provider import (
    make_example_request,
    make_missing_request,
)


@pytest.fixture
def standalone():

    return make_standalone_manager()


@pytest.fixture
def manager():

    return ExecutionModeManager(
        IntegrationGateway()
    )


@pytest.fixture
def integrated():

    return make_integrated_manager()


@pytest.fixture
def hybrid_adapter():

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

    manager = ExecutionModeManager(
        gateway
    )

    manager.transition_to(
        "hybrid",
        reason="Hybrid fixture.",
    )

    declare_fixture_readiness(
        manager,
        "C1",
    )

    return (
        manager,
        gateway,
        adapter,
        adapter_id,
        record,
        context,
        expected,
    )


# ==================================================
# 1. Configuration
# ==================================================

def test_interface_version():

    assert INTERFACE_VERSION == (
        "execution-mode-manager-v1.0.0"
    )


def test_supported_modes():

    assert SUPPORTED_MODES == (
        "standalone",
        "hybrid",
        "integrated",
    )


def test_valid_configuration():

    assert validate_config(
        load_config()
    ) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("config_version", "invalid"),
        ("interface_version", "invalid"),
        ("default_mode", "hybrid"),
        ("allow_automatic_transition", True),
        ("allow_silent_fallback", True),
        ("allow_automatic_retry", True),
        ("require_transition_reason", False),
        ("require_explicit_route_selection", False),
        ("supported_dependencies", []),
        ("allow_silent_fallback", 0),
        ("require_transition_reason", 1),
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
        ModeConfigurationError
    ):

        ExecutionModeManager(
            IntegrationGateway(),
            config=config,
        )


@pytest.mark.parametrize(
    "mode,field,value",
    [
        (
            "standalone",
            "allow_external_adapters",
            True,
        ),
        (
            "standalone",
            "allowed_data_origins",
            ["external"],
        ),
        (
            "standalone",
            "allowed_prediction_origins",
            ["external_model"],
        ),
        (
            "integrated",
            "allowed_prediction_origins",
            ["simulated"],
        ),
        (
            "integrated",
            "required_verified_dependencies",
            [],
        ),
        (
            "integrated",
            "allowed_data_origins",
            ["mixed"],
        ),
        (
            "hybrid",
            "allow_external_prediction_bundle",
            False,
        ),
    ],
)
def test_invalid_nested_policy(
    mode,
    field,
    value,
):

    config = load_config()

    config["modes"][mode][field] = value

    assert validate_config(config)


def test_unknown_configuration_field():

    config = load_config()

    config["unexpected"] = True

    assert validate_config(config)


def test_missing_configuration_field():

    config = load_config()

    del config["modes"]

    assert validate_config(config)


@pytest.mark.parametrize(
    "value",
    [[], False, 1, "invalid"],
)
def test_invalid_configuration_type(value):

    assert validate_config(value)


def test_invalid_gateway():

    with pytest.raises(
        ModeConfigurationError
    ):

        ExecutionModeManager(object())


def test_configuration_defensive_copy():

    config = load_config()

    manager = ExecutionModeManager(
        IntegrationGateway(),
        config=config,
    )

    config["modes"]["standalone"][
        "allow_external_adapters"
    ] = True

    assert manager.get_policy()[
        "allow_external_adapters"
    ] is False


# ==================================================
# 2. Initial state and snapshots
# ==================================================

def test_default_mode(manager):

    assert manager.active_mode == "standalone"


def test_initial_transition_history(manager):

    assert manager.get_transition_history() == ()


@pytest.mark.parametrize(
    "component",
    SUPPORTED_DEPENDENCIES,
)
def test_initial_dependency_state(
    manager,
    component,
):

    record = (
        manager.get_dependency_readiness(
            component
        )
    )

    assert record.status == "unknown"

    assert record.evidence_reference is None


def test_snapshot_determinism(manager):

    assert manager.get_snapshot() == (
        manager.get_snapshot()
    )


def test_snapshot_changes_after_transition(
    manager,
):

    original = manager.get_snapshot()

    manager.transition_to(
        "hybrid",
        reason="Snapshot test.",
    )

    updated = manager.get_snapshot()

    assert updated.state_digest != (
        original.state_digest
    )

    assert updated.transition_count == 1


def test_policy_defensive_copy(manager):

    policy = manager.get_policy()

    policy["allowed_data_origins"].append(
        "external"
    )

    assert manager.get_policy()[
        "allowed_data_origins"
    ] == ["synthetic"]


@pytest.mark.parametrize(
    "mode",
    ["unknown", "", 123, [], {}],
)
def test_invalid_policy_lookup(
    manager,
    mode,
):

    with pytest.raises(InvalidModeError):

        manager.get_policy(mode)


# ==================================================
# 3. Dependency readiness
# ==================================================

@pytest.mark.parametrize(
    "status",
    READINESS_STATES,
)
def test_supported_readiness_states(
    manager,
    status,
):

    record = manager.set_dependency_readiness(
        component_id="C3",
        status=status,
        reason="Test readiness.",
        evidence_reference=(
            "TEST-EVIDENCE"
            if status == "verified"
            else None
        ),
    )

    assert record.status == status


@pytest.mark.parametrize(
    "component",
    ["C4", "C5", "", None, [], 123],
)
def test_invalid_dependency(
    manager,
    component,
):

    with pytest.raises(
        DependencyReadinessError
    ):

        manager.get_dependency_readiness(
            component
        )


@pytest.mark.parametrize(
    "status",
    ["ready", "", None, [], 123],
)
def test_invalid_readiness_status(
    manager,
    status,
):

    with pytest.raises(
        DependencyReadinessError
    ):

        manager.set_dependency_readiness(
            component_id="C3",
            status=status,
            reason="Invalid state test.",
        )


@pytest.mark.parametrize(
    "reason",
    ["", "   ", None, 123],
)
def test_invalid_readiness_reason(
    manager,
    reason,
):

    with pytest.raises(
        DependencyReadinessError
    ):

        manager.set_dependency_readiness(
            component_id="C3",
            status="unavailable",
            reason=reason,
        )


@pytest.mark.parametrize(
    "reference",
    [None, "", "  ", 123, []],
)
def test_verified_readiness_requires_reference(
    manager,
    reference,
):

    with pytest.raises(
        DependencyReadinessError
    ):

        manager.set_dependency_readiness(
            component_id="C3",
            status="verified",
            reason="Verification test.",
            evidence_reference=reference,
        )


def test_readiness_update_changes_snapshot(
    manager,
):

    original = manager.get_snapshot()

    declare_fixture_readiness(
        manager,
        "C3",
    )

    updated = manager.get_snapshot()

    assert updated.state_digest != (
        original.state_digest
    )

    assert updated.active_mode == (
        original.active_mode
    )


def test_readiness_does_not_activate_mode(
    manager,
):

    declare_fixture_readiness(
        manager,
        "C3",
    )

    assert manager.active_mode == "standalone"


def test_standalone_readiness(manager):

    result = manager.assess_mode_readiness()

    assert result["dependency_ready"] is True

    assert result["required_dependencies"] == ()

    assert result[
        "route_availability_checked"
    ] is False


def test_hybrid_readiness(manager):

    result = manager.assess_mode_readiness(
        "hybrid"
    )

    assert result["dependency_ready"] is True


def test_integrated_readiness_unknown(manager):

    result = manager.assess_mode_readiness(
        "integrated"
    )

    assert result["dependency_ready"] is False

    assert result[
        "unverified_dependencies"
    ] == ("C3",)


def test_integrated_readiness_verified(manager):

    declare_fixture_readiness(
        manager,
        "C3",
    )

    result = manager.assess_mode_readiness(
        "integrated"
    )

    assert result["dependency_ready"] is True


def test_c1_c2_not_substitute_for_c3(manager):

    declare_fixture_readiness(
        manager,
        "C1",
    )

    declare_fixture_readiness(
        manager,
        "C2",
    )

    assert not manager.assess_mode_readiness(
        "integrated"
    )["dependency_ready"]


# ==================================================
# 4. Explicit transitions
# ==================================================

@pytest.mark.parametrize(
    "source,target",
    [
        ("standalone", "hybrid"),
        ("standalone", "integrated"),
        ("hybrid", "standalone"),
        ("hybrid", "integrated"),
        ("integrated", "standalone"),
        ("integrated", "hybrid"),
    ],
)
def test_all_explicit_transitions(
    manager,
    source,
    target,
):

    declare_fixture_readiness(
        manager,
        "C3",
    )

    if source != "standalone":

        manager.transition_to(
            source,
            reason="Initial test mode.",
        )

    transition = manager.transition_to(
        target,
        reason="Explicit transition test.",
    )

    assert transition.previous_mode == source

    assert transition.target_mode == target

    assert manager.active_mode == target


@pytest.mark.parametrize(
    "mode",
    ["unknown", "", None, 123, []],
)
def test_invalid_target_mode(
    manager,
    mode,
):

    original = manager.get_snapshot()

    with pytest.raises(InvalidModeError):

        manager.transition_to(
            mode,
            reason="Invalid transition.",
        )

    assert manager.get_snapshot() == original


@pytest.mark.parametrize(
    "reason",
    ["", "   ", None, 123],
)
def test_transition_requires_reason(
    manager,
    reason,
):

    with pytest.raises(
        ModeTransitionError
    ):

        manager.transition_to(
            "hybrid",
            reason=reason,
        )

    assert manager.active_mode == "standalone"


def test_same_mode_transition_rejected(manager):

    with pytest.raises(
        ModeTransitionError
    ):

        manager.transition_to(
            "standalone",
            reason="Same mode.",
        )

    assert manager.get_transition_history() == ()


@pytest.mark.parametrize(
    "status",
    [
        "unknown",
        "unavailable",
        "available_unverified",
    ],
)
def test_integrated_transition_blocked(
    manager,
    status,
):

    manager.set_dependency_readiness(
        component_id="C3",
        status=status,
        reason="Unverified test dependency.",
    )

    original = manager.get_snapshot()

    with pytest.raises(
        DependencyReadinessError
    ):

        manager.transition_to(
            "integrated",
            reason="Blocked transition.",
        )

    assert manager.get_snapshot() == original

    assert manager.get_transition_history() == ()


def test_transition_history_order(manager):

    manager.transition_to(
        "hybrid",
        reason="First transition.",
    )

    manager.transition_to(
        "standalone",
        reason="Second transition.",
    )

    history = manager.get_transition_history()

    assert len(history) == 2

    assert history[0].transition_index == 1

    assert history[1].transition_index == 2

    assert history[0].transition_id != (
        history[1].transition_id
    )


def test_transition_identity_determinism():

    first = ExecutionModeManager(
        IntegrationGateway()
    )

    second = ExecutionModeManager(
        IntegrationGateway()
    )

    assert first.transition_to(
        "hybrid",
        reason="Same transition.",
    ) == second.transition_to(
        "hybrid",
        reason="Same transition.",
    )


# ==================================================
# 5. Provider eligibility
# ==================================================

def test_standalone_provider_eligible(
    standalone,
):

    manager, _, _, provider_id, _ = standalone

    result = manager.assess_provider(
        provider_id
    )

    assert result["eligible"] is True

    assert result["reasons"] == ()

    assert result[
        "runtime_availability_checked"
    ] is False


@pytest.mark.parametrize(
    "mode",
    ["hybrid", "integrated"],
)
def test_mock_provider_mode_restriction(
    standalone,
    mode,
):

    manager, _, _, provider_id, _ = standalone

    declare_fixture_readiness(
        manager,
        "C3",
    )

    manager.transition_to(
        mode,
        reason="Provider restriction test.",
    )

    result = manager.assess_provider(
        provider_id
    )

    assert result["eligible"] is False

    assert "provider_mode_unsupported" in (
        result["reasons"]
    )


def test_unknown_provider(standalone):

    manager, _, _, _, _ = standalone

    with pytest.raises(
        GatewayRoutingError
    ):

        manager.assess_provider(
            "unknown-provider"
        )


def test_integrated_rejects_simulated_origin(
    standalone,
):

    manager, _, _, provider_id, _ = standalone

    declare_fixture_readiness(
        manager,
        "C3",
    )

    manager.transition_to(
        "integrated",
        reason="Origin policy test.",
    )

    assessment = manager.assess_provider(
        provider_id
    )

    assert "prediction_origin_not_permitted" in (
        assessment["reasons"]
    )


# ==================================================
# 6. Managed standalone prediction
# ==================================================

def test_managed_prediction(standalone):

    manager, _, _, provider_id, request = (
        standalone
    )

    result = manager.execute_prediction(
        provider_id,
        request,
    )

    assert isinstance(
        result,
        ManagedPredictionResult,
    )

    assert result.result.response.prediction[
        "scores"
    ][0]["value"] == 0.20

    assert result.context.active_mode == (
        "standalone"
    )

    assert result.context.fallback_used is False


def test_prediction_context_receipt_link(
    standalone,
):

    manager, _, _, provider_id, request = (
        standalone
    )

    result = manager.execute_prediction(
        provider_id,
        request,
    )

    assert result.context.gateway_receipt_ids == (
        result.result.receipt.receipt_id,
    )


def test_prediction_context_determinism(
    standalone,
):

    manager, _, _, provider_id, request = (
        standalone
    )

    first = manager.execute_prediction(
        provider_id,
        request,
    )

    second = manager.execute_prediction(
        provider_id,
        request,
    )

    assert first == second


def test_prediction_context_state_digest(
    standalone,
):

    manager, _, _, provider_id, request = (
        standalone
    )

    snapshot = manager.get_snapshot()

    result = manager.execute_prediction(
        provider_id,
        request,
    )

    assert result.context.state_digest == (
        snapshot.state_digest
    )


def test_context_changes_after_mode_cycle(
    standalone,
):

    manager, _, _, provider_id, request = (
        standalone
    )

    first = manager.execute_prediction(
        provider_id,
        request,
    )

    manager.transition_to(
        "hybrid",
        reason="Mode cycle test.",
    )

    manager.transition_to(
        "standalone",
        reason="Return to standalone.",
    )

    second = manager.execute_prediction(
        provider_id,
        request,
    )

    assert first.result == second.result

    assert first.context.context_id != (
        second.context.context_id
    )

    assert second.context.transition_count == 2


def test_prediction_input_preservation(
    standalone,
):

    manager, _, _, provider_id, request = (
        standalone
    )

    original = deepcopy(request)

    manager.execute_prediction(
        provider_id,
        request,
    )

    assert request == original


def test_insufficient_input_preserved(
    standalone,
):

    manager, _, _, provider_id, request = (
        standalone
    )

    result = manager.execute_prediction(
        provider_id,
        make_missing_request(request),
    )

    assert result.result.response.prediction[
        "prediction_status"
    ] == "insufficient_input"

    assert result.result.response.prediction[
        "scores"
    ][0]["value"] is None


@pytest.mark.parametrize(
    "mode",
    ["hybrid", "integrated", "unknown", None],
)
def test_request_mode_mismatch(
    standalone,
    mode,
):

    manager, _, provider, provider_id, request = (
        standalone
    )

    with pytest.raises(ModePolicyError):

        manager.execute_prediction(
            provider_id,
            replace(
                request,
                execution_mode=mode,
            ),
        )

    assert provider.execution_count == 0


@pytest.mark.parametrize(
    "origin",
    ["external", "mixed", "unknown", None],
)
def test_standalone_origin_restriction(
    standalone,
    origin,
):

    manager, _, provider, provider_id, request = (
        standalone
    )

    invalid = deepcopy(request)

    invalid.observation[
        "data_origin"
    ] = origin

    with pytest.raises(ModePolicyError):

        manager.execute_prediction(
            provider_id,
            invalid,
        )

    assert provider.execution_count == 0


def test_feature_origin_restriction(
    standalone,
):

    manager, _, _, provider_id, request = (
        standalone
    )

    invalid = deepcopy(request)

    invalid.feature_set[
        "data_origin"
    ] = "external"

    with pytest.raises(ModePolicyError):

        manager.execute_prediction(
            provider_id,
            invalid,
        )


def test_invalid_prediction_request(
    standalone,
):

    manager, _, _, provider_id, _ = standalone

    with pytest.raises(ModeRequestError):

        manager.execute_prediction(
            provider_id,
            object(),
        )


def test_invalid_request_identifier(
    standalone,
):

    manager, _, _, provider_id, request = (
        standalone
    )

    with pytest.raises(ModeRequestError):

        manager.execute_prediction(
            provider_id,
            replace(
                request,
                request_id="",
            ),
        )


# ==================================================
# 7. Managed adapter execution
# ==================================================

def test_hybrid_adapter_execution(
    hybrid_adapter,
):

    (
        manager,
        _,
        adapter,
        adapter_id,
        record,
        context,
        expected,
    ) = hybrid_adapter

    result = manager.execute_adapter(
        adapter_id,
        record,
        context,
    )

    assert isinstance(
        result,
        ManagedAdaptationResult,
    )

    assert result.result.result.canonical_record == (
        expected
    )

    assert result.context.active_mode == "hybrid"

    assert adapter.execution_count == 1


def test_standalone_adapter_rejected(
    hybrid_adapter,
):

    (
        manager,
        _,
        adapter,
        adapter_id,
        record,
        context,
        _,
    ) = hybrid_adapter

    manager.transition_to(
        "standalone",
        reason="Isolation test.",
    )

    with pytest.raises(ModePolicyError):

        manager.execute_adapter(
            adapter_id,
            record,
            context,
        )

    assert adapter.execution_count == 0


def test_adapter_readiness_required(
    hybrid_adapter,
):

    (
        manager,
        _,
        adapter,
        adapter_id,
        record,
        context,
        _,
    ) = hybrid_adapter

    manager.set_dependency_readiness(
        component_id="C1",
        status="available_unverified",
        reason="Unverified adapter test.",
    )

    with pytest.raises(
        DependencyReadinessError
    ):

        manager.execute_adapter(
            adapter_id,
            record,
            context,
        )

    assert adapter.execution_count == 0


def test_adapter_source_mismatch(
    hybrid_adapter,
):

    (
        manager,
        _,
        adapter,
        adapter_id,
        record,
        context,
        _,
    ) = hybrid_adapter

    invalid = replace(
        record,
        source_component="C2",
    )

    with pytest.raises(ModePolicyError):

        manager.execute_adapter(
            adapter_id,
            invalid,
            context,
        )

    assert adapter.execution_count == 0


def test_synthetic_external_record_rejected(
    hybrid_adapter,
):

    (
        manager,
        _,
        adapter,
        adapter_id,
        record,
        context,
        _,
    ) = hybrid_adapter

    invalid = replace(
        record,
        data_origin="synthetic",
    )

    with pytest.raises(ModePolicyError):

        manager.execute_adapter(
            adapter_id,
            invalid,
            context,
        )

    assert adapter.execution_count == 0


def test_invalid_adapter_context(
    hybrid_adapter,
):

    (
        manager,
        _,
        _,
        adapter_id,
        record,
        _,
        _,
    ) = hybrid_adapter

    with pytest.raises(ModeRequestError):

        manager.execute_adapter(
            adapter_id,
            record,
            context={},
        )


def test_adapter_context_determinism(
    hybrid_adapter,
):

    (
        manager,
        _,
        _,
        adapter_id,
        record,
        context,
        _,
    ) = hybrid_adapter

    first = manager.execute_adapter(
        adapter_id,
        record,
        context,
    )

    second = manager.execute_adapter(
        adapter_id,
        record,
        context,
    )

    assert first == second


def test_adapter_input_preservation(
    hybrid_adapter,
):

    (
        manager,
        _,
        _,
        adapter_id,
        record,
        context,
        _,
    ) = hybrid_adapter

    original_record = deepcopy(record)

    original_context = deepcopy(context)

    manager.execute_adapter(
        adapter_id,
        record,
        context,
    )

    assert record == original_record

    assert context == original_context


# ==================================================
# 8. Integrated bundle execution
# ==================================================

def test_integrated_bundle(integrated):

    (
        manager,
        _,
        request,
        first_adapter,
        second_adapter,
        expected_prediction,
        expected_capability,
    ) = integrated

    result = (
        manager.execute_external_prediction_bundle(
            request
        )
    )

    assert isinstance(
        result,
        ManagedBundleResult,
    )

    assert result.result.prediction == (
        expected_prediction
    )

    assert result.result.model_capability == (
        expected_capability
    )

    assert result.context.active_mode == (
        "integrated"
    )

    assert first_adapter.execution_count == 1

    assert second_adapter.execution_count == 1


def test_bundle_receipt_linkage(integrated):

    manager, _, request, _, _, _, _ = integrated

    result = (
        manager.execute_external_prediction_bundle(
            request
        )
    )

    assert result.context.gateway_receipt_ids == (
        tuple(
            item.receipt_id
            for item in result.result.receipts
        )
    )


def test_bundle_determinism(integrated):

    manager, _, request, _, _, _, _ = integrated

    first = (
        manager.execute_external_prediction_bundle(
            request
        )
    )

    second = (
        manager.execute_external_prediction_bundle(
            request
        )
    )

    assert first == second


def test_bundle_input_preservation(integrated):

    manager, _, request, _, _, _, _ = integrated

    original = deepcopy(request)

    manager.execute_external_prediction_bundle(
        request
    )

    assert request == original


def test_standalone_bundle_rejected(integrated):

    manager, _, request, first, second, _, _ = (
        integrated
    )

    manager.transition_to(
        "standalone",
        reason="Standalone isolation.",
    )

    with pytest.raises(ModePolicyError):

        manager.execute_external_prediction_bundle(
            request
        )

    assert first.execution_count == 0

    assert second.execution_count == 0


@pytest.mark.parametrize(
    "origin",
    ["synthetic", "mixed", None],
)
def test_integrated_data_origin_restriction(
    integrated,
    origin,
):

    manager, _, request, first, second, _, _ = (
        integrated
    )

    invalid = deepcopy(request)

    invalid.observation[
        "data_origin"
    ] = origin

    with pytest.raises(ModePolicyError):

        manager.execute_external_prediction_bundle(
            invalid
        )

    assert first.execution_count == 0

    assert second.execution_count == 0


def test_integrated_bundle_mode_mismatch(
    integrated,
):

    manager, _, request, _, _, _, _ = integrated

    manager.transition_to(
        "hybrid",
        reason="Mode mismatch test.",
    )

    with pytest.raises(ModePolicyError):

        manager.execute_external_prediction_bundle(
            request
        )

    assert manager.active_mode == "hybrid"


def test_hybrid_external_bundle_success(
    integrated,
):

    manager, _, request, _, _, _, _ = integrated

    manager.transition_to(
        "hybrid",
        reason="Hybrid external bundle test.",
    )

    hybrid_request = deepcopy(request)

    hybrid_request.prediction_record.payload[
        "test_record"
    ]["execution_mode"] = "hybrid"

    result = (
        manager.execute_external_prediction_bundle(
            hybrid_request
        )
    )

    assert result.context.active_mode == "hybrid"

    assert result.result.prediction[
        "execution_mode"
    ] == "hybrid"


# ==================================================
# 9. Readiness loss and recovery
# ==================================================

@pytest.mark.parametrize(
    "status",
    [
        "unknown",
        "unavailable",
        "available_unverified",
    ],
)
def test_integrated_readiness_loss(
    integrated,
    status,
):

    manager, _, request, first, second, _, _ = (
        integrated
    )

    manager.set_dependency_readiness(
        component_id="C3",
        status=status,
        reason="Dependency loss test.",
    )

    with pytest.raises(
        DependencyReadinessError
    ):

        manager.execute_external_prediction_bundle(
            request
        )

    assert manager.active_mode == "integrated"

    assert first.execution_count == 0

    assert second.execution_count == 0


def test_readiness_restoration(integrated):

    manager, _, request, _, _, _, _ = integrated

    manager.set_dependency_readiness(
        component_id="C3",
        status="unavailable",
        reason="Test outage.",
    )

    declare_fixture_readiness(
        manager,
        "C3",
    )

    result = (
        manager.execute_external_prediction_bundle(
            request
        )
    )

    assert result.context.active_mode == (
        "integrated"
    )


def test_explicit_recovery_transition(integrated):

    manager, _, _, _, _, _, _ = integrated

    manager.set_dependency_readiness(
        component_id="C3",
        status="unavailable",
        reason="Test outage.",
    )

    transition = manager.transition_to(
        "standalone",
        reason="Explicit recovery.",
    )

    assert transition.previous_mode == (
        "integrated"
    )

    assert manager.active_mode == "standalone"


# ==================================================
# 10. Failure handling and no fallback
# ==================================================

def test_unavailable_provider():

    gateway = IntegrationGateway()

    provider = MockPredictionProvider(
        available=False
    )

    provider_id = gateway.register_provider(
        provider
    )

    manager = ExecutionModeManager(gateway)

    with pytest.raises(
        ManagedExecutionError
    ) as captured:

        manager.execute_prediction(
            provider_id,
            make_example_request(),
        )

    assert captured.value.cause_type == (
        "GatewayExecutionError"
    )

    assert provider.execution_count == 0

    assert manager.active_mode == "standalone"


def test_no_automatic_provider_fallback():

    gateway = IntegrationGateway()

    unavailable = MockPredictionProvider(
        available=False
    )

    config = load_mock_config()

    config["provider_id"] = (
        "test-alternative-provider"
    )

    alternative = MockPredictionProvider(
        config=config
    )

    selected = gateway.register_provider(
        unavailable
    )

    gateway.register_provider(
        alternative
    )

    manager = ExecutionModeManager(gateway)

    with pytest.raises(
        ManagedExecutionError
    ):

        manager.execute_prediction(
            selected,
            make_example_request(),
        )

    assert alternative.execution_count == 0


def test_provider_failure_no_retry(
    standalone,
    monkeypatch,
):

    manager, _, provider, provider_id, request = (
        standalone
    )

    calls = []

    def fail(request):

        calls.append(request.request_id)

        raise RuntimeError(
            "Hypothetical provider failure."
        )

    monkeypatch.setattr(
        provider,
        "predict",
        fail,
    )

    with pytest.raises(
        ManagedExecutionError
    ):

        manager.execute_prediction(
            provider_id,
            request,
        )

    assert len(calls) == 1

    assert manager.active_mode == "standalone"


def test_partial_bundle_failure():

    (
        manager,
        _,
        request,
        first,
        second,
        _,
        _,
    ) = make_integrated_manager(
        capability_available=False
    )

    with pytest.raises(
        ManagedExecutionError
    ) as captured:

        manager.execute_external_prediction_bundle(
            request
        )

    assert captured.value.cause_type == (
        "GatewayBundleError"
    )

    gateway_error = (
        captured.value.__cause__
    )

    assert gateway_error.stage == (
        "capability_adaptation"
    )

    assert len(
        gateway_error.completed_receipts
    ) == 1

    assert first.execution_count == 1

    assert second.execution_count == 0

    assert manager.active_mode == "integrated"


def test_invalid_bundle_request(manager):

    with pytest.raises(ModeRequestError):

        manager.execute_external_prediction_bundle(
            object()
        )
