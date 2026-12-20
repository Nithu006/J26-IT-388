
from __future__ import annotations

import hashlib
import json

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from execution_mode_manager import (
    ExecutionModeManager,
    DependencyReadinessError,
    ModePolicyError,
    ManagedExecutionError,
)

from integration_gateway import IntegrationGateway

from mock_prediction_provider import (
    MockPredictionProvider,
    load_config as load_mock_config,
)

from validate_mock_prediction_provider import (
    make_example_request,
    make_missing_request,
)

from validate_execution_mode_manager import (
    make_standalone_manager,
    make_integrated_manager,
    declare_fixture_readiness,
)

from validate_integration_gateway import (
    make_registered_adapter,
)

from validate_observation_contract import (
    validate_observation,
)

from validate_feature_contract import (
    validate_feature_set,
)

from validate_prediction_contract import (
    validate_prediction,
)

from validate_model_capability import (
    validate_model_capability,
    assess_explanation_methods,
)

from validate_explanation_contract import (
    validate_model_alignment,
)


ROOT_DIR = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT_DIR / "reports" / "architecture"

INTERFACE_VERSION = (
    "integration-independence-v1.0.0"
)

REPORT_VERSION = "1.0.0"

PREVIOUS_REGRESSION_BASELINE = 905

COMPONENTS = ("C1", "C2", "C3")


# ==================================================
# 1. Result structures
# ==================================================

@dataclass(frozen=True)
class ScenarioResult:

    scenario_id: str
    name: str
    category: str
    status: str
    details: dict
    error: str | None


# ==================================================
# 2. Verification utilities
# ==================================================

def require(condition, message):

    if not condition:

        raise AssertionError(message)


def expect_exception(
    expected_type,
    operation,
):

    try:

        operation()

    except expected_type as error:

        return error

    except Exception as error:

        raise AssertionError(
            f"Expected {expected_type.__name__}, "
            f"received {type(error).__name__}."
        ) from error

    raise AssertionError(
        f"Expected {expected_type.__name__}, "
        "but execution succeeded."
    )


def stable_digest(value):

    serialized = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def snapshot_dataset_assets(root=ROOT_DIR):

    root = Path(root)

    directories = (
        root / "data" / "synthetic",
        root / "data" / "schemas",
        root / "data" / "configs",
        root / "contracts" / "schemas",
        root / "contracts" / "examples",
    )

    manifest = {}

    for directory in directories:

        require(
            directory.is_dir(),
            f"Required directory missing: {directory}",
        )

        for path in sorted(directory.rglob("*")):

            if not path.is_file():

                continue

            relative = path.relative_to(
                root
            ).as_posix()

            manifest[relative] = (
                hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
            )

    require(
        bool(manifest),
        "Dataset asset manifest is empty.",
    )

    return manifest


def compare_asset_manifests(before, after):

    before_paths = set(before)

    after_paths = set(after)

    return {
        "added": sorted(
            after_paths - before_paths
        ),
        "removed": sorted(
            before_paths - after_paths
        ),
        "modified": sorted(
            path
            for path in (
                before_paths & after_paths
            )
            if before[path] != after[path]
        ),
    }


def prediction_from(result):

    return result.result.response.prediction


def capability_from(result):

    return result.result.response.model_capability


def assert_simulated_prediction(result):

    prediction = prediction_from(result)

    require(
        prediction["prediction_origin"]
        == "simulated",
        "Prediction origin changed.",
    )

    require(
        prediction["model_information"][
            "is_trained_model"
        ] is False,
        "Simulated prediction claims trained model.",
    )

    require(
        prediction["is_clinical_assessment"]
        is False,
        "Prediction claims clinical assessment.",
    )

    require(
        result.context.fallback_used is False,
        "Unexpected fallback.",
    )


def make_local_manager(
    scenario_name="gradual_increase",
    sequence_index=0,
    available=True,
):

    gateway = IntegrationGateway()

    provider = MockPredictionProvider(
        scenario_name=scenario_name,
        sequence_index=sequence_index,
        available=available,
    )

    provider_id = gateway.register_provider(
        provider
    )

    manager = ExecutionModeManager(gateway)

    return (
        manager,
        gateway,
        provider,
        provider_id,
        make_example_request(),
    )


# ==================================================
# 3. Standalone independence scenarios
# ==================================================

def scenario_001():

    manager, _, provider, route, request = (
        make_local_manager()
    )

    require(
        all(
            item.status == "unknown"
            for item in (
                manager.get_snapshot()
                .dependencies
            )
        ),
        "Initial dependency state is incorrect.",
    )

    result = manager.execute_prediction(
        route,
        request,
    )

    assert_simulated_prediction(result)

    require(
        prediction_from(result)[
            "prediction_status"
        ] == "generated",
        "Standalone prediction was not generated.",
    )

    require(
        provider.execution_count == 1,
        "Unexpected provider execution count.",
    )

    return {
        "active_mode": manager.active_mode,
        "external_dependencies_verified": 0,
        "prediction_status": "generated",
        "score": prediction_from(result)[
            "scores"
        ][0]["value"],
    }


def scenario_002():

    manager, _, _, route, request = (
        make_local_manager()
    )

    for component in COMPONENTS:

        manager.set_dependency_readiness(
            component_id=component,
            status="unavailable",
            reason="Hypothetical dependency outage.",
        )

    result = manager.execute_prediction(
        route,
        request,
    )

    assert_simulated_prediction(result)

    require(
        prediction_from(result)[
            "prediction_status"
        ] == "generated",
        "Standalone execution depends on upstream.",
    )

    return {
        "unavailable_dependencies": 3,
        "prediction_status": "generated",
        "active_mode": manager.active_mode,
    }


def scenario_003():

    config = load_mock_config()

    executed = 0

    scenario_results = {}

    for name, scores in config[
        "scenarios"
    ].items():

        actual_scores = []

        for index, expected in enumerate(scores):

            manager, _, _, route, request = (
                make_local_manager(
                    scenario_name=name,
                    sequence_index=index,
                )
            )

            result = manager.execute_prediction(
                route,
                request,
            )

            assert_simulated_prediction(result)

            actual = prediction_from(result)[
                "scores"
            ][0]["value"]

            require(
                actual == expected,
                f"Scenario mismatch: {name}/{index}",
            )

            actual_scores.append(actual)

            executed += 1

        scenario_results[name] = actual_scores

    require(
        len(scenario_results) == 6,
        "Unexpected scenario count.",
    )

    require(
        executed == 36,
        "Unexpected scenario position count.",
    )

    return {
        "scenarios": len(scenario_results),
        "positions_validated": executed,
        "scores": scenario_results,
        "actual_longitudinal_inference": False,
    }


def scenario_004():

    manager, _, provider, route, request = (
        make_local_manager()
    )

    first = manager.execute_prediction(
        route,
        request,
    )

    second = manager.execute_prediction(
        route,
        request,
    )

    require(
        first == second,
        "Cross-layer output is not deterministic.",
    )

    require(
        provider.execution_count == 2,
        "Unexpected execution count.",
    )

    return {
        "prediction_id": prediction_from(first)[
            "prediction_id"
        ],
        "context_id": first.context.context_id,
        "deterministic": True,
    }


def scenario_005():

    manager, _, _, route, request = (
        make_local_manager()
    )

    partial = make_missing_request(
        request,
        missing_modalities={
            "text",
            "image",
        },
    )

    result = manager.execute_prediction(
        route,
        partial,
    )

    prediction = prediction_from(result)

    require(
        prediction["prediction_status"]
        == "generated",
        "Partial input prediction failed.",
    )

    information = prediction[
        "input_information"
    ]

    require(
        information[
            "available_feature_count"
        ] == 2,
        "Incorrect partial availability count.",
    )

    require(
        information[
            "available_modalities"
        ] == ["behavior"],
        "Unexpected available modalities.",
    )

    assert_simulated_prediction(result)

    return {
        "available_features": 2,
        "available_modalities": ["behavior"],
        "prediction_status": "generated",
    }


def scenario_006():

    manager, _, _, route, request = (
        make_local_manager()
    )

    missing = make_missing_request(request)

    result = manager.execute_prediction(
        route,
        missing,
    )

    prediction = prediction_from(result)

    require(
        prediction["prediction_status"]
        == "insufficient_input",
        "All-missing input produced a prediction.",
    )

    require(
        all(
            score["value"] is None
            for score in prediction["scores"]
        ),
        "Insufficient input produced a score.",
    )

    require(
        prediction["prediction_generated_at"]
        is None,
        "Unavailable prediction has a timestamp.",
    )

    return {
        "available_features": 0,
        "prediction_status": "insufficient_input",
        "score": None,
    }


# ==================================================
# 4. Cross-layer contract and provenance scenarios
# ==================================================

def scenario_007():

    manager, _, _, route, request = (
        make_local_manager()
    )

    result = manager.execute_prediction(
        route,
        request,
    )

    prediction = prediction_from(result)

    capability = capability_from(result)

    validations = {
        "observation": validate_observation(
            request.observation
        ),
        "feature_set": validate_feature_set(
            request.feature_set,
            request.observation,
        ),
        "prediction": validate_prediction(
            prediction,
            request.feature_set,
            request.observation,
        ),
        "model_capability": (
            validate_model_capability(
                capability
            )
        ),
        "model_alignment": (
            validate_model_alignment(
                prediction,
                request.feature_set,
                capability,
            )
        ),
    }

    for name, errors in validations.items():

        require(
            not errors,
            f"{name} validation failed: {errors}",
        )

    return {
        "validated_boundaries": list(
            validations
        ),
        "boundary_count": len(validations),
        "contract_consistency": True,
    }


def scenario_008():

    manager, _, _, route, request = (
        make_local_manager()
    )

    snapshot = manager.get_snapshot()

    result = manager.execute_prediction(
        route,
        request,
    )

    context = result.context

    receipt = result.result.receipt

    require(
        context.gateway_receipt_ids
        == (receipt.receipt_id,),
        "Gateway receipt linkage failed.",
    )

    require(
        context.state_digest
        == snapshot.state_digest,
        "Mode snapshot linkage failed.",
    )

    require(
        context.request_id
        == request.request_id,
        "Request identity linkage failed.",
    )

    require(
        context.route_id == route,
        "Route identity linkage failed.",
    )

    return {
        "request_id": request.request_id,
        "route_id": route,
        "context_id": context.context_id,
        "receipt_id": receipt.receipt_id,
        "state_digest": context.state_digest,
        "fallback_used": context.fallback_used,
    }


# ==================================================
# 5. Mode isolation and external integration
# ==================================================

def scenario_009():

    manager, gateway, _, _, _ = (
        make_local_manager()
    )

    adapter, route, record, context, _ = (
        make_registered_adapter(
            gateway,
            case_index=0,
        )
    )

    declare_fixture_readiness(
        manager,
        "C1",
    )

    expect_exception(
        ModePolicyError,
        lambda: manager.execute_adapter(
            route,
            record,
            context,
        ),
    )

    require(
        adapter.execution_count == 0,
        "Standalone executed an external adapter.",
    )

    return {
        "adapter_execution_count": 0,
        "external_route_blocked": True,
    }


def scenario_010():

    manager = ExecutionModeManager(
        IntegrationGateway()
    )

    before = manager.get_snapshot()

    expect_exception(
        DependencyReadinessError,
        lambda: manager.transition_to(
            "integrated",
            reason="Unverified integration test.",
        ),
    )

    require(
        manager.get_snapshot() == before,
        "Rejected transition changed state.",
    )

    require(
        manager.get_transition_history() == (),
        "Rejected transition changed history.",
    )

    return {
        "transition_rejected": True,
        "active_mode": manager.active_mode,
        "state_preserved": True,
    }


def scenario_011():

    manager, gateway, _, _, _ = (
        make_local_manager()
    )

    manager.transition_to(
        "hybrid",
        reason="Selective integration test.",
    )

    declare_fixture_readiness(
        manager,
        "C1",
    )

    adapter, route, record, context, expected = (
        make_registered_adapter(
            gateway,
            case_index=0,
        )
    )

    result = manager.execute_adapter(
        route,
        record,
        context,
    )

    require(
        result.result.result.canonical_record
        == expected,
        "Hybrid canonical mapping failed.",
    )

    require(
        adapter.execution_count == 1,
        "Unexpected C1 execution count.",
    )

    require(
        manager.get_dependency_readiness(
            "C2"
        ).status == "unknown",
        "C2 readiness unexpectedly changed.",
    )

    require(
        manager.get_dependency_readiness(
            "C3"
        ).status == "unknown",
        "C3 readiness unexpectedly changed.",
    )

    return {
        "active_mode": "hybrid",
        "adapted_component": "C1",
        "C2_readiness": "unknown",
        "C3_readiness": "unknown",
        "fixture_only": True,
    }


def scenario_012():

    (
        manager,
        _,
        request,
        first,
        second,
        expected_prediction,
        expected_capability,
    ) = make_integrated_manager()

    result = (
        manager.execute_external_prediction_bundle(
            request
        )
    )

    require(
        result.result.prediction
        == expected_prediction,
        "Integrated prediction mismatch.",
    )

    require(
        result.result.model_capability
        == expected_capability,
        "Integrated capability mismatch.",
    )

    require(
        len(
            result.context.gateway_receipt_ids
        ) == 2,
        "Integrated receipt count mismatch.",
    )

    require(
        first.execution_count == 1
        and second.execution_count == 1,
        "Unexpected adapter execution count.",
    )

    return {
        "active_mode": "integrated",
        "prediction_origin": "external_model",
        "receipt_count": 2,
        "fixture_only": True,
        "actual_model_execution": False,
    }


def scenario_013():

    manager, _, request, first, second, _, _ = (
        make_integrated_manager()
    )

    manager.set_dependency_readiness(
        component_id="C3",
        status="unavailable",
        reason="Hypothetical C3 outage.",
    )

    expect_exception(
        DependencyReadinessError,
        lambda: (
            manager.execute_external_prediction_bundle(
                request
            )
        ),
    )

    require(
        manager.active_mode == "integrated",
        "Unexpected automatic mode transition.",
    )

    require(
        first.execution_count == 0
        and second.execution_count == 0,
        "Blocked adapters were executed.",
    )

    return {
        "execution_blocked": True,
        "active_mode_preserved": True,
        "automatic_fallback": False,
    }


def scenario_014():

    manager, gateway, _, _, _, _, _ = (
        make_integrated_manager()
    )

    manager.set_dependency_readiness(
        component_id="C3",
        status="unavailable",
        reason="Hypothetical C3 outage.",
    )

    transition = manager.transition_to(
        "standalone",
        reason="Explicit standalone recovery.",
    )

    provider = MockPredictionProvider()

    route = gateway.register_provider(
        provider
    )

    result = manager.execute_prediction(
        route,
        make_example_request(),
    )

    assert_simulated_prediction(result)

    require(
        transition.previous_mode
        == "integrated",
        "Incorrect recovery transition.",
    )

    require(
        prediction_from(result)[
            "prediction_status"
        ] == "generated",
        "Standalone recovery failed.",
    )

    return {
        "previous_mode": "integrated",
        "recovered_mode": "standalone",
        "prediction_status": "generated",
        "explicit_transition": True,
    }


# ==================================================
# 6. Failure isolation scenarios
# ==================================================

def scenario_015():

    manager, gateway, selected, route, request = (
        make_local_manager(
            available=False
        )
    )

    config = load_mock_config()

    config["provider_id"] = (
        "iittest-alternative-provider"
    )

    alternative = MockPredictionProvider(
        config=config
    )

    gateway.register_provider(alternative)

    error = expect_exception(
        ManagedExecutionError,
        lambda: manager.execute_prediction(
            route,
            request,
        ),
    )

    require(
        selected.execution_count == 0,
        "Unavailable provider executed.",
    )

    require(
        alternative.execution_count == 0,
        "Alternative provider silently executed.",
    )

    require(
        manager.active_mode == "standalone",
        "Failure changed active mode.",
    )

    return {
        "selected_provider_executions": 0,
        "alternative_provider_executions": 0,
        "failure_type": error.cause_type,
        "silent_fallback": False,
    }


def scenario_016():

    manager, _, request, first, second, _, _ = (
        make_integrated_manager(
            capability_available=False
        )
    )

    error = expect_exception(
        ManagedExecutionError,
        lambda: (
            manager.execute_external_prediction_bundle(
                request
            )
        ),
    )

    gateway_error = error.__cause__

    require(
        gateway_error is not None,
        "Gateway failure cause was lost.",
    )

    require(
        gateway_error.stage
        == "capability_adaptation",
        "Incorrect bundle failure stage.",
    )

    require(
        len(
            gateway_error.completed_receipts
        ) == 1,
        "Completed receipt was lost.",
    )

    require(
        first.execution_count == 1,
        "Prediction adaptation count mismatch.",
    )

    require(
        second.execution_count == 0,
        "Unavailable capability adapter executed.",
    )

    return {
        "bundle_success": False,
        "failure_stage": gateway_error.stage,
        "completed_receipts": 1,
        "automatic_retry": False,
    }


# ==================================================
# 7. Research integrity scenarios
# ==================================================

def scenario_017():

    manager, _, _, route, request = (
        make_local_manager()
    )

    result = manager.execute_prediction(
        route,
        request,
    )

    assert_simulated_prediction(result)

    capability = capability_from(result)

    assessments = assess_explanation_methods(
        capability
    )

    eligible = [
        item
        for item in assessments
        if item["eligible"]
    ]

    require(
        not eligible,
        "Simulated model is eligible for attribution.",
    )

    require(
        not capability[
            "supported_explanation_methods"
        ],
        "Simulated model claims explanation support.",
    )

    return {
        "prediction_origin": "simulated",
        "eligible_explanation_methods": 0,
        "actual_attribution_generated": False,
    }


def scenario_018():

    manager, _, _, route, request = (
        make_local_manager()
    )

    before = deepcopy(request)

    result = manager.execute_prediction(
        route,
        request,
    )

    require(
        request == before,
        "Prediction request was modified.",
    )

    original_score = prediction_from(result)[
        "scores"
    ][0]["value"]

    # Returned dictionaries are intentionally
    # modified to test response isolation.

    prediction_from(result)[
        "scores"
    ][0]["value"] = 0.99

    repeated = manager.execute_prediction(
        route,
        request,
    )

    require(
        prediction_from(repeated)[
            "scores"
        ][0]["value"] == original_score,
        "Returned response modified later execution.",
    )

    require(
        request == before,
        "Original request changed.",
    )

    return {
        "request_preserved": True,
        "response_isolation": True,
        "asset_preservation_checked_by_runner": True,
    }


# ==================================================
# 8. Scenario registry
# ==================================================

SCENARIOS = (
    (
        "IIT001",
        "Standalone with unknown dependencies",
        "independence",
        scenario_001,
    ),
    (
        "IIT002",
        "Standalone with unavailable dependencies",
        "independence",
        scenario_002,
    ),
    (
        "IIT003",
        "All mock scenario positions",
        "independence",
        scenario_003,
    ),
    (
        "IIT004",
        "Deterministic cross-layer execution",
        "reproducibility",
        scenario_004,
    ),
    (
        "IIT005",
        "Partial modality availability",
        "missing_input",
        scenario_005,
    ),
    (
        "IIT006",
        "Complete feature unavailability",
        "missing_input",
        scenario_006,
    ),
    (
        "IIT007",
        "Canonical contract consistency",
        "contract_integrity",
        scenario_007,
    ),
    (
        "IIT008",
        "Execution provenance linkage",
        "provenance",
        scenario_008,
    ),
    (
        "IIT009",
        "Standalone external adapter isolation",
        "mode_isolation",
        scenario_009,
    ),
    (
        "IIT010",
        "Unverified integrated transition",
        "mode_isolation",
        scenario_010,
    ),
    (
        "IIT011",
        "Hybrid selective integration",
        "external_fixture",
        scenario_011,
    ),
    (
        "IIT012",
        "Integrated external prediction bundle",
        "external_fixture",
        scenario_012,
    ),
    (
        "IIT013",
        "Integrated dependency readiness loss",
        "failure_isolation",
        scenario_013,
    ),
    (
        "IIT014",
        "Explicit standalone recovery",
        "recovery",
        scenario_014,
    ),
    (
        "IIT015",
        "Provider failure without substitution",
        "failure_isolation",
        scenario_015,
    ),
    (
        "IIT016",
        "Partial external bundle failure",
        "failure_isolation",
        scenario_016,
    ),
    (
        "IIT017",
        "Simulated explanation eligibility",
        "research_integrity",
        scenario_017,
    ),
    (
        "IIT018",
        "Input and response preservation",
        "data_integrity",
        scenario_018,
    ),
)


# ==================================================
# 9. Scenario execution
# ==================================================

def execute_scenario(
    scenario_id,
    name,
    category,
    operation,
):

    try:

        details = operation()

        require(
            isinstance(details, dict),
            "Scenario details must be a dictionary.",
        )

        # Verify report serialization.

        stable_digest(details)

        return ScenarioResult(
            scenario_id=scenario_id,
            name=name,
            category=category,
            status="PASS",
            details=details,
            error=None,
        )

    except Exception as error:

        return ScenarioResult(
            scenario_id=scenario_id,
            name=name,
            category=category,
            status="FAIL",
            details={},
            error=(
                f"{type(error).__name__}: {error}"
            ),
        )


# ==================================================
# 10. Complete independence suite
# ==================================================

def run_independence_suite():

    before = snapshot_dataset_assets()

    results = [
        execute_scenario(*scenario)
        for scenario in SCENARIOS
    ]

    after = snapshot_dataset_assets()

    changes = compare_asset_manifests(
        before,
        after,
    )

    preserved = not any(
        changes.values()
    )

    passed = sum(
        result.status == "PASS"
        for result in results
    )

    failed = sum(
        result.status == "FAIL"
        for result in results
    )

    overall_status = (
        "PASS_WITH_LIMITATIONS"
        if failed == 0 and preserved
        else "FAIL"
    )

    report = {
        "report_version": REPORT_VERSION,
        "interface_version": INTERFACE_VERSION,
        "project_id": "J26-IT-388",
        "component_id": "C4",
        "phase": "1.2",
        "step": 12,
        "previous_regression_baseline": (
            PREVIOUS_REGRESSION_BASELINE
        ),
        "overall_status": overall_status,
        "summary": {
            "total_scenarios": len(results),
            "passed": passed,
            "failed": failed,
            "asset_preservation": preserved,
            "assets_before": len(before),
            "assets_after": len(after),
        },
        "asset_integrity": {
            "before_digest": stable_digest(before),
            "after_digest": stable_digest(after),
            "changes": changes,
        },
        "scenarios": [
            asdict(result)
            for result in results
        ],
        "verification_boundaries": {
            "actual_upstream_compatibility": (
                "NOT_VERIFIED"
            ),
            "actual_trained_model_execution": False,
            "actual_explanation_generation": False,
            "clinical_assessment": False,
            "external_readiness_fixture_only": True,
            "real_world_generalization": (
                "NOT_EVALUATED"
            ),
        },
        "limitations": [
            "External integration uses hypothetical fixtures.",
            "Mock scores are not trained-model predictions.",
            "Scenario positions are not actual longitudinal inference.",
            "Asset hashes cover selected local directories only.",
            "Asset preservation is measured during this run.",
            "No clinical or expert validation is established.",
            "No actual SHAP or LIME attribution is generated.",
            "No network or concurrent execution testing is performed.",
        ],
    }

    report["report_digest"] = stable_digest(
        report
    )

    return report


# ==================================================
# 11. Report generation
# ==================================================

def markdown_cell(value):

    return (
        str(value)
        .replace("|", "\\|")
        .replace("\n", " ")
    )


def render_markdown_report(report):

    summary = report["summary"]

    lines = [
        "# Component 4 - Integration Independence Report",
        "",
        f"- Project: {report['project_id']}",
        f"- Component: {report['component_id']}",
        f"- Interface: {report['interface_version']}",
        f"- Overall status: {report['overall_status']}",
        "",
        "## Summary",
        "",
        "| Metric | Result |",
        "|---|---|",
    ]

    for key, value in summary.items():

        lines.append(
            f"| {markdown_cell(key)} "
            f"| {markdown_cell(value)} |"
        )

    lines.extend([
        "",
        "## Scenario Results",
        "",
        "| ID | Scenario | Category | Status |",
        "|---|---|---|---|",
    ])

    for result in report["scenarios"]:

        lines.append(
            f"| {result['scenario_id']} "
            f"| {markdown_cell(result['name'])} "
            f"| {result['category']} "
            f"| {result['status']} |"
        )

    lines.extend([
        "",
        "## Scenario Evidence",
        "",
    ])

    for result in report["scenarios"]:

        lines.append(
            f"### {result['scenario_id']}"
            f" - {result['name']}"
        )

        lines.append("")

        lines.append(
            f"Status: {result['status']}"
        )

        lines.append("")

        if result["error"]:

            lines.append(
                f"Error: {result['error']}"
            )

            lines.append("")

        lines.extend([
            "```json",
            json.dumps(
                result["details"],
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            ),
            "```",
            "",
        ])

    lines.extend([
        "## Asset Integrity",
        "",
        "```json",
        json.dumps(
            report["asset_integrity"],
            indent=2,
        ),
        "```",
        "",
        "## Verification Boundaries",
        "",
    ])

    for key, value in report[
        "verification_boundaries"
    ].items():

        lines.append(
            f"- {key}: {value}"
        )

    lines.extend([
        "",
        "## Limitations",
        "",
    ])

    for limitation in report["limitations"]:

        lines.append(
            f"- {limitation}"
        )

    lines.extend([
        "",
        "## Report Integrity",
        "",
        f"SHA-256: {report['report_digest']}",
        "",
    ])

    return "\n".join(lines)


def write_reports(
    report,
    output_dir=REPORT_DIR,
):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = (
        output_dir
        / "integration_independence_report.json"
    )

    markdown_path = (
        output_dir
        / "integration_independence_report.md"
    )

    json_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    markdown_path.write_text(
        render_markdown_report(report),
        encoding="utf-8",
    )

    return json_path, markdown_path
