from __future__ import annotations

import json
import math
import sys

from copy import deepcopy
from datetime import timedelta
from pathlib import Path

from reference_prediction_provider import (
    INTERFACE_VERSION,
    MODEL_FAMILIES,
    ReferencePredictionProvider,
    stable_digest,
)

from reference_inference import (
    EXPECTED_REGISTRY_DIGEST,
    ReferenceInferenceEngine,
)

from validate_reference_inference import (
    build_fixture,
    snapshot_release,
)

from prediction_provider import (
    PredictionRequest,
    validate_prediction_response,
)

from mock_prediction_provider import (
    MockPredictionProvider,
)

from integration_gateway import (
    IntegrationGateway,
)

from execution_mode_manager import (
    ExecutionModeManager,
)

from validate_feature_contract import (
    EXAMPLE_PATH as FEATURE_EXAMPLE_PATH,
    OBSERVATION_EXAMPLE_PATH,
    load_json,
    validate_feature_set,
)

from validate_observation_contract import (
    parse_datetime,
)

from validate_model_capability import (
    assess_explanation_methods,
)


ROOT_DIR = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT_DIR / "reports" / "architecture"

JSON_REPORT_PATH = (
    REPORT_DIR
    / "reference_prediction_provider_report.json"
)

MARKDOWN_REPORT_PATH = (
    REPORT_DIR
    / "reference_prediction_provider_report.md"
)


def require(condition, message):

    if not condition:

        raise ValueError(message)


def build_reference_request(
    provider,
    missing_indices=(),
    request_id=None,
    execution_mode="standalone",
):

    """
    Construct a canonical synthetic reference request.

    Existing synthetic observation evidence is reused
    as fixture metadata only.

    No feature extraction, real-person analysis or
    dataset loading is performed.
    """

    missing_indices = tuple(missing_indices)

    if any(
        type(index) is not int
        or index not in range(12)
        for index in missing_indices
    ):

        raise ValueError(
            "Invalid missing-feature index."
        )

    observation = load_json(
        OBSERVATION_EXAMPLE_PATH
    )

    # Reuse the validated Step 12A numerical fixture
    # generator, not the six-feature mock example.
    numerical = build_fixture(
        provider,
        missing_indices=missing_indices,
    )

    evidence_by_modality = {
        item["modality"]: item["evidence_id"]
        for item in observation["evidence"]
    }

    identity = {
        "observation_id":
            observation["observation_id"],

        "numerical_features":
            numerical,
    }

    fixture_digest = stable_digest(
        identity
    )[:24]

    features = []

    for index, feature in enumerate(
        numerical["features"]
    ):

        available = (
            feature["value_status"] == "available"
        )

        canonical_feature = {
            **deepcopy(feature),

            "feature_id": (
                f"REF-FTR-{fixture_digest}-{index + 1:02}"
            ),

            "evidence_ids": (
                [
                    evidence_by_modality[
                        feature["modality"]
                    ]
                ]
                if available
                else []
            ),

            "extraction_method":
                "synthetic_fixture",

            "extractor_version":
                "reference-fixture-v1.0.0",

            "extraction_status": (
                "simulated"
                if available
                else "not_computed"
            ),

            "missing_reason": (
                None
                if available
                else "not_computed"
            ),
        }

        features.append(canonical_feature)

    generated_at = (
        parse_datetime(
            observation["prediction_cutoff"]
        )
        + timedelta(minutes=1)
    ).isoformat()

    feature_set = {
        **numerical,

        "contract_version":
            "feature-v1.0.0",

        "feature_set_id":
            f"REF-FSET-{fixture_digest}",

        "observation_id":
            observation["observation_id"],

        "participant_id":
            observation["participant_id"],

        "prediction_cutoff":
            observation["prediction_cutoff"],

        "feature_set_generated_at":
            generated_at,

        "features": features,
    }

    errors = validate_feature_set(
        feature_set,
        observation,
    )

    require(
        not errors,
        "Canonical fixture validation failed: "
        + "; ".join(errors),
    )

    return PredictionRequest(
        request_id=(
            request_id
            if request_id is not None
            else f"REF-REQ-{fixture_digest}"
        ),
        execution_mode=execution_mode,
        observation=observation,
        feature_set=feature_set,
    )


def build_mock_request():

    return PredictionRequest(
        request_id="REF-VALIDATION-MOCK-REQ",
        execution_mode="standalone",
        observation=load_json(
            OBSERVATION_EXAMPLE_PATH
        ),
        feature_set=load_json(
            FEATURE_EXAMPLE_PATH
        ),
    )


def assess_case(
    manager,
    provider,
    engine,
    condition,
    missing_indices,
):

    request = build_reference_request(
        provider,
        missing_indices=missing_indices,
    )

    original = deepcopy(request)

    route_id = provider.describe().provider_id

    managed = manager.execute_prediction(
        route_id,
        request,
    )

    gateway_result = managed.result

    response = gateway_result.response
    receipt = gateway_result.receipt
    context = managed.context

    prediction = response.prediction
    capability = response.model_capability

    errors = validate_prediction_response(
        response,
        request,
        provider.describe(),
    )

    require(
        not errors,
        "Canonical response validation failed: "
        + "; ".join(errors),
    )

    # Independent reference engine execution confirms
    # that canonicalization preserves numerical output.
    expected = engine.predict(
        request.feature_set
    )

    score = prediction["scores"][0]

    require(
        prediction["prediction_status"]
        == expected.prediction_status,
        "Prediction status mismatch.",
    )

    if expected.probability is None:

        require(
            score["value"] is None,
            "Unavailable prediction contains a score.",
        )

    else:

        require(
            math.isclose(
                score["value"],
                expected.probability,
                rel_tol=1e-10,
                abs_tol=1e-12,
            ),
            "Canonical probability mismatch.",
        )

    require(
        prediction["input_information"][
            "feature_availability_mask"
        ] == list(expected.availability_mask),
        "Canonical input mask mismatch.",
    )

    require(
        prediction["model_information"]["model_id"]
        == provider.model_id,
        "Unexpected model selected.",
    )

    require(
        prediction["prediction_origin"]
        == "reference_model",
        "Reference prediction origin mismatch.",
    )

    require(
        capability["supported_explanation_methods"] == [],
        "Unverified explanation method declared.",
    )

    assessments = assess_explanation_methods(
        capability
    )

    require(
        not any(
            item["ready_for_runtime_verification"]
            for item in assessments
        ),
        "Unexpected explanation readiness.",
    )

    require(
        receipt.route_id == route_id,
        "Gateway receipt route mismatch.",
    )

    require(
        receipt.request_id == request.request_id,
        "Gateway receipt request mismatch.",
    )

    require(
        receipt.fallback_used is False
        and receipt.retry_count == 0,
        "Unexpected fallback or retry.",
    )

    require(
        context.gateway_receipt_ids
        == (receipt.receipt_id,),
        "Execution context receipt mismatch.",
    )

    require(
        context.active_mode == "standalone"
        and context.fallback_used is False,
        "Invalid execution mode context.",
    )

    require(
        request == original,
        "Canonical request was modified.",
    )

    return {
        "condition": condition,
        "model_id": provider.model_id,
        "provider_id": route_id,

        "prediction_id":
            prediction["prediction_id"],

        "capability_id":
            capability["capability_id"],

        "prediction_status":
            prediction["prediction_status"],

        "probability":
            score["value"],

        "available_feature_count":
            prediction["input_information"][
                "available_feature_count"
            ],

        "missing_feature_count":
            prediction["input_information"][
                "missing_feature_count"
            ],

        "trained_model_executed":
            expected.trained_model_executed,

        "gateway_receipt_id":
            receipt.receipt_id,

        "mode_context_id":
            context.context_id,

        "explanation_methods_declared": len(
            capability["supported_explanation_methods"]
        ),

        "fallback_used": False,
        "status": "PASS",
    }


def assess_reference_provider():

    registry_before = snapshot_release()

    gateway = IntegrationGateway()

    mock = MockPredictionProvider()

    mock_id = gateway.register_provider(
        mock
    )

    providers = [
        ReferencePredictionProvider(
            model_id=model_id
        )
        for model_id in MODEL_FAMILIES
    ]

    for provider in providers:

        gateway.register_provider(
            provider
        )

    manager = ExecutionModeManager(
        gateway
    )

    require(
        manager.active_mode == "standalone",
        "Default standalone mode not preserved.",
    )

    initial_snapshot = manager.get_snapshot()

    require(
        all(
            dependency.status == "unknown"
            for dependency in initial_snapshot.dependencies
        ),
        "Unexpected verified upstream dependency.",
    )

    require(
        len(gateway.list_providers()) == 5,
        "Provider registration inventory mismatch.",
    )

    model_reports = []

    for provider in providers:

        engine = ReferenceInferenceEngine(
            model_id=provider.model_id
        )

        case_reports = []

        for condition, missing in (
            ("complete", ()),
            ("partial", (1, 4, 8)),
            ("all_missing", tuple(range(12))),
        ):

            case_reports.append(
                assess_case(
                    manager,
                    provider,
                    engine,
                    condition,
                    missing,
                )
            )

        require(
            provider.execution_count == 3,
            "Unexpected provider execution count.",
        )

        require(
            provider.trained_model_execution_count == 2,
            "Unexpected numerical execution count.",
        )

        require(
            len({
                case["capability_id"]
                for case in case_reports
            }) == 1,
            "Model capability identity changed by input.",
        )

        model_reports.append({
            "model_id": provider.model_id,
            "provider_id":
                provider.describe().provider_id,
            "model_family":
                MODEL_FAMILIES[provider.model_id],
            "provider_requests":
                provider.execution_count,
            "trained_model_executions":
                provider.trained_model_execution_count,
            "cases": case_reports,
            "status": "PASS",
        })

    require(
        mock.execution_count == 0,
        "Mock provider was invoked implicitly.",
    )

    # Execute the mock provider only through an
    # independently selected, explicit route.
    mock_result = manager.execute_prediction(
        mock_id,
        build_mock_request(),
    )

    require(
        mock.execution_count == 1,
        "Explicit mock execution failed.",
    )

    require(
        mock_result.result.response.prediction[
            "prediction_origin"
        ] == "simulated",
        "Mock prediction origin changed.",
    )

    require(
        manager.get_snapshot() == initial_snapshot,
        "Execution mode or dependency state changed.",
    )

    require(
        snapshot_release() == registry_before,
        "Model registry content changed.",
    )

    return {
        "interface_version": INTERFACE_VERSION,
        "registry_digest": EXPECTED_REGISTRY_DIGEST,

        "registered_provider_count": 5,
        "reference_provider_count": 4,
        "mock_provider_count": 1,

        "reference_cases_validated": 12,

        # Counts below refer to the canonical provider
        # path, not independent equivalence checks.
        "canonical_trained_model_executions": 8,
        "insufficient_input_results": 4,

        "models": model_reports,

        "default_execution_mode": "standalone",
        "canonical_validation": True,
        "numerical_equivalence": True,
        "receipt_linkage": True,
        "registry_preservation": True,
        "dependency_state_preservation": True,
        "mock_provider_preservation": True,
        "automatic_fallback": False,
        "automatic_retry": False,

        "actual_upstream_readiness_verified": False,
        "model_training_performed": False,
        "test_predictive_evaluation": False,
        "actual_explanation_generation": False,
        "is_clinical_assessment": False,

        "overall_status": "PASS_WITH_LIMITATIONS",
    }


def write_reports(report):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    JSON_REPORT_PATH.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# C4 Reference Prediction Provider Validation",
        "",
        f"- Status: {report['overall_status']}",
        f"- Interface: {report['interface_version']}",
        f"- Registry digest: `{report['registry_digest']}`",
        "- Active mode: standalone",
        "- Registered providers: 5",
        "- Reference providers: 4",
        "- Mock providers: 1",
        "",
        "## Canonical execution results",
        "",
        "| Model | Complete probability | "
        "Partial probability | All-missing status |",
        "|---|---:|---:|---|",
    ]

    for model in report["models"]:

        complete, partial, missing = model["cases"]

        lines.append(
            f"| {model['model_id']} "
            f"| {complete['probability']:.6f} "
            f"| {partial['probability']:.6f} "
            f"| {missing['prediction_status']} |"
        )

    lines.extend([
        "",
        "## Validation findings",
        "",
        "- Canonical reference cases: 12",
        "- Canonical trained-model executions: 8",
        "- Insufficient-input results: 4",
        "- Numerical inference equivalence: PASS",
        "- Prediction and capability alignment: PASS",
        "- Gateway receipt linkage: PASS",
        "- Mode execution context linkage: PASS",
        "- Mock provider preservation: PASS",
        "- Registry preservation: PASS",
        "- Upstream dependency state preservation: PASS",
        "- Automatic fallback: disabled",
        "- Automatic retry: disabled",
        "",
        "## Research limitations",
        "",
        "- Synthetic contract fixtures only.",
        "- No new model training.",
        "- No held-out test predictive evaluation.",
        "- No actual upstream integration verification.",
        "- No runtime explanation verification.",
        "- No clinical assessment.",
        "- Logical timestamps are not latency measurements.",
    ])

    MARKDOWN_REPORT_PATH.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main():

    print("=" * 65)
    print("C4 - REFERENCE PREDICTION PROVIDER VALIDATION")
    print("=" * 65)

    try:

        report = assess_reference_provider()

        write_reports(report)

        for model in report["models"]:

            print(f"\nMODEL: {model['model_id']}")

            print(
                "Provider:",
                model["provider_id"],
            )

            for case in model["cases"]:

                print(
                    f"  {case['condition']}: "
                    f"{case['prediction_status']} "
                    f"(score={case['probability']})"
                )

            print(
                "Canonical contracts: PASS"
            )

            print(
                "Numerical equivalence: PASS"
            )

            print(
                "Receipt and mode context: PASS"
            )

        print("\n" + "=" * 65)

        print("Registered providers: 5")
        print("Reference providers: 4")
        print("Mock providers: 1")
        print("Canonical reference cases: 12")
        print("Canonical trained-model executions: 8")
        print("Insufficient-input results: 4")
        print("Explicit mock execution: PASS")
        print("Default standalone mode: PASS")
        print("Upstream dependency independence: PASS")
        print("Registry preservation: PASS")
        print("Automatic fallback: disabled")
        print("Automatic retry: disabled")
        print("Actual upstream readiness: NOT VERIFIED")
        print("Actual explanation generation: false")
        print("Clinical assessment: false")

        print(
            "\nOverall status:",
            report["overall_status"],
        )

        print("\nJSON report:", JSON_REPORT_PATH)

        print("Markdown report:", MARKDOWN_REPORT_PATH)

        return 0

    except Exception as error:

        print(
            f"\nVALIDATION FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())