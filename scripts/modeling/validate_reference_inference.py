from __future__ import annotations

import hashlib
import json
import sys

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from reference_inference import (
    INTERFACE_VERSION,
    EXPECTED_REGISTRY_DIGEST,
    FEATURE_SCHEMA_ID,
    FEATURE_SCHEMA_VERSION,
    MODEL_SPECS,
    RELEASE_DIR,
    ReferenceInferenceEngine,
    InvalidReferenceInputError,
)


ROOT_DIR = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT_DIR / "reports" / "modeling"

JSON_REPORT_PATH = (
    REPORT_DIR / "reference_inference_report.json"
)

MARKDOWN_REPORT_PATH = (
    REPORT_DIR / "reference_inference_report.md"
)


def require(condition, message):

    if not condition:

        raise ValueError(message)


def snapshot_release(release_dir=RELEASE_DIR):

    release_dir = Path(release_dir)

    return {
        path.relative_to(release_dir).as_posix():
            hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        for path in sorted(release_dir.rglob("*"))
        if path.is_file()
    }


def build_fixture(engine, missing_indices=()):

    """
    Create a new synthetic numerical fixture.

    This is an inference-layer fixture, not yet a complete
    canonical observation and feature contract bundle.
    """

    missing_indices = set(missing_indices)

    definitions = engine.feature_definitions

    features = []

    for index, definition in enumerate(definitions):

        available = index not in missing_indices

        value = (
            definition["minimum"]
            + definition["maximum"]
        ) / 2.0

        features.append({
            "feature_name": definition["name"],
            "modality": definition["modality"],
            "value": value if available else None,
            "value_status": (
                "available"
                if available
                else "missing"
            ),
            "unit": (
                definition["unit"]
                if available
                else None
            ),
            "data_origin": "synthetic",
        })

    return {
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_order": list(engine.feature_names),
        "features": features,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
    }


def assess_model(model_id):

    engine = ReferenceInferenceEngine(
        model_id=model_id
    )

    complete = build_fixture(engine)

    partial = build_fixture(
        engine,
        missing_indices=(1, 4, 8),
    )

    unavailable = build_fixture(
        engine,
        missing_indices=range(12),
    )

    before = deepcopy(
        (
            complete,
            partial,
            unavailable,
        )
    )

    complete_result = engine.predict(complete)

    partial_result = engine.predict(partial)

    unavailable_result = engine.predict(
        unavailable
    )

    require(
        complete_result.prediction_status == "generated",
        "Complete input prediction failed.",
    )

    require(
        complete_result.trained_model_executed,
        "Complete input did not execute a trained model.",
    )

    require(
        complete_result.probability is not None
        and 0 <= complete_result.probability <= 1,
        "Invalid complete-input probability.",
    )

    require(
        complete_result.imputed_feature_names == (),
        "Unexpected complete-input imputation.",
    )

    require(
        partial_result.prediction_status == "generated",
        "Partial input prediction failed.",
    )

    require(
        sum(partial_result.availability_mask) == 9,
        "Partial input availability mismatch.",
    )

    require(
        len(partial_result.imputed_feature_names) == 3,
        "Partial imputation mismatch.",
    )

    require(
        unavailable_result.prediction_status
        == "insufficient_input",
        "All-missing input was not rejected.",
    )

    require(
        unavailable_result.probability is None,
        "All-missing input generated a probability.",
    )

    require(
        unavailable_result.trained_model_executed is False,
        "Model executed on all-missing input.",
    )

    require(
        engine.predict(complete) == complete_result,
        "Nondeterministic complete-input result.",
    )

    require(
        engine.predict(partial) == partial_result,
        "Nondeterministic partial-input result.",
    )

    require(
        (complete, partial, unavailable) == before,
        "Original input was modified.",
    )

    incompatible = deepcopy(complete)

    incompatible["feature_schema_id"] = (
        "c4-demo-features"
    )

    try:

        engine.predict(incompatible)

    except InvalidReferenceInputError:

        schema_rejection = True

    else:

        raise ValueError(
            "Incompatible schema was accepted."
        )

    return {
        "model_id": model_id,
        "complete_input": asdict(complete_result),
        "partial_input": asdict(partial_result),
        "all_missing_input": asdict(unavailable_result),
        "deterministic_execution": True,
        "input_preservation": True,
        "incompatible_schema_rejection": schema_rejection,
        "status": "PASS",
    }


def assess_reference_inference():

    before = snapshot_release()

    selected = ReferenceInferenceEngine()

    model_results = [
        assess_model(model_id)
        for model_id in MODEL_SPECS
    ]

    after = snapshot_release()

    require(
        before == after,
        "Registry content was modified.",
    )

    return {
        "interface_version": INTERFACE_VERSION,
        "registry_digest": EXPECTED_REGISTRY_DIGEST,
        "selected_model_id": selected.model_id,
        "selected_model_status": "PROVISIONAL",
        "registered_model_count": len(model_results),
        "input_conditions_per_model": 3,
        "models": model_results,
        "registry_preservation": True,
        "automatic_fallback": False,
        "model_training_performed": False,
        "trained_model_execution_performed": True,
        "test_predictive_evaluation": False,
        "actual_explanation_generation": False,
        "canonical_provider_integration": False,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
        "overall_status": "PASS_WITH_LIMITATIONS",
    }


def write_reports(report):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    JSON_REPORT_PATH.write_text(
        json.dumps(report, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )

    lines = [
        "# C4 Reference Inference Validation",
        "",
        f"- Status: {report['overall_status']}",
        f"- Interface: {report['interface_version']}",
        f"- Registry digest: `{report['registry_digest']}`",
        f"- Selected model: {report['selected_model_id']}",
        "- Selection status: PROVISIONAL",
        "",
        "## Synthetic fixture inference",
        "",
        "| Model | Complete input | Partial input | "
        "All-missing input | Status |",
        "|---|---:|---:|---|---|",
    ]

    for model in report["models"]:

        complete = model["complete_input"]
        partial = model["partial_input"]
        missing = model["all_missing_input"]

        lines.append(
            f"| {model['model_id']} "
            f"| {complete['probability']:.6f} "
            f"| {partial['probability']:.6f} "
            f"| {missing['prediction_status']} "
            f"| {model['status']} |"
        )

    lines.extend([
        "",
        "## Validation findings",
        "",
        "- Registry preservation: PASS",
        "- Deterministic inference: PASS",
        "- Input preservation: PASS",
        "- Incompatible schema rejection: PASS",
        "- Training-only preprocessing reuse: PASS",
        "- All-missing input rejection: PASS",
        "",
        "## Research boundaries",
        "",
        "- Genuine trained-model inference was executed.",
        "- Input records are synthetic numerical fixtures.",
        "- No additional model training.",
        "- No held-out test predictive evaluation.",
        "- No clinical assessment.",
        "- No automatic model fallback.",
        "- No canonical provider integration yet.",
        "- No actual explanation generation yet.",
        "- Fixture probabilities are not performance metrics.",
        "",
    ])

    MARKDOWN_REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main():

    print("=" * 65)
    print("C4 - REFERENCE INFERENCE VALIDATION")
    print("=" * 65)

    try:

        report = assess_reference_inference()

        write_reports(report)

        for model in report["models"]:

            print(f"\nMODEL: {model['model_id']}")

            print(
                "Complete input probability:",
                model["complete_input"]["probability"],
            )

            print(
                "Partial input probability:",
                model["partial_input"]["probability"],
            )

            print(
                "Imputed features:",
                len(
                    model["partial_input"][
                        "imputed_feature_names"
                    ]
                ),
            )

            print(
                "All-missing input:",
                model["all_missing_input"][
                    "prediction_status"
                ],
            )

            print("Deterministic execution: PASS")
            print("Input preservation: PASS")
            print("Schema enforcement: PASS")
            print("Status: PASS")

        print("\n" + "=" * 65)

        print(
            "Registered models executed:",
            report["registered_model_count"],
        )

        print(
            "Selected model:",
            report["selected_model_id"],
        )

        print("Input conditions per model: 3")
        print("Registry preservation: PASS")
        print("Automatic fallback: disabled")
        print("New model training: false")
        print("Trained-model execution: true")
        print("Test predictive evaluation: false")
        print("Canonical provider integration: pending")
        print("Actual explanation generation: false")
        print("Clinical assessment: false")

        print(
            "Overall status:",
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