
import json
import sys
from pathlib import Path

from jsonschema import Draft202012Validator


ROOT_DIR = Path(__file__).resolve().parents[2]

SCHEMA_PATH = (
    ROOT_DIR
    / "contracts"
    / "schemas"
    / "model_capability.schema.json"
)

EXAMPLE_PATH = (
    ROOT_DIR
    / "contracts"
    / "examples"
    / "model_capability.example.json"
)


METHOD_REQUIREMENTS = {
    "shap_model_agnostic": (
        "prediction_callable_available",
        "feature_metadata_available",
        "preprocessing_available",
        "background_data_available",
    ),
    "shap_tree": (
        "model_object_available",
        "feature_metadata_available",
        "preprocessing_available",
    ),
    "lime_tabular": (
        "prediction_callable_available",
        "feature_metadata_available",
        "preprocessing_available",
        "reference_data_available",
    ),
}


def load_json(path):
    with Path(path).open(
        "r",
        encoding="utf-8-sig",
    ) as file:
        return json.load(file)


def validate_schema(capability, schema=None):
    if schema is None:
        schema = load_json(SCHEMA_PATH)

    Draft202012Validator.check_schema(schema)

    validator = Draft202012Validator(schema)

    errors = []

    for error in validator.iter_errors(capability):
        location = ".".join(
            str(part) for part in error.absolute_path
        )

        errors.append(
            f"{location or 'root'}: {error.message}"
        )

    return errors


def _assess_method(capability, method):
    """
    Assess declared prerequisites.

    This does not execute or verify an explainer.
    """

    model = capability["model_information"]
    resources = capability["capabilities"]

    reasons = []

    if not model["is_trained_model"]:
        reasons.append("trained_model_required")

    if model["prediction_origin"] == "simulated":
        reasons.append("simulated_prediction_source")

    for requirement in METHOD_REQUIREMENTS[method]:
        if not resources[requirement]:
            reasons.append(
                f"missing_{requirement}"
            )

    if method == "shap_tree":
        if model["model_family"] != "tree":
            reasons.append(
                "tree_model_family_required"
            )

    return {
        "method": method,
        "eligible": len(reasons) == 0,
        "reasons": reasons,
        "runtime_verified": False,
    }


def validate_model_capability(capability, schema=None):
    errors = validate_schema(capability, schema)

    if errors:
        return errors

    model = capability["model_information"]
    inputs = capability["input_information"]
    outputs = capability["output_information"]
    resources = capability["capabilities"]

    origin = model["prediction_origin"]
    family = model["model_family"]
    trained = model["is_trained_model"]

    declared_methods = capability[
        "supported_explanation_methods"
    ]

    # 1. Model identity and provenance.

    if origin == "simulated":
        if trained:
            errors.append(
                "Simulated source cannot claim a trained model."
            )

        if family != "simulated":
            errors.append(
                "Simulated source requires simulated model family."
            )

        if model["source_component"] != "C4":
            errors.append(
                "Local simulated source must belong to C4."
            )

        if resources["model_object_available"]:
            errors.append(
                "Simulated source cannot claim a trained model object."
            )

        if outputs["supported_score_semantics"] != [
            "normalized_score"
        ]:
            errors.append(
                "Simulated source supports normalized scores only."
            )

        if declared_methods:
            errors.append(
                "Simulated source cannot declare actual "
                "model explanation methods."
            )

    else:
        if not trained:
            errors.append(
                "Reference or external model must be trained."
            )

        if family == "simulated":
            errors.append(
                "Trained model cannot use simulated model family."
            )

    if origin == "reference_model":
        if model["source_component"] != "C4":
            errors.append(
                "Independent reference model must belong to C4."
            )

    if origin == "external_model":
        if model["source_component"] != "C3":
            errors.append(
                "External prediction model must belong to C3."
            )

    # 2. Feature metadata consistency.

    feature_metadata_present = (
        inputs["feature_schema_id"] is not None
        and inputs["feature_schema_version"] is not None
        and len(inputs["feature_names"]) > 0
    )

    feature_metadata_empty = (
        inputs["feature_schema_id"] is None
        and inputs["feature_schema_version"] is None
        and len(inputs["feature_names"]) == 0
    )

    if resources["feature_metadata_available"]:
        if not feature_metadata_present:
            errors.append(
                "Available feature metadata requires schema ID, "
                "schema version and ordered feature names."
            )
    elif not feature_metadata_empty:
        errors.append(
            "Unavailable feature metadata must not contain "
            "partial or contradictory metadata."
        )

    # 3. Preprocessing metadata consistency.

    preprocessing_present = (
        inputs["preprocessing_id"] is not None
        and inputs["preprocessing_version"] is not None
    )

    preprocessing_empty = (
        inputs["preprocessing_id"] is None
        and inputs["preprocessing_version"] is None
    )

    if resources["preprocessing_available"]:
        if not preprocessing_present:
            errors.append(
                "Available preprocessing requires ID and version."
            )
    elif not preprocessing_empty:
        errors.append(
            "Unavailable preprocessing must not contain metadata."
        )

    # 4. Explanation method prerequisites.

    for method in declared_methods:
        assessment = _assess_method(
            capability,
            method,
        )

        if not assessment["eligible"]:
            reasons = ", ".join(
                assessment["reasons"]
            )

            errors.append(
                f"Method {method} is not eligible: {reasons}"
            )

    return errors


def assess_explanation_methods(capability):
    """
    Return prerequisite eligibility for known methods.

    Eligibility is not proof of actual explainer support.
    """

    errors = validate_model_capability(capability)

    if errors:
        raise ValueError(
            "Invalid model capability: "
            + "; ".join(errors)
        )

    declared = capability[
        "supported_explanation_methods"
    ]

    assessments = []

    for method in METHOD_REQUIREMENTS:
        result = _assess_method(
            capability,
            method,
        )

        result["declared_supported"] = (
            method in declared
        )

        result["ready_for_runtime_verification"] = (
            result["eligible"]
            and result["declared_supported"]
        )

        assessments.append(result)

    return assessments


def main():
    print("=" * 60)
    print("C4 - MODEL CAPABILITY CONTRACT VALIDATION")
    print("=" * 60)

    try:
        capability = load_json(EXAMPLE_PATH)

        errors = validate_model_capability(
            capability
        )

        if errors:
            print("\nVALIDATION FAILED")

            for error in errors:
                print(f"  - {error}")

            return 1

        assessments = assess_explanation_methods(
            capability
        )

    except Exception as error:
        print(f"\nVALIDATION ERROR: {error}")
        return 1

    model = capability["model_information"]

    print("\nVALIDATION PASSED")

    print(
        "Contract version:",
        capability["contract_version"],
    )

    print(
        "Capability ID:",
        capability["capability_id"],
    )

    print("Model ID:", model["model_id"])
    print("Model version:", model["model_version"])
    print("Model family:", model["model_family"])

    print(
        "Prediction origin:",
        model["prediction_origin"],
    )

    print(
        "Trained model:",
        str(model["is_trained_model"]).lower(),
    )

    print("\nDeclared capabilities:")

    for name, available in capability[
        "capabilities"
    ].items():
        print(
            f"  {name}: "
            f"{str(available).lower()}"
        )

    print("\nExplanation method assessment:")

    for result in assessments:
        status = (
            "ELIGIBLE"
            if result["eligible"]
            else "NOT ELIGIBLE"
        )

        print(
            f"  {result['method']}: {status}"
        )

        if result["reasons"]:
            print(
                "    Reasons:",
                ", ".join(result["reasons"]),
            )

    eligible_count = sum(
        result["eligible"]
        for result in assessments
    )

    ready_count = sum(
        result["ready_for_runtime_verification"]
        for result in assessments
    )

    print(
        "\nEligible explanation methods:",
        eligible_count,
    )

    print(
        "Methods ready for runtime verification:",
        ready_count,
    )

    print(
        "Runtime-verified explanation methods: 0"
    )

    print(
        "Verification status:",
        capability["verification_status"],
    )

    print(
        "Clinical assessment:",
        str(
            capability["is_clinical_assessment"]
        ).lower(),
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
