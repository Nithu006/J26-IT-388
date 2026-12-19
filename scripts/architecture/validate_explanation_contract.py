
from __future__ import annotations

import math
import sys

from pathlib import Path

from jsonschema import (
    Draft202012Validator,
    FormatChecker,
)

from validate_prediction_contract import (
    EXAMPLE_PATH as PREDICTION_EXAMPLE_PATH,
    FEATURE_EXAMPLE_PATH,
    OBSERVATION_EXAMPLE_PATH,
    load_json,
    is_finite_number,
    validate_prediction,
)

from validate_observation_contract import (
    parse_datetime,
)

from validate_model_capability import (
    EXAMPLE_PATH as CAPABILITY_EXAMPLE_PATH,
    validate_model_capability,
    assess_explanation_methods,
)


ROOT_DIR = Path(__file__).resolve().parents[2]

SCHEMA_PATH = (
    ROOT_DIR
    / "contracts"
    / "schemas"
    / "explanation.schema.json"
)

EXAMPLE_PATH = (
    ROOT_DIR
    / "contracts"
    / "examples"
    / "explanation.example.json"
)

MODALITIES = ("text", "image", "behavior")

SHAP_METHODS = {
    "shap_model_agnostic",
    "shap_tree",
}

NUMERIC_TOLERANCE = 1e-6


def validate_schema(explanation, schema=None):

    if schema is None:
        schema = load_json(SCHEMA_PATH)

    Draft202012Validator.check_schema(schema)

    validator = Draft202012Validator(
        schema,
        format_checker=FormatChecker(),
    )

    errors = []

    for error in validator.iter_errors(explanation):

        location = ".".join(
            str(part)
            for part in error.absolute_path
        )

        errors.append(
            f"{location or 'explanation'}: "
            f"{error.message}"
        )

    return errors


def attribution_direction(value):

    if not is_finite_number(value):
        raise ValueError(
            "Attribution must be a finite number."
        )

    if value > 0:
        return "positive"

    if value < 0:
        return "negative"

    return "neutral"


def aggregate_modality_contributions(attributions):
    """
    Aggregate compatible SHAP values by modality.

    This function performs arithmetic only.
    It does not calculate or verify SHAP values.
    """

    grouped = {
        modality: []
        for modality in MODALITIES
    }

    seen_features = set()

    for attribution in attributions:

        modality = attribution["modality"]
        feature_id = attribution["feature_id"]
        value = attribution["attribution_value"]

        if modality not in grouped:
            raise ValueError("Unknown modality.")

        if feature_id in seen_features:
            raise ValueError(
                "Duplicate feature attribution."
            )

        seen_features.add(feature_id)

        if attribution["attribution_kind"] != "shap_value":
            raise ValueError(
                "Modality aggregation requires SHAP values."
            )

        if not is_finite_number(value):
            raise ValueError(
                "Non-finite attribution value."
            )

        grouped[modality].append(value)

    total_absolute = math.fsum(
        abs(value)
        for values in grouped.values()
        for value in values
    )

    results = []

    for modality in MODALITIES:

        values = grouped[modality]

        if not values:
            continue

        absolute = math.fsum(
            abs(value)
            for value in values
        )

        results.append({
            "modality": modality,
            "feature_count": len(values),
            "signed_contribution": math.fsum(values),
            "absolute_contribution": absolute,
            "absolute_share": (
                absolute / total_absolute
                if total_absolute > 0
                else None
            ),
        })

    return results


def validate_model_alignment(
    prediction,
    feature_set,
    capability,
):

    errors = []

    prediction_model = prediction["model_information"]
    capability_model = capability["model_information"]

    for field in (
        "model_id",
        "model_version",
        "source_component",
        "is_trained_model",
    ):

        if prediction_model[field] != capability_model[field]:
            errors.append(
                f"{field}: Model capability mismatch."
            )

    if (
        prediction["prediction_origin"]
        != capability_model["prediction_origin"]
    ):
        errors.append(
            "Prediction origin and capability mismatch."
        )

    resources = capability["capabilities"]
    inputs = capability["input_information"]

    if resources["feature_metadata_available"]:

        for field in (
            "feature_schema_id",
            "feature_schema_version",
        ):

            if inputs[field] != feature_set[field]:
                errors.append(
                    f"{field}: Model input schema mismatch."
                )

        if inputs["feature_names"] != feature_set["feature_order"]:
            errors.append(
                "Model feature order mismatch."
            )

    if resources["preprocessing_available"]:

        if (
            inputs["preprocessing_version"]
            != prediction_model["preprocessing_version"]
        ):
            errors.append(
                "Model preprocessing version mismatch."
            )

    supported_semantics = capability[
        "output_information"
    ]["supported_score_semantics"]

    for score in prediction["scores"]:

        if score["score_semantics"] not in supported_semantics:
            errors.append(
                "Prediction score semantics unsupported "
                "by model capability."
            )

    return errors


def validate_attribution_references(
    attributions,
    feature_set,
    method,
):
    """
    Validate feature and evidence references.

    This helper does not prove that attribution values
    were generated by an actual explainer.
    """

    errors = []

    features = {
        feature["feature_id"]: feature
        for feature in feature_set["features"]
    }

    seen = set()

    if method in SHAP_METHODS:
        expected_kind = "shap_value"

    elif method == "lime_tabular":
        expected_kind = "lime_coefficient"

    else:
        return ["Unsupported attribution method."]

    for attribution in attributions:

        feature_id = attribution["feature_id"]

        if feature_id in seen:
            errors.append(
                f"{feature_id}: Duplicate attribution."
            )

        seen.add(feature_id)

        feature = features.get(feature_id)

        if feature is None:
            errors.append(
                f"{feature_id}: Unknown feature."
            )
            continue

        if feature["value_status"] != "available":
            errors.append(
                f"{feature_id}: Missing feature cannot "
                "receive an evidence-backed attribution "
                "under this contract version."
            )

        for field in (
            "feature_name",
            "modality",
        ):

            if attribution[field] != feature[field]:
                errors.append(
                    f"{feature_id}: {field} mismatch."
                )

        if (
            not is_finite_number(
                attribution["feature_value"]
            )
            or attribution["feature_value"] != feature["value"]
        ):
            errors.append(
                f"{feature_id}: Feature value mismatch."
            )

        if set(attribution["evidence_ids"]) != set(
            feature["evidence_ids"]
        ):
            errors.append(
                f"{feature_id}: Evidence references mismatch."
            )

        if attribution["attribution_kind"] != expected_kind:
            errors.append(
                f"{feature_id}: Attribution kind mismatch."
            )

        value = attribution["attribution_value"]

        if not is_finite_number(value):
            errors.append(
                f"{feature_id}: Non-finite attribution."
            )

        elif (
            attribution["direction"]
            != attribution_direction(value)
        ):
            errors.append(
                f"{feature_id}: Attribution direction mismatch."
            )

    return errors


def validate_shap_additivity(
    base_value,
    attributions,
    explained_output,
):
    """
    Check arithmetic consistency in one output space.

    This does not establish explanation fidelity.
    """

    values = [
        base_value,
        explained_output,
        *[
            item["attribution_value"]
            for item in attributions
        ],
    ]

    if not all(
        is_finite_number(value)
        for value in values
    ):
        return [
            "SHAP additivity requires finite numeric values."
        ]

    if any(
        item["attribution_kind"] != "shap_value"
        for item in attributions
    ):
        return [
            "SHAP additivity requires SHAP values."
        ]

    reconstructed = math.fsum([
        base_value,
        *[
            item["attribution_value"]
            for item in attributions
        ],
    ])

    if not math.isclose(
        reconstructed,
        explained_output,
        rel_tol=0.0,
        abs_tol=NUMERIC_TOLERANCE,
    ):
        return [
            "SHAP contributions do not reconstruct "
            "the explained output."
        ]

    return []


def validate_explanation(
    explanation,
    prediction,
    feature_set,
    observation,
    capability,
    schema=None,
):

    errors = validate_schema(
        explanation,
        schema,
    )

    if errors:
        return errors

    prediction_errors = validate_prediction(
        prediction,
        feature_set,
        observation,
    )

    if prediction_errors:
        return [
            f"Prediction contract: {error}"
            for error in prediction_errors
        ]

    capability_errors = validate_model_capability(
        capability
    )

    if capability_errors:
        return [
            f"Capability contract: {error}"
            for error in capability_errors
        ]

    errors.extend(
        validate_model_alignment(
            prediction,
            feature_set,
            capability,
        )
    )

    for field in (
        "prediction_id",
        "observation_id",
        "participant_id",
        "feature_set_id",
        "data_origin",
    ):

        if explanation[field] != prediction[field]:
            errors.append(
                f"{field}: Prediction reference mismatch."
            )

    if (
        explanation["capability_id"]
        != capability["capability_id"]
    ):
        errors.append(
            "Capability reference mismatch."
        )

    targets = {
        score["target_id"]: score
        for score in prediction["scores"]
    }

    target = targets.get(
        explanation["target_id"]
    )

    if target is None:
        errors.append(
            "Unknown prediction target."
        )

    status = explanation["explanation_status"]
    method = explanation["explanation_method"]
    reason = explanation["failure_reason"]

    prediction_status = prediction["prediction_status"]
    prediction_origin = prediction["prediction_origin"]

    assessments = {
        item["method"]: item
        for item in assess_explanation_methods(
            capability
        )
    }

    # Unavailable and failed explanation records
    # must not contain attribution results.

    if status != "generated":

        nullable_fields = (
            "explanation_generated_at",
            "explainer_version",
            "reference_data_id",
            "output_space",
            "explained_output",
            "base_value",
        )

        for field in nullable_fields:

            if explanation[field] is not None:
                errors.append(
                    f"{field}: Unavailable explanation "
                    "requires null."
                )

        if explanation["attributions"]:
            errors.append(
                "Unavailable explanation cannot "
                "contain attributions."
            )

        if explanation["modality_contributions"]:
            errors.append(
                "Unavailable explanation cannot "
                "contain modality contributions."
            )

        if explanation["actual_model_attribution"]:
            errors.append(
                "Unavailable explanation cannot "
                "claim actual model attribution."
            )

        if reason is None:
            errors.append(
                "Unavailable explanation requires a reason."
            )

        # Priority: prediction availability first,
        # then simulated source, then method capability.

        if prediction_status != "generated":

            if (
                status != "unavailable"
                or reason != "prediction_unavailable"
                or method is not None
            ):
                errors.append(
                    "Unavailable prediction requires "
                    "prediction_unavailable explanation."
                )

        elif prediction_origin == "simulated":

            if (
                status != "unavailable"
                or reason != "simulated_prediction"
                or method is not None
            ):
                errors.append(
                    "Simulated prediction requires "
                    "simulated_prediction explanation."
                )

        elif status == "unavailable":

            if reason not in {
                "method_not_eligible",
                "runtime_not_verified",
                "unsupported_input",
            }:
                errors.append(
                    "Invalid explanation unavailability reason."
                )

            if reason in {
                "method_not_eligible",
                "runtime_not_verified",
            }:

                if method is None:
                    errors.append(
                        "Method-specific reason requires a method."
                    )

                else:
                    ready = assessments[method][
                        "ready_for_runtime_verification"
                    ]

                    if reason == "method_not_eligible" and ready:
                        errors.append(
                            "Declared method is eligible "
                            "for runtime verification."
                        )

                    if reason == "runtime_not_verified" and not ready:
                        errors.append(
                            "Method prerequisites are not satisfied."
                        )

        elif status == "failed":

            if reason not in {
                "explainer_execution_error",
                "invalid_explanation_output",
            }:
                errors.append(
                    "Invalid explanation failure reason."
                )

            if method is None:
                errors.append(
                    "Failed explanation requires a method."
                )

            elif not assessments[method][
                "ready_for_runtime_verification"
            ]:
                errors.append(
                    "Failed explanation requires an "
                    "eligible declared method."
                )

        return errors

    # Generated explanation records are intentionally
    # blocked until actual runtime integration exists.

    if prediction_status != "generated":
        errors.append(
            "Generated explanation requires "
            "an available prediction."
        )

    if prediction_origin == "simulated":
        errors.append(
            "Simulated prediction cannot produce "
            "actual model attributions."
        )

    if reason is not None:
        errors.append(
            "Generated explanation cannot "
            "contain a failure reason."
        )

    if method is None:
        errors.append(
            "Generated explanation requires a method."
        )

    elif not assessments[method][
        "ready_for_runtime_verification"
    ]:
        errors.append(
            "Explanation method prerequisites "
            "are not satisfied."
        )

    if not explanation["actual_model_attribution"]:
        errors.append(
            "Generated explanation requires "
            "actual attribution provenance."
        )

    for field in (
        "explanation_generated_at",
        "explainer_version",
        "output_space",
        "explained_output",
    ):

        if explanation[field] is None:
            errors.append(
                f"{field}: Required for generated explanation."
            )

    if (
        explanation["explanation_generated_at"] is not None
        and prediction["prediction_generated_at"] is not None
    ):

        try:

            if parse_datetime(
                explanation["explanation_generated_at"]
            ) < parse_datetime(
                prediction["prediction_generated_at"]
            ):
                errors.append(
                    "Explanation generated before prediction."
                )

        except ValueError as error:
            errors.append(str(error))

    if not explanation["attributions"]:
        errors.append(
            "Generated explanation requires attributions."
        )

    if method is not None:

        errors.extend(
            validate_attribution_references(
                explanation["attributions"],
                feature_set,
                method,
            )
        )

    # Step 5 only permits not_runtime_verified.
    # Do not remove this guard merely to pass a test.

    errors.append(
        "Actual explanation generation is not "
        "runtime-verified in this contract version."
    )

    return errors


def main():

    print("=" * 60)
    print("C4 - EXPLANATION CONTRACT VALIDATION")
    print("=" * 60)

    try:

        explanation = load_json(EXAMPLE_PATH)

        prediction = load_json(
            PREDICTION_EXAMPLE_PATH
        )

        feature_set = load_json(
            FEATURE_EXAMPLE_PATH
        )

        observation = load_json(
            OBSERVATION_EXAMPLE_PATH
        )

        capability = load_json(
            CAPABILITY_EXAMPLE_PATH
        )

        errors = validate_explanation(
            explanation,
            prediction,
            feature_set,
            observation,
            capability,
        )

    except Exception as error:

        print(f"\nVALIDATION ERROR: {error}")
        return 1

    if errors:

        print("\nVALIDATION FAILED")

        for error in errors:
            print(f"  - {error}")

        return 1

    print("\nVALIDATION PASSED")

    fields = (
        ("Contract version", "contract_version"),
        ("Explanation ID", "explanation_id"),
        ("Prediction ID", "prediction_id"),
        ("Feature set ID", "feature_set_id"),
        ("Capability ID", "capability_id"),
        ("Target ID", "target_id"),
        ("Explanation scope", "explanation_scope"),
        ("Explanation status", "explanation_status"),
        ("Explanation method", "explanation_method"),
        ("Failure reason", "failure_reason"),
        ("Data origin", "data_origin"),
    )

    for label, field in fields:
        print(f"{label}: {explanation[field]}")

    print(
        "Feature attributions:",
        len(explanation["attributions"]),
    )

    print(
        "Modality contributions:",
        len(explanation["modality_contributions"]),
    )

    print(
        "Actual model attribution:",
        str(
            explanation["actual_model_attribution"]
        ).lower(),
    )

    print("Prediction traceability: PASSED")
    print("Model capability alignment: PASSED")
    print("Explanation availability validation: PASSED")
    print("Clinical assessment: false")

    return 0


if __name__ == "__main__":
    sys.exit(main())
