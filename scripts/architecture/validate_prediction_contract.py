
from __future__ import annotations

import math
import sys

from pathlib import Path

from jsonschema import (
    Draft202012Validator,
    FormatChecker
)

from validate_feature_contract import (
    EXAMPLE_PATH as FEATURE_EXAMPLE_PATH,
    OBSERVATION_EXAMPLE_PATH,
    load_json,
    validate_feature_set
)

from validate_observation_contract import (
    parse_datetime
)


ROOT_DIR = Path(__file__).resolve().parents[2]

SCHEMA_PATH = (
    ROOT_DIR
    / "contracts"
    / "schemas"
    / "prediction.schema.json"
)

EXAMPLE_PATH = (
    ROOT_DIR
    / "contracts"
    / "examples"
    / "prediction.example.json"
)

MODALITIES = (
    "text",
    "image",
    "behavior"
)


def validate_schema(prediction, schema=None):

    if schema is None:
        schema = load_json(SCHEMA_PATH)

    Draft202012Validator.check_schema(schema)

    validator = Draft202012Validator(
        schema,
        format_checker=FormatChecker()
    )

    errors = []

    for error in validator.iter_errors(prediction):

        location = ".".join(
            str(part)
            for part in error.absolute_path
        )

        errors.append(
            f"{location or 'prediction'}: "
            f"{error.message}"
        )

    return errors


def is_finite_number(value):

    if isinstance(value, bool):
        return False

    if isinstance(value, int):
        return True

    return (
        isinstance(value, float)
        and math.isfinite(value)
    )


def build_input_information(feature_set):

    features = feature_set["features"]

    available = [
        feature
        for feature in features
        if feature["value_status"] == "available"
    ]

    available_modalities = {
        feature["modality"]
        for feature in available
    }

    return {
        "total_feature_count": len(features),
        "available_feature_count": len(available),
        "missing_feature_count": (
            len(features) - len(available)
        ),
        "feature_availability_mask": [
            1
            if feature["value_status"] == "available"
            else 0
            for feature in features
        ],
        "available_modalities": [
            modality
            for modality in MODALITIES
            if modality in available_modalities
        ]
    }


def validate_uncertainty(
    uncertainty,
    score_value,
    prediction_status
):

    errors = []

    fields = (
        "method",
        "lower_bound",
        "upper_bound",
        "confidence_level"
    )

    if uncertainty["status"] == "not_estimated":

        if any(
            uncertainty[field] is not None
            for field in fields
        ):

            errors.append(
                "Unestimated uncertainty must "
                "contain null metadata."
            )

        return errors

    if prediction_status != "generated":

        errors.append(
            "Unavailable prediction cannot "
            "contain estimated uncertainty."
        )

    if any(
        uncertainty[field] is None
        for field in fields
    ):

        errors.append(
            "Estimated uncertainty requires "
            "complete interval metadata."
        )

        return errors

    lower = uncertainty["lower_bound"]
    upper = uncertainty["upper_bound"]
    confidence = uncertainty["confidence_level"]

    if not all(
        is_finite_number(value)
        for value in (lower, upper, confidence)
    ):

        errors.append(
            "Uncertainty contains non-finite values."
        )

        return errors

    if not 0 <= lower <= upper <= 1:

        errors.append(
            "Invalid uncertainty interval."
        )

    if not 0 < confidence < 1:

        errors.append(
            "Invalid confidence level."
        )

    if (
        is_finite_number(score_value)
        and not lower <= score_value <= upper
    ):

        errors.append(
            "Uncertainty interval does not "
            "contain the prediction score."
        )

    return errors


def validate_prediction(
    prediction,
    feature_set,
    observation,
    schema=None
):

    errors = validate_schema(
        prediction,
        schema
    )

    if errors:
        return errors

    feature_errors = validate_feature_set(
        feature_set,
        observation
    )

    if feature_errors:

        return [
            f"Feature contract: {error}"
            for error in feature_errors
        ]

    reference_fields = (
        "observation_id",
        "participant_id",
        "feature_set_id",
        "feature_schema_id",
        "feature_schema_version"
    )

    for field in reference_fields:

        if prediction[field] != feature_set[field]:

            errors.append(
                f"{field}: Feature reference mismatch."
            )

    if prediction["data_origin"] != feature_set["data_origin"]:

        errors.append(
            "Prediction data origin mismatch."
        )

    status = prediction["prediction_status"]
    origin = prediction["prediction_origin"]
    mode = prediction["execution_mode"]

    generated_at = prediction[
        "prediction_generated_at"
    ]

    try:

        for field in (
            "window_start",
            "window_end",
            "prediction_cutoff"
        ):

            prediction_time = parse_datetime(
                prediction[field]
            )

            observation_time = parse_datetime(
                observation[field]
            )

            if prediction_time != observation_time:

                errors.append(
                    f"{field}: Observation time mismatch."
                )

        cutoff = parse_datetime(
            prediction["prediction_cutoff"]
        )

        feature_generated_at = parse_datetime(
            feature_set["feature_set_generated_at"]
        )

        if status == "generated":

            if generated_at is None:

                errors.append(
                    "Generated prediction requires "
                    "a generation timestamp."
                )

            else:

                prediction_generated_at = parse_datetime(
                    generated_at
                )

                if prediction_generated_at < cutoff:

                    errors.append(
                        "Prediction generated before cutoff."
                    )

                if (
                    prediction_generated_at
                    < feature_generated_at
                ):

                    errors.append(
                        "Prediction generated before features."
                    )

        elif generated_at is not None:

            errors.append(
                "Unavailable prediction requires "
                "a null generation timestamp."
            )

    except ValueError as error:

        errors.append(str(error))

    expected_input = build_input_information(
        feature_set
    )

    if prediction["input_information"] != expected_input:

        errors.append(
            "Prediction input information mismatch."
        )

    if (
        status == "generated"
        and expected_input["available_feature_count"] == 0
    ):

        errors.append(
            "Generated prediction cannot use "
            "an all-missing feature set."
        )

    failure_reason = prediction["failure_reason"]

    if status == "generated":

        if failure_reason is not None:

            errors.append(
                "Generated prediction cannot "
                "contain a failure reason."
            )

    elif status == "insufficient_input":

        if failure_reason != "insufficient_features":

            errors.append(
                "Insufficient input requires "
                "insufficient_features reason."
            )

    elif status == "failed":

        allowed_reasons = {
            "unsupported_input",
            "provider_unavailable",
            "execution_error",
            "invalid_model_output"
        }

        if failure_reason not in allowed_reasons:

            errors.append(
                "Failed prediction requires "
                "a valid execution failure reason."
            )

    model = prediction["model_information"]

    if origin == "simulated":

        if model["is_trained_model"]:

            errors.append(
                "Simulated prediction cannot "
                "claim a trained model."
            )

        if model["source_component"] != "C4":

            errors.append(
                "Simulated prediction must "
                "originate from C4."
            )

        if prediction["data_origin"] != "synthetic":

            errors.append(
                "Simulated prediction requires "
                "synthetic data origin."
            )

        if model["preprocessing_version"] is not None:

            errors.append(
                "Simulated fixture must not "
                "claim model preprocessing."
            )

    else:

        if not model["is_trained_model"]:

            errors.append(
                "Model prediction origin requires "
                "trained model metadata."
            )

        if model["preprocessing_version"] is None:

            errors.append(
                "Model prediction requires "
                "preprocessing version metadata."
            )

    if (
        origin == "reference_model"
        and model["source_component"] != "C4"
    ):

        errors.append(
            "Reference model must originate from C4."
        )

    if (
        origin == "external_model"
        and model["source_component"] != "C3"
    ):

        errors.append(
            "External model must originate from C3."
        )

    if (
        mode == "standalone"
        and origin == "external_model"
    ):

        errors.append(
            "Standalone mode cannot use "
            "an external prediction model."
        )

    if (
        mode == "standalone"
        and observation["data_origin"] != "synthetic"
    ):

        errors.append(
            "Standalone mode requires "
            "synthetic observation data."
        )

    if mode == "integrated":

        if origin != "external_model":

            errors.append(
                "Integrated mode requires "
                "an external prediction model."
            )

        if observation["data_origin"] != "external":

            errors.append(
                "Integrated mode requires "
                "external observation provenance."
            )

        if feature_set["data_origin"] != "external":

            errors.append(
                "Integrated mode requires "
                "external feature provenance."
            )

        if any(
            feature["extraction_status"] == "simulated"
            for feature in feature_set["features"]
        ):

            errors.append(
                "Integrated mode cannot use "
                "simulated feature values."
            )

    target_ids = []
    target_names = []

    for score in prediction["scores"]:

        target_id = score["target_id"]

        target_ids.append(target_id)
        target_names.append(score["target_name"])

        value = score["value"]
        semantics = score["score_semantics"]
        calibration = score["calibration_status"]

        if status == "generated":

            if not is_finite_number(value):

                errors.append(
                    f"{target_id}: Generated prediction "
                    "requires a finite numeric score."
                )

            elif not 0 <= value <= 1:

                errors.append(
                    f"{target_id}: Score outside range."
                )

        elif value is not None:

            errors.append(
                f"{target_id}: Unavailable prediction "
                "requires a null score."
            )

        if semantics == "normalized_score":

            if calibration != "not_applicable":

                errors.append(
                    f"{target_id}: Normalized score "
                    "requires not_applicable calibration."
                )

        elif calibration == "not_applicable":

            errors.append(
                f"{target_id}: Probability requires "
                "explicit calibration status."
            )

        if (
            status != "generated"
            and calibration == "calibrated"
        ):

            errors.append(
                f"{target_id}: Unavailable score cannot "
                "claim evaluated calibration."
            )

        if origin == "simulated":

            if semantics != "normalized_score":

                errors.append(
                    f"{target_id}: Simulated fixture "
                    "must use normalized score semantics."
                )

            if score["uncertainty"]["status"] != "not_estimated":

                errors.append(
                    f"{target_id}: Simulated fixture "
                    "cannot claim estimated uncertainty."
                )

        uncertainty_errors = validate_uncertainty(
            score["uncertainty"],
            value,
            status
        )

        errors.extend(
            f"{target_id}: {error}"
            for error in uncertainty_errors
        )

    if len(target_ids) != len(set(target_ids)):

        errors.append(
            "Duplicate prediction target identifiers."
        )

    if len(target_names) != len(set(target_names)):

        errors.append(
            "Duplicate prediction target names."
        )

    return errors


def get_comparison_key(prediction):

    model = prediction["model_information"]

    target_definitions = tuple(
        sorted(
            (
                score["target_id"],
                score["target_name"],
                score["score_semantics"],
                score["calibration_status"]
            )
            for score in prediction["scores"]
        )
    )

    return (
        prediction["participant_id"],
        prediction["contract_version"],
        prediction["prediction_origin"],
        prediction["execution_mode"],
        prediction["data_origin"],
        prediction["feature_schema_id"],
        prediction["feature_schema_version"],
        prediction["target_schema_id"],
        prediction["target_schema_version"],
        model["provider_id"],
        model["source_component"],
        model["model_id"],
        model["model_version"],
        model["is_trained_model"],
        model["preprocessing_version"],
        target_definitions
    )


def check_longitudinal_compatibility(
    previous,
    current
):

    # Both predictions must already have passed
    # their complete cross-contract validation.

    reasons = []

    if previous["prediction_status"] != "generated":

        reasons.append(
            "Previous prediction is unavailable."
        )

    if current["prediction_status"] != "generated":

        reasons.append(
            "Current prediction is unavailable."
        )

    if (
        previous["prediction_id"]
        == current["prediction_id"]
    ):

        reasons.append(
            "Prediction identifiers must differ."
        )

    if (
        previous["observation_id"]
        == current["observation_id"]
    ):

        reasons.append(
            "Observation identifiers must differ."
        )

    previous_cutoff = parse_datetime(
        previous["prediction_cutoff"]
    )

    current_cutoff = parse_datetime(
        current["prediction_cutoff"]
    )

    if previous_cutoff >= current_cutoff:

        reasons.append(
            "Prediction chronology is not increasing."
        )

    previous_end = parse_datetime(
        previous["window_end"]
    )

    current_start = parse_datetime(
        current["window_start"]
    )

    if previous_end > current_start:

        reasons.append(
            "Observation windows overlap."
        )

    if (
        get_comparison_key(previous)
        != get_comparison_key(current)
    ):

        reasons.append(
            "Prediction comparison metadata mismatch."
        )

    if (
        previous["input_information"]
        ["feature_availability_mask"]
        != current["input_information"]
        ["feature_availability_mask"]
    ):

        reasons.append(
            "Feature availability masks differ."
        )

    if (
        previous["input_information"]
        ["available_modalities"]
        != current["input_information"]
        ["available_modalities"]
    ):

        reasons.append(
            "Available modalities differ."
        )

    return {
        "compatible": not reasons,
        "reasons": reasons
    }


def main():

    print("=" * 60)
    print("C4 - PREDICTION CONTRACT VALIDATION")
    print("=" * 60)

    try:

        prediction = load_json(EXAMPLE_PATH)

        feature_set = load_json(
            FEATURE_EXAMPLE_PATH
        )

        observation = load_json(
            OBSERVATION_EXAMPLE_PATH
        )

        errors = validate_prediction(
            prediction,
            feature_set,
            observation
        )

    except Exception as error:

        print(f"\nVALIDATION FAILED: {error}")

        return 1

    if errors:

        print("\nVALIDATION FAILED")

        for error in errors:

            print(f"  - {error}")

        return 1

    print("\nVALIDATION PASSED")

    fields = (
        ("Contract version", "contract_version"),
        ("Prediction ID", "prediction_id"),
        ("Observation ID", "observation_id"),
        ("Feature set ID", "feature_set_id"),
        ("Prediction status", "prediction_status"),
        ("Prediction origin", "prediction_origin"),
        ("Execution mode", "execution_mode"),
        ("Data origin", "data_origin")
    )

    for label, field in fields:

        print(f"{label}: {prediction[field]}")

    print("\nPrediction scores:")

    for score in prediction["scores"]:

        print(
            f"  {score['target_name']}: "
            f"{score['value']} "
            f"({score['score_semantics']})"
        )

        print(
            "  Uncertainty:",
            score["uncertainty"]["status"]
        )

    info = prediction["input_information"]

    print(
        "\nTotal features:",
        info["total_feature_count"]
    )

    print(
        "Available features:",
        info["available_feature_count"]
    )

    print(
        "Missing features:",
        info["missing_feature_count"]
    )

    print(
        "Availability mask:",
        info["feature_availability_mask"]
    )

    print(
        "Available modalities:",
        info["available_modalities"]
    )

    print(
        "Trained model:",
        str(
            prediction["model_information"]
            ["is_trained_model"]
        ).lower()
    )

    print("Observation traceability: PASSED")
    print("Feature traceability: PASSED")
    print("Temporal consistency: PASSED")
    print("Prediction provenance: PASSED")
    print("Clinical assessment: false")

    return 0


if __name__ == "__main__":

    sys.exit(main())
