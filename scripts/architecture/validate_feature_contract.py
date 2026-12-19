
from __future__ import annotations

import math
import sys

from collections import Counter
from pathlib import Path

from jsonschema import (
    Draft202012Validator,
    FormatChecker
)

from validate_observation_contract import (
    EXAMPLE_PATH as OBSERVATION_EXAMPLE_PATH,
    load_json,
    parse_datetime,
    validate_observation
)


ROOT_DIR = Path(__file__).resolve().parents[2]

SCHEMA_PATH = (
    ROOT_DIR
    / "contracts"
    / "schemas"
    / "feature.schema.json"
)

EXAMPLE_PATH = (
    ROOT_DIR
    / "contracts"
    / "examples"
    / "feature.example.json"
)

MODALITIES = (
    "text",
    "image",
    "behavior"
)


def validate_schema(feature_set, schema=None):

    if schema is None:
        schema = load_json(SCHEMA_PATH)

    Draft202012Validator.check_schema(schema)

    validator = Draft202012Validator(
        schema,
        format_checker=FormatChecker()
    )

    errors = []

    for error in validator.iter_errors(feature_set):

        location = ".".join(
            str(part)
            for part in error.absolute_path
        )

        errors.append(
            f"{location or 'feature_set'}: "
            f"{error.message}"
        )

    return errors


def combine_origins(origins):

    origins = set(origins)

    if not origins:
        return None

    if origins == {"synthetic"}:
        return "synthetic"

    if origins == {"external"}:
        return "external"

    return "mixed"


def validate_feature_set(
    feature_set,
    observation,
    schema=None
):

    errors = validate_schema(
        feature_set,
        schema
    )

    if errors:
        return errors

    observation_errors = validate_observation(
        observation
    )

    if observation_errors:

        return [
            f"Observation contract: {error}"
            for error in observation_errors
        ]

    if (
        feature_set["observation_id"]
        != observation["observation_id"]
    ):

        errors.append(
            "Observation identifier mismatch."
        )

    if (
        feature_set["participant_id"]
        != observation["participant_id"]
    ):

        errors.append(
            "Participant identifier mismatch."
        )

    try:

        feature_cutoff = parse_datetime(
            feature_set["prediction_cutoff"]
        )

        observation_cutoff = parse_datetime(
            observation["prediction_cutoff"]
        )

        generated_at = parse_datetime(
            feature_set["feature_set_generated_at"]
        )

        if feature_cutoff != observation_cutoff:

            errors.append(
                "Prediction cutoff mismatch."
            )

        if generated_at < feature_cutoff:

            errors.append(
                "Feature set generated before cutoff."
            )

    except ValueError as error:

        return [str(error)]

    evidence_lookup = {

        evidence["evidence_id"]: evidence

        for evidence in observation["evidence"]
    }

    feature_ids = []

    feature_names = []

    available_origins = []

    for feature in feature_set["features"]:

        feature_id = feature["feature_id"]

        feature_name = feature["feature_name"]

        modality = feature["modality"]

        value = feature["value"]

        value_status = feature["value_status"]

        extraction_status = feature[
            "extraction_status"
        ]

        origin = feature["data_origin"]

        evidence_ids = feature["evidence_ids"]

        feature_ids.append(feature_id)

        feature_names.append(feature_name)

        modality_status = observation[
            "modality_status"
        ][modality]

        if value_status == "available":

            available_origins.append(origin)

            if modality_status != "available":

                errors.append(
                    f"{feature_id}: Available feature "
                    "has unavailable source modality."
                )

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
            ):

                errors.append(
                    f"{feature_id}: Invalid numeric value."
                )

            elif isinstance(value, float) and not math.isfinite(value):

                errors.append(
                    f"{feature_id}: Non-finite numeric value."
                )

        if value_status == "missing":

            if (
                feature["missing_reason"]
                == "modality_unavailable"
                and modality_status == "available"
            ):

                errors.append(
                    f"{feature_id}: Missing reason "
                    "conflicts with modality status."
                )

        if (
            extraction_status == "simulated"
            and origin != "synthetic"
        ):

            errors.append(
                f"{feature_id}: Simulated feature "
                "must have synthetic origin."
            )

        if (
            feature["extraction_method"]
            == "synthetic_fixture"
            and extraction_status == "computed"
        ):

            errors.append(
                f"{feature_id}: Synthetic fixture "
                "cannot claim computed extraction."
            )

        referenced_origins = []

        for evidence_id in evidence_ids:

            evidence = evidence_lookup.get(
                evidence_id
            )

            if evidence is None:

                errors.append(
                    f"{feature_id}: Unknown evidence "
                    f"reference {evidence_id}."
                )

                continue

            if evidence["modality"] != modality:

                errors.append(
                    f"{feature_id}: Evidence modality "
                    "mismatch."
                )

            if (
                evidence["participant_id"]
                != feature_set["participant_id"]
            ):

                errors.append(
                    f"{feature_id}: Evidence participant "
                    "mismatch."
                )

            evidence_available_at = parse_datetime(
                evidence["available_at"]
            )

            if evidence_available_at > feature_cutoff:

                errors.append(
                    f"{feature_id}: Evidence available "
                    "after prediction cutoff."
                )

            referenced_origins.append(
                evidence["data_origin"]
            )

        if referenced_origins:

            expected_origin = combine_origins(
                referenced_origins
            )

            if extraction_status == "simulated":

                if expected_origin != "synthetic":

                    errors.append(
                        f"{feature_id}: Simulated feature "
                        "references non-synthetic evidence."
                    )

            elif origin != expected_origin:

                errors.append(
                    f"{feature_id}: Feature provenance "
                    "does not match source evidence."
                )

    if len(feature_ids) != len(set(feature_ids)):

        errors.append(
            "Duplicate feature identifiers."
        )

    if len(feature_names) != len(set(feature_names)):

        errors.append(
            "Duplicate feature names."
        )

    if feature_set["feature_order"] != feature_names:

        errors.append(
            "Feature ordering mismatch."
        )

    expected_origin = combine_origins(
        available_origins
    )

    if expected_origin is None:

        expected_origin = observation["data_origin"]

    if feature_set["data_origin"] != expected_origin:

        errors.append(
            "Feature set provenance mismatch."
        )

    return errors


def build_ordered_vector(
    feature_set,
    observation
):

    errors = validate_feature_set(
        feature_set,
        observation
    )

    if errors:

        raise ValueError(
            "; ".join(errors)
        )

    feature_lookup = {

        feature["feature_name"]: feature

        for feature in feature_set["features"]
    }

    names = list(
        feature_set["feature_order"]
    )

    values = [

        feature_lookup[name]["value"]

        for name in names
    ]

    availability_mask = [

        1
        if feature_lookup[name]["value_status"]
        == "available"
        else 0

        for name in names
    ]

    return {
        "feature_names": names,
        "values": values,
        "availability_mask": availability_mask
    }


def main():

    print("=" * 60)
    print("C4 - FEATURE CONTRACT VALIDATION")
    print("=" * 60)

    try:

        feature_set = load_json(
            EXAMPLE_PATH
        )

        observation = load_json(
            OBSERVATION_EXAMPLE_PATH
        )

        errors = validate_feature_set(
            feature_set,
            observation
        )

        if errors:

            print("\nVALIDATION FAILED")

            for error in errors:

                print(f"  - {error}")

            return 1

        vector = build_ordered_vector(
            feature_set,
            observation
        )

    except Exception as error:

        print(f"\nVALIDATION FAILED: {error}")

        return 1

    feature_counts = Counter(

        feature["value_status"]

        for feature in feature_set["features"]
    )

    modality_counts = Counter(

        feature["modality"]

        for feature in feature_set["features"]
    )

    extraction_counts = Counter(

        feature["extraction_status"]

        for feature in feature_set["features"]
    )

    print("\nVALIDATION PASSED")

    print(
        "Contract version:",
        feature_set["contract_version"]
    )

    print(
        "Feature set ID:",
        feature_set["feature_set_id"]
    )

    print(
        "Observation ID:",
        feature_set["observation_id"]
    )

    print(
        "Total features:",
        len(feature_set["features"])
    )

    print(
        "Available features:",
        feature_counts["available"]
    )

    print(
        "Missing features:",
        feature_counts["missing"]
    )

    print("\nModality summary:")

    for modality in MODALITIES:

        print(
            f"  {modality}: "
            f"{modality_counts[modality]}"
        )

    print("\nExtraction summary:")

    for status, count in sorted(
        extraction_counts.items()
    ):

        print(f"  {status}: {count}")

    print(
        "\nOrdered feature names:",
        vector["feature_names"]
    )

    print(
        "Ordered feature values:",
        vector["values"]
    )

    print(
        "Availability mask:",
        vector["availability_mask"]
    )

    print(
        "Data origin:",
        feature_set["data_origin"]
    )

    print("Evidence traceability: PASSED")

    print("Temporal consistency: PASSED")

    print("Feature ordering: PASSED")

    print("Clinical assessment: false")

    return 0


if __name__ == "__main__":

    sys.exit(main())
