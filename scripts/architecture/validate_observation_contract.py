
from __future__ import annotations

import json
import sys

from collections import Counter
from datetime import datetime
from pathlib import Path

from jsonschema import (
    Draft202012Validator,
    FormatChecker
)


ROOT_DIR = Path(__file__).resolve().parents[2]

SCHEMA_PATH = (
    ROOT_DIR
    / "contracts"
    / "schemas"
    / "observation.schema.json"
)

EXAMPLE_PATH = (
    ROOT_DIR
    / "contracts"
    / "examples"
    / "observation.example.json"
)

MODALITIES = (
    "text",
    "image",
    "behavior"
)

EVIDENCE_MODALITY_MAP = {
    "text": "text",
    "screenshot": "image",
    "visual_image": "image",
    "behavior": "behavior"
}


def load_json(path):

    with Path(path).open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        return json.load(file)


def parse_datetime(value):

    timestamp = datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )

    if timestamp.utcoffset() is None:

        raise ValueError(
            "Timestamp must be timezone-aware."
        )

    return timestamp


def validate_schema(observation, schema=None):

    if schema is None:

        schema = load_json(SCHEMA_PATH)

    Draft202012Validator.check_schema(schema)

    validator = Draft202012Validator(
        schema,
        format_checker=FormatChecker()
    )

    errors = []

    for error in validator.iter_errors(
        observation
    ):

        location = ".".join(
            str(part)
            for part in error.absolute_path
        )

        errors.append(
            f"{location or 'observation'}: "
            f"{error.message}"
        )

    return errors


def validate_observation(observation, schema=None):

    errors = validate_schema(
        observation,
        schema
    )

    if errors:

        return errors

    try:

        start = parse_datetime(
            observation["window_start"]
        )

        end = parse_datetime(
            observation["window_end"]
        )

        cutoff = parse_datetime(
            observation["prediction_cutoff"]
        )

        if not start < end <= cutoff:

            errors.append(
                "Invalid observation chronology."
            )

    except ValueError as error:

        return [str(error)]

    evidence_ids = []

    source_keys = []

    modality_counts = Counter()

    evidence_origins = set()

    for evidence in observation["evidence"]:

        evidence_id = evidence["evidence_id"]

        evidence_ids.append(evidence_id)

        evidence_origins.add(
            evidence["data_origin"]
        )

        source_keys.append(
            (
                evidence["source_component"],
                evidence["source_dataset"],
                evidence["source_record_id"]
            )
        )

        modality = evidence["modality"]

        modality_counts[modality] += 1

        if (
            evidence["participant_id"]
            != observation["participant_id"]
        ):

            errors.append(
                f"{evidence_id}: Participant mismatch."
            )

        expected_modality = EVIDENCE_MODALITY_MAP[
            evidence["evidence_type"]
        ]

        if modality != expected_modality:

            errors.append(
                f"{evidence_id}: Evidence modality mismatch."
            )

        evidence_type = evidence["evidence_type"]

        language = evidence["language"]

        if evidence_type == "text" and language is None:

            errors.append(
                f"{evidence_id}: Text language is required."
            )

        if evidence_type == "behavior" and language is not None:

            errors.append(
                f"{evidence_id}: Behavior language must be null."
            )

        try:

            event_start = parse_datetime(
                evidence["event_start"]
            )

            event_end = parse_datetime(
                evidence["event_end"]
            )

            available_at = parse_datetime(
                evidence["available_at"]
            )

            if event_start > event_end:

                errors.append(
                    f"{evidence_id}: Invalid evidence interval."
                )

            if not (
                start <= event_start
                < end
                and event_end <= end
            ):

                errors.append(
                    f"{evidence_id}: Evidence outside "
                    "observation window."
                )

            if available_at < event_end:

                errors.append(
                    f"{evidence_id}: Evidence available "
                    "before event completion."
                )

            if available_at > cutoff:

                errors.append(
                    f"{evidence_id}: Evidence available "
                    "after prediction cutoff."
                )

        except ValueError as error:

            errors.append(
                f"{evidence_id}: {error}"
            )

    if len(evidence_ids) != len(set(evidence_ids)):

        errors.append(
            "Duplicate evidence identifiers."
        )

    if len(source_keys) != len(set(source_keys)):

        errors.append(
            "Duplicate evidence source references."
        )

    for modality in MODALITIES:

        status = observation["modality_status"][
            modality
        ]

        count = modality_counts[modality]

        if status == "available" and count == 0:

            errors.append(
                f"{modality}: Available modality "
                "has no evidence."
            )

        if status != "available" and count > 0:

            errors.append(
                f"{modality}: Non-available modality "
                "contains evidence."
            )

    origin = observation["data_origin"]

    if evidence_origins:

        if evidence_origins == {"synthetic"}:

            expected_origin = "synthetic"

        elif evidence_origins == {"external"}:

            expected_origin = "external"

        else:

            expected_origin = "mixed"

        if origin != expected_origin:

            errors.append(
                "Observation and evidence origin mismatch."
            )

    return errors


def main():

    print("=" * 60)
    print("C4 - OBSERVATION CONTRACT VALIDATION")
    print("=" * 60)

    try:

        observation = load_json(EXAMPLE_PATH)

        errors = validate_observation(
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

    counts = Counter(
        evidence["modality"]
        for evidence in observation["evidence"]
    )

    print("\nVALIDATION PASSED")

    print(
        "Contract version:",
        observation["contract_version"]
    )

    print(
        "Observation ID:",
        observation["observation_id"]
    )

    print(
        "Evidence records:",
        len(observation["evidence"])
    )

    print("\nModality summary:")

    for modality in MODALITIES:

        status = observation["modality_status"][
            modality
        ]

        print(
            f"  {modality}: "
            f"{status} ({counts[modality]} records)"
        )

    print(
        "\nData origin:",
        observation["data_origin"]
    )

    print("Clinical assessment: false")

    print("Temporal validation: PASSED")

    print("Provenance consistency: PASSED")

    return 0


if __name__ == "__main__":

    sys.exit(main())
