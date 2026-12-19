import csv
import json

from collections import Counter
from datetime import datetime
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "synthetic"
SCHEMA_DIR = ROOT_DIR / "data" / "schemas"


# ---------------------------------------------------------
# File loading
# ---------------------------------------------------------

def load_csv(file_path):
    with open(file_path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        records = []

        for row in reader:
            normalized_row = {
                key: value.strip() if value and value.strip() else None
                for key, value in row.items()
            }

            records.append(normalized_row)

        return records


def load_schema(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def parse_datetime(value):
    return datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )


# ---------------------------------------------------------
# JSON schema validation
# ---------------------------------------------------------

def validate_schema(records, schema, dataset_name):
    errors = []

    Draft202012Validator.check_schema(schema)

    validator = Draft202012Validator(
        schema,
        format_checker=FormatChecker()
    )

    if not records:
        errors.append(
            f"{dataset_name}: Dataset is empty."
        )

    for row_number, record in enumerate(records, start=2):

        for error in validator.iter_errors(record):

            field = ".".join(
                str(item) for item in error.path
            )

            errors.append(
                f"{dataset_name}, row {row_number}, "
                f"field '{field or 'record'}': {error.message}"
            )

    return errors


# ---------------------------------------------------------
# Unique ID validation
# ---------------------------------------------------------

def validate_unique_ids(records, id_field, dataset_name):
    errors = []

    identifiers = [
        record[id_field] for record in records
    ]

    counts = Counter(identifiers)

    for identifier, count in counts.items():
        if count > 1:
            errors.append(
                f"{dataset_name}: Duplicate "
                f"{id_field} '{identifier}'."
            )

    return errors


# ---------------------------------------------------------
# Participant validation
# ---------------------------------------------------------

def validate_participants(participants):
    errors = []

    for participant in participants:

        participant_id = participant["participant_id"]
        consent = participant["consent_status"]
        status = participant["participant_status"]

        if participant["data_origin"] != "synthetic":
            errors.append(
                f"{participant_id}: Non-synthetic record "
                "found in synthetic dataset."
            )

        if status == "active" and consent != "granted":
            errors.append(
                f"{participant_id}: Active participant "
                "does not have granted consent."
            )

        if consent == "withdrawn" and status != "withdrawn":
            errors.append(
                f"{participant_id}: Withdrawn consent "
                "requires withdrawn participant status."
            )

        if status == "withdrawn" and consent != "withdrawn":
            errors.append(
                f"{participant_id}: Withdrawn participant "
                "has inconsistent consent status."
            )

        if participant["consent_recorded_at"]:

            consent_time = parse_datetime(
                participant["consent_recorded_at"]
            )

            enrollment_time = parse_datetime(
                participant["enrolled_at"]
            )

            if consent == "granted" and consent_time > enrollment_time:
                errors.append(
                    f"{participant_id}: Consent was recorded "
                    "after enrollment."
                )

    return errors


# ---------------------------------------------------------
# Observation validation
# ---------------------------------------------------------

def validate_observations(observations, participants):
    errors = []

    participant_map = {
        participant["participant_id"]: participant
        for participant in participants
    }

    for observation in observations:

        observation_id = observation["observation_id"]
        participant_id = observation["participant_id"]

        if observation["data_origin"] != "synthetic":
            errors.append(
                f"{observation_id}: Non-synthetic record "
                "found in synthetic dataset."
            )

        if observation["privacy_status"] != "synthetic":
            errors.append(
                f"{observation_id}: Incorrect privacy status "
                "for synthetic data."
            )

        # Foreign key validation
        if participant_id not in participant_map:
            errors.append(
                f"{observation_id}: Participant "
                f"'{participant_id}' does not exist."
            )
            continue

        participant = participant_map[participant_id]

        # Data origin consistency
        if observation["data_origin"] != participant["data_origin"]:
            errors.append(
                f"{observation_id}: Participant and observation "
                "data origins do not match."
            )

        # Consent eligibility
        if participant["consent_status"] != "granted":
            errors.append(
                f"{observation_id}: Participant does not "
                "have granted consent."
            )

        if participant["participant_status"] != "active":
            errors.append(
                f"{observation_id}: Participant is not active."
            )

        submitted_at = parse_datetime(
            observation["submitted_at"]
        )

        enrolled_at = parse_datetime(
            participant["enrolled_at"]
        )

        if submitted_at < enrolled_at:
            errors.append(
                f"{observation_id}: Observation was submitted "
                "before participant enrollment."
            )

        # Original content time validation
        if observation["content_created_at"]:

            created_at = parse_datetime(
                observation["content_created_at"]
            )

            if created_at > submitted_at:
                errors.append(
                    f"{observation_id}: Content creation time "
                    "is later than submission time."
                )

    return errors


# ---------------------------------------------------------
# Dataset summary
# ---------------------------------------------------------

def print_summary(participants, observations):

    language_counts = Counter(
        participant["preferred_language"]
        for participant in participants
    )

    input_type_counts = Counter(
        observation["input_type"]
        for observation in observations
    )

    participant_observation_counts = Counter(
        observation["participant_id"]
        for observation in observations
    )

    unknown_time_count = sum(
        observation["content_time_status"] == "unknown"
        for observation in observations
    )

    print("\nDATASET SUMMARY")
    print("-" * 45)

    print(f"Total participants: {len(participants)}")
    print(f"Total observations: {len(observations)}")

    print("\nParticipant language distribution:")

    for language, count in sorted(language_counts.items()):
        print(f"  {language}: {count}")

    print("\nObservation input types:")

    for input_type, count in sorted(input_type_counts.items()):
        print(f"  {input_type}: {count}")

    print("\nObservations per participant:")

    for participant_id, count in sorted(
        participant_observation_counts.items()
    ):
        print(f"  {participant_id}: {count}")

    print(
        "\nObservations with unknown content time: "
        f"{unknown_time_count}"
    )


# ---------------------------------------------------------
# Main validation pipeline
# ---------------------------------------------------------

def main():

    print("=" * 45)
    print("COMPONENT 4 - DATASET VALIDATION")
    print("=" * 45)

    participants = load_csv(
        DATA_DIR / "participants.csv"
    )

    observations = load_csv(
        DATA_DIR / "observations.csv"
    )

    participant_schema = load_schema(
        SCHEMA_DIR / "participants.schema.json"
    )

    observation_schema = load_schema(
        SCHEMA_DIR / "observations.schema.json"
    )

    errors = []

    # Stage 1: Schema validation
    errors.extend(
        validate_schema(
            participants,
            participant_schema,
            "Participants"
        )
    )

    errors.extend(
        validate_schema(
            observations,
            observation_schema,
            "Observations"
        )
    )

    # Run semantic checks only if schemas are valid
    if not errors:

        errors.extend(
            validate_unique_ids(
                participants,
                "participant_id",
                "Participants"
            )
        )

        errors.extend(
            validate_unique_ids(
                observations,
                "observation_id",
                "Observations"
            )
        )

        errors.extend(
            validate_participants(participants)
        )

        errors.extend(
            validate_observations(
                observations,
                participants
            )
        )

    if errors:

        print("\nVALIDATION FAILED")

        for error in errors:
            print(f" - {error}")

        print(f"\nTotal errors: {len(errors)}")

        return 1

    print("\nVALIDATION PASSED")
    print("All registry validation checks passed.")

    print_summary(participants, observations)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())