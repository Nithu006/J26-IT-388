import json
import unicodedata

from collections import Counter

from jsonschema import Draft202012Validator

from validate_registry import (
    ROOT_DIR,
    DATA_DIR,
    SCHEMA_DIR,
    load_csv,
    load_schema,
    main as validate_registry
)


# ---------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------

TEXT_DATASET_PATH = DATA_DIR / "multilingual_text.jsonl"

TEXT_SCHEMA_PATH = (
    SCHEMA_DIR / "multilingual_text.schema.json"
)

TAXONOMY_PATH = (
    ROOT_DIR / "data" / "metadata"
    / "label_taxonomy.json"
)

LABEL_CATEGORIES = [
    "emotional_signals",
    "behavioral_references",
    "contextual_factors"
]


# ---------------------------------------------------------
# JSONL loading
# ---------------------------------------------------------

def load_jsonl(file_path):

    records = []

    with open(file_path, "r", encoding="utf-8-sig") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {error}"
                ) from error

            records.append(record)

    return records


# ---------------------------------------------------------
# Multilingual text normalization
# ---------------------------------------------------------

def normalize_text(text):

    # Preserve language-specific Unicode characters.
    normalized = unicodedata.normalize("NFC", text)

    # Remove unnecessary surrounding spaces.
    normalized = normalized.strip()

    return normalized


# ---------------------------------------------------------
# Schema validation
# ---------------------------------------------------------

def validate_text_schema(records, schema):

    errors = []

    Draft202012Validator.check_schema(schema)

    validator = Draft202012Validator(schema)

    if not records:
        errors.append("Multilingual dataset is empty.")

    for index, record in enumerate(records, start=1):

        for error in validator.iter_errors(record):

            field = ".".join(
                str(item) for item in error.path
            )

            errors.append(
                f"Sample {index}, "
                f"field '{field or 'record'}': "
                f"{error.message}"
            )

    return errors


# ---------------------------------------------------------
# Common registry relationship validation
# ---------------------------------------------------------

def validate_relationships(
    records,
    participants,
    observations
):

    errors = []

    participant_map = {
        item["participant_id"]: item
        for item in participants
    }

    observation_map = {
        item["observation_id"]: item
        for item in observations
    }

    sample_counts = Counter(
        item["sample_id"] for item in records
    )

    observation_counts = Counter(
        item["observation_id"] for item in records
    )

    for sample_id, count in sample_counts.items():

        if count > 1:
            errors.append(
                f"Duplicate sample ID: {sample_id}"
            )

    for observation_id, count in observation_counts.items():

        if count > 1:
            errors.append(
                f"Duplicate text mapping: {observation_id}"
            )

    for record in records:

        sample_id = record["sample_id"]
        participant_id = record["participant_id"]
        observation_id = record["observation_id"]

        if participant_id not in participant_map:

            errors.append(
                f"{sample_id}: Unknown participant "
                f"{participant_id}."
            )

            continue

        if observation_id not in observation_map:

            errors.append(
                f"{sample_id}: Unknown observation "
                f"{observation_id}."
            )

            continue

        observation = observation_map[observation_id]
        participant = participant_map[participant_id]

        if observation["participant_id"] != participant_id:

            errors.append(
                f"{sample_id}: Observation participant mismatch."
            )

        if observation["input_type"] != "text":

            errors.append(
                f"{sample_id}: Observation is not text-based."
            )

        if observation["content_language"] != record["language"]:

            errors.append(
                f"{sample_id}: Content language mismatch."
            )

        if participant["data_origin"] != record["data_origin"]:

            errors.append(
                f"{sample_id}: Participant data origin mismatch."
            )

        if observation["data_origin"] != record["data_origin"]:

            errors.append(
                f"{sample_id}: Observation data origin mismatch."
            )

        if record["data_origin"] != "synthetic":

            errors.append(
                f"{sample_id}: Real data found in synthetic dataset."
            )

        if record["annotation_status"] != "synthetic":

            errors.append(
                f"{sample_id}: Invalid synthetic annotation status."
            )

        if participant["consent_status"] != "granted":

            errors.append(
                f"{sample_id}: Participant consent not granted."
            )

        if participant["participant_status"] != "active":

            errors.append(
                f"{sample_id}: Participant is not active."
            )

    expected_text_observations = {
        item["observation_id"]
        for item in observations
        if item["input_type"] == "text"
    }

    actual_text_observations = {
        item["observation_id"]
        for item in records
    }

    missing_observations = (
        expected_text_observations
        - actual_text_observations
    )

    for observation_id in sorted(missing_observations):

        errors.append(
            f"Missing text sample for {observation_id}."
        )

    return errors


# ---------------------------------------------------------
# Annotation and evidence validation
# ---------------------------------------------------------

def validate_annotations(records, taxonomy):

    errors = []

    for record in records:

        sample_id = record["sample_id"]
        original_text = normalize_text(record["text"])

        if not original_text:

            errors.append(
                f"{sample_id}: Text is empty after normalization."
            )

        if record["taxonomy_version"] != taxonomy["version"]:

            errors.append(
                f"{sample_id}: Taxonomy version mismatch."
            )

        if record["language"] not in taxonomy["supported_languages"]:

            errors.append(
                f"{sample_id}: Unsupported language."
            )

        assigned_labels = set()
        supported_labels = set()

        # Validate assigned annotation labels.

        for category in LABEL_CATEGORIES:

            valid_labels = set(taxonomy[category])

            for label in record[category]:

                assigned_labels.add((category, label))

                if label not in valid_labels:

                    errors.append(
                        f"{sample_id}: Invalid label "
                        f"'{label}' in '{category}'."
                    )

        # Validate supporting evidence.

        for evidence in record["evidence_spans"]:

            category = evidence["category"]
            label = evidence["label"]

            excerpt = normalize_text(
                evidence["excerpt"]
            )

            if label not in record[category]:

                errors.append(
                    f"{sample_id}: Evidence references "
                    f"an unassigned label '{label}'."
                )

            if not excerpt or excerpt not in original_text:

                errors.append(
                    f"{sample_id}: Evidence excerpt "
                    "not found in original text."
                )

            else:

                supported_labels.add(
                    (category, label)
                )

        # Every assigned label must have evidence.

        missing_evidence = (
            assigned_labels - supported_labels
        )

        for category, label in sorted(missing_evidence):

            errors.append(
                f"{sample_id}: Missing evidence "
                f"for '{category}/{label}'."
            )

        if record["evidence_quality"] not in taxonomy["evidence_quality"]:

            errors.append(
                f"{sample_id}: Invalid evidence quality."
            )

        if (
            record["evidence_quality"] == "explicit"
            and not assigned_labels
        ):

            errors.append(
                f"{sample_id}: Explicit indicator evidence "
                "requires at least one annotation."
            )

    return errors


# ---------------------------------------------------------
# Dataset summary
# ---------------------------------------------------------

def print_summary(records):

    languages = Counter(
        item["language"]
        for item in records
    )

    quality_counts = Counter(
        item["evidence_quality"]
        for item in records
    )

    print("\nMULTILINGUAL DATASET SUMMARY")
    print("-" * 45)

    print(f"Total text samples: {len(records)}")

    print("\nLanguage distribution:")

    for language, count in sorted(languages.items()):

        print(f"  {language}: {count}")

    print("\nAnnotation distribution:")

    for category in LABEL_CATEGORIES:

        count = sum(
            len(item[category])
            for item in records
        )

        print(f"  {category}: {count}")

    total_evidence = sum(
        len(item["evidence_spans"])
        for item in records
    )

    print(f"\nTotal evidence spans: {total_evidence}")

    print("\nEvidence quality:")

    for quality, count in sorted(quality_counts.items()):

        print(f"  {quality}: {count}")


# ---------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------

def main():

    print("=" * 45)
    print("C4 - MULTILINGUAL DATASET VALIDATION")
    print("=" * 45)

    try:

        # Validate the shared registry first.

        if validate_registry() != 0:

            print(
                "\nMultilingual validation stopped: "
                "registry validation failed."
            )

            return 1

        participants = load_csv(
            DATA_DIR / "participants.csv"
        )

        observations = load_csv(
            DATA_DIR / "observations.csv"
        )

        records = load_jsonl(TEXT_DATASET_PATH)

        schema = load_schema(TEXT_SCHEMA_PATH)

        taxonomy = load_schema(TAXONOMY_PATH)

    except (OSError, ValueError) as error:

        print(f"\nDATASET LOADING FAILED: {error}")

        return 1

    errors = validate_text_schema(
        records,
        schema
    )

    if not errors:

        errors.extend(
            validate_relationships(
                records,
                participants,
                observations
            )
        )

        errors.extend(
            validate_annotations(
                records,
                taxonomy
            )
        )

    if errors:

        print("\nVALIDATION FAILED")

        for error in errors:

            print(f" - {error}")

        print(f"\nTotal errors: {len(errors)}")

        return 1

    print("\nMULTILINGUAL VALIDATION PASSED")

    print_summary(records)

    return 0


if __name__ == "__main__":

    raise SystemExit(main())