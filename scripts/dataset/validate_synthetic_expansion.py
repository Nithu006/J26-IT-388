
import json

from collections import Counter, defaultdict
from datetime import datetime, timedelta

from jsonschema import (
    Draft202012Validator,
    FormatChecker
)

from generate_synthetic_expansion import (
    ROOT_DIR,
    OUTPUT_DIR,
    load_config,
    build_dataset,
    build_manifest,
    availability_status,
    sha256_bytes,
    print_summary
)

from validate_decision_support import (
    main as validate_previous_datasets
)


SCHEMA_PATH = (
    ROOT_DIR / "data" / "schemas"
    / "synthetic_expansion.schema.json"
)

FILENAMES = [
    "participants.jsonl",
    "temporal_windows.jsonl",
    "split_assignments.jsonl"
]


# =========================================================
# DATA LOADING
# =========================================================

def load_dataset():

    dataset = {}

    for filename in FILENAMES:

        path = OUTPUT_DIR / filename

        dataset[filename] = [
            json.loads(line)
            for line in path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

    return dataset


# =========================================================
# SCHEMA VALIDATION
# =========================================================

def validate_schema(dataset):

    schema = json.loads(
        SCHEMA_PATH.read_text(
            encoding="utf-8"
        )
    )

    Draft202012Validator.check_schema(schema)

    validator = Draft202012Validator(
        schema,
        format_checker=FormatChecker()
    )

    errors = []

    expected_types = {
        "participants.jsonl": "participant",

        "temporal_windows.jsonl":
            "temporal_window",

        "split_assignments.jsonl":
            "split_assignment"
    }

    for filename, records in dataset.items():

        for index, record in enumerate(records, 1):

            for error in validator.iter_errors(record):

                errors.append(
                    f"{filename}:{index}: "
                    f"{error.message}"
                )

            if record.get("record_type") != (
                expected_types[filename]
            ):

                errors.append(
                    f"{filename}:{index}: "
                    "Incorrect record type."
                )

    return errors


# =========================================================
# STRUCTURAL VALIDATION
# =========================================================

def validate_structure(dataset, config):

    errors = []

    participants = dataset["participants.jsonl"]

    windows = dataset["temporal_windows.jsonl"]

    assignments = dataset["split_assignments.jsonl"]

    expected_count = config["participant_count"]

    expected_windows = (
        expected_count
        * config["windows_per_participant"]
    )

    if len(participants) != expected_count:

        errors.append(
            "Incorrect participant count."
        )

    if len(windows) != expected_windows:

        errors.append(
            "Incorrect temporal window count."
        )

    if len(assignments) != expected_count:

        errors.append(
            "Incorrect split assignment count."
        )

    for records, key in [
        (participants, "participant_id"),
        (windows, "window_id"),
        (assignments, "participant_id")
    ]:

        counts = Counter(
            record[key] for record in records
        )

        for identifier, count in counts.items():

            if count != 1:

                errors.append(
                    f"Duplicate identifier: {identifier}"
                )

    participant_ids = {
        row["participant_id"]
        for row in participants
    }

    assignment_ids = {
        row["participant_id"]
        for row in assignments
    }

    if participant_ids != assignment_ids:

        errors.append(
            "Split assignment coverage mismatch."
        )

    expected_language_count = (
        expected_count // len(config["languages"])
    )

    language_counts = Counter(
        row["language"] for row in participants
    )

    for language in config["languages"]:

        if language_counts[language] != (
            expected_language_count
        ):

            errors.append(
                f"Language imbalance: {language}"
            )

    expected_scenario_count = (
        expected_count // len(config["scenarios"])
    )

    scenario_counts = Counter(
        row["scenario_name"]
        for row in participants
    )

    for scenario in config["scenarios"]:

        if scenario_counts[scenario] != (
            expected_scenario_count
        ):

            errors.append(
                f"Scenario imbalance: {scenario}"
            )

    return errors


# =========================================================
# SPLIT VALIDATION
# =========================================================

def validate_splits(dataset, config):

    errors = []

    participants = dataset["participants.jsonl"]

    assignments = dataset["split_assignments.jsonl"]

    windows = dataset["temporal_windows.jsonl"]

    assignment_index = {
        row["participant_id"]: row["split"]
        for row in assignments
    }

    observed_splits = defaultdict(set)

    for row in participants + windows:

        identifier = row["participant_id"]

        observed_splits[identifier].add(
            row["split"]
        )

        if assignment_index.get(identifier) != row["split"]:

            errors.append(
                f"{identifier}: Split assignment mismatch."
            )

    for identifier, splits in observed_splits.items():

        if len(splits) > 1:

            errors.append(
                f"{identifier}: Cross-split leakage."
            )

    count = config["participant_count"]

    train_count = int(count * 0.7)

    validation_count = int(count * 0.15)

    expected = {
        "train": train_count,

        "validation": validation_count,

        "test":
            count - train_count - validation_count
    }

    actual = Counter(
        row["split"]
        for row in participants
    )

    if dict(actual) != expected:

        errors.append(
            "Participant split count mismatch."
        )

    return errors


# =========================================================
# TEMPORAL AND SEMANTIC VALIDATION
# =========================================================

def validate_windows(dataset, config):

    errors = []

    participants = {
        row["participant_id"]: row
        for row in dataset["participants.jsonl"]
    }

    histories = defaultdict(list)

    for row in dataset["temporal_windows.jsonl"]:

        identifier = row["window_id"]

        participant = participants.get(
            row["participant_id"]
        )

        if participant is None:

            errors.append(
                f"{identifier}: Unknown participant."
            )

            continue

        for field in [
            "language",
            "scenario_name",
            "split"
        ]:

            if row[field] != participant[field]:

                errors.append(
                    f"{identifier}: {field} mismatch."
                )

        count = sum(
            row["simulated_modality_mask"].values()
        )

        if count != row["available_modality_count"]:

            errors.append(
                f"{identifier}: Modality count mismatch."
            )

        if row["availability_status"] != (
            availability_status(count)
        ):

            errors.append(
                f"{identifier}: Availability mismatch."
            )

        generated = (
            row["simulation_status"] == "generated"
        )

        if generated != (count > 0):

            errors.append(
                f"{identifier}: Simulation status mismatch."
            )

        if generated != (
            row["simulated_score"] is not None
        ):

            errors.append(
                f"{identifier}: Score availability mismatch."
            )

        histories[row["participant_id"]].append(row)

    duration = timedelta(
        days=config["window_duration_days"]
    )

    for participant_id in participants:

        history = sorted(
            histories[participant_id],
            key=lambda row: row["sequence_index"]
        )

        expected_length = config[
            "windows_per_participant"
        ]

        if len(history) != expected_length:

            errors.append(
                f"{participant_id}: Incorrect history length."
            )

        previous_id = None

        previous_score = None

        previous_end = None

        for index, row in enumerate(history, 1):

            identifier = row["window_id"]

            if row["sequence_index"] != index:

                errors.append(
                    f"{identifier}: Invalid sequence."
                )

            start = datetime.fromisoformat(
                row["window_start"]
            )

            end = datetime.fromisoformat(
                row["window_end"]
            )

            if end - start != duration:

                errors.append(
                    f"{identifier}: Invalid window duration."
                )

            if previous_end is not None:

                if start != previous_end:

                    errors.append(
                        f"{identifier}: Temporal gap or overlap."
                    )

            if row["previous_valid_window_id"] != previous_id:

                errors.append(
                    f"{identifier}: Invalid previous window."
                )

            score = row["simulated_score"]

            expected_change = None

            if (
                score is not None
                and previous_score is not None
            ):

                expected_change = round(
                    score - previous_score,
                    6
                )

            if row["score_change"] != expected_change:

                errors.append(
                    f"{identifier}: Incorrect score change."
                )

            if score is not None:

                previous_id = identifier

                previous_score = score

            previous_end = end

    return errors


# =========================================================
# REPRODUCIBILITY VALIDATION
# =========================================================

def validate_reproducibility(dataset, config):

    expected = build_dataset(config)

    errors = []

    for filename in FILENAMES:

        if dataset[filename] != expected[filename]:

            errors.append(
                f"{filename}: Deterministic regeneration mismatch."
            )

    return errors


# =========================================================
# MANIFEST VALIDATION
# =========================================================

def validate_manifest(dataset, config):

    errors = []

    manifest = json.loads(
        (OUTPUT_DIR / "generation_manifest.json")
        .read_text(encoding="utf-8")
    )

    expected = build_manifest(
        config,
        dataset
    )

    if manifest != expected:

        errors.append(
            "Generation manifest mismatch."
        )

    for filename in FILENAMES:

        actual_hash = sha256_bytes(
            (OUTPUT_DIR / filename).read_bytes()
        )

        recorded_hash = manifest.get(
            "files", {}
        ).get(
            filename, {}
        ).get("sha256")

        if actual_hash != recorded_hash:

            errors.append(
                f"{filename}: SHA-256 integrity failure."
            )

    return errors


# =========================================================
# MAIN VALIDATION
# =========================================================

def main():

    print("=" * 60)

    print("C4 - SYNTHETIC EXPANSION VALIDATION")

    print("=" * 60)

    if validate_previous_datasets() != 0:

        print(
            "Previous dataset validation failed."
        )

        return 1

    try:

        config = load_config()

        dataset = load_dataset()

        errors = validate_schema(dataset)

        if not errors:

            errors.extend(
                validate_structure(dataset, config)
            )

            errors.extend(
                validate_splits(dataset, config)
            )

            errors.extend(
                validate_windows(dataset, config)
            )

            errors.extend(
                validate_reproducibility(dataset, config)
            )

            errors.extend(
                validate_manifest(dataset, config)
            )

    except (
        ValueError,
        TypeError,
        KeyError,
        OSError
    ) as error:

        errors = [str(error)]

    if errors:

        print(
            "\nSYNTHETIC EXPANSION VALIDATION FAILED"
        )

        for error in errors:

            print(f" - {error}")

        print(f"\nTotal errors: {len(errors)}")

        return 1

    print(
        "\nSYNTHETIC EXPANSION VALIDATION PASSED"
    )

    print_summary(dataset)

    print("\nParticipant-level leakage: none detected")

    print("Deterministic regeneration: passed")

    print("Manifest integrity: passed")

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
