import json

from collections import Counter
from pathlib import Path

from jsonschema import (
    Draft202012Validator,
    FormatChecker
)

from validate_behavior import main as validate_behavior

from generate_multimodal_fusion import (
    load_sources,
    load_jsonl,
    parse_datetime,
    build_dataset,
    print_summary
)


# =========================================================
# CONFIGURATION
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "synthetic"

SCHEMA_DIR = ROOT_DIR / "data" / "schemas"

DATASET_PATH = DATA_DIR / "multimodal_fusion.jsonl"

SCHEMA_PATH = (
    SCHEMA_DIR / "multimodal_fusion.schema.json"
)

MODALITY_NAMES = [
    "text",
    "image",
    "behavior"
]


# =========================================================
# SCHEMA VALIDATION
# =========================================================

def validate_schema(records):

    with open(
        SCHEMA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        schema = json.load(file)

    Draft202012Validator.check_schema(schema)

    validator = Draft202012Validator(
        schema,
        format_checker=FormatChecker()
    )

    errors = []

    if not records:

        errors.append(
            "Fusion dataset is empty."
        )

    for index, record in enumerate(records, 1):

        for error in validator.iter_errors(record):

            field = ".".join(
                str(item)
                for item in error.absolute_path
            )

            errors.append(
                f"Record {index}, {field}: "
                f"{error.message}"
            )

    return errors


# =========================================================
# BUILD VALIDATION INDEXES
# =========================================================

def build_validation_indexes(sources):

    return {
        "participants": {
            record["participant_id"]: record
            for record in sources["participants"]
        },

        "observations": {
            record["observation_id"]: record
            for record in sources["observations"]
        },

        "text_observation_ids": {
            record["observation_id"]
            for record in sources["text_records"]
        },

        "images": {
            record["image_id"]: record
            for record in sources["image_records"]
        },

        "behavior": {
            record["window_id"]: record
            for record in sources["behavior_records"]
        }
    }


# =========================================================
# DATASET STRUCTURE VALIDATION
# =========================================================

def validate_structure(records, indexes):

    errors = []

    fusion_ids = Counter(
        record["fusion_id"]
        for record in records
    )

    window_ids = Counter(
        record["window_id"]
        for record in records
    )

    for fusion_id, count in fusion_ids.items():

        if count > 1:

            errors.append(
                f"Duplicate fusion ID: {fusion_id}"
            )

    for window_id, count in window_ids.items():

        if count > 1:

            errors.append(
                f"Duplicate fusion window: {window_id}"
            )

    expected_windows = set(
        indexes["behavior"]
    )

    actual_windows = set(window_ids)

    missing_windows = (
        expected_windows - actual_windows
    )

    unexpected_windows = (
        actual_windows - expected_windows
    )

    for window_id in sorted(missing_windows):

        errors.append(
            f"Missing fusion window: {window_id}"
        )

    for window_id in sorted(unexpected_windows):

        errors.append(
            f"Unexpected fusion window: {window_id}"
        )

    return errors


# =========================================================
# PARTICIPANT AND WINDOW VALIDATION
# =========================================================

def validate_identity(record, indexes):

    errors = []

    fusion_id = record["fusion_id"]

    participant_id = record["participant_id"]

    participant = indexes["participants"].get(
        participant_id
    )

    if participant is None:

        errors.append(
            f"{fusion_id}: Participant "
            f"'{participant_id}' does not exist."
        )

    else:

        if participant["consent_status"] != "granted":

            errors.append(
                f"{fusion_id}: Participant consent unavailable."
            )

        if participant["participant_status"] != "active":

            errors.append(
                f"{fusion_id}: Participant is not active."
            )

        if participant["data_origin"] != record["data_origin"]:

            errors.append(
                f"{fusion_id}: Participant origin mismatch."
            )

    if record["data_origin"] != "synthetic":

        errors.append(
            f"{fusion_id}: Only synthetic data allowed."
        )

    window_id = record["window_id"]

    behavior = indexes["behavior"].get(window_id)

    if behavior is None:

        errors.append(
            f"{fusion_id}: Behavioral window "
            f"'{window_id}' does not exist."
        )

        return errors

    if behavior["participant_id"] != participant_id:

        errors.append(
            f"{fusion_id}: Window participant mismatch."
        )

    if behavior["data_origin"] != record["data_origin"]:

        errors.append(
            f"{fusion_id}: Behavioral origin mismatch."
        )

    for field in ["window_start", "window_end"]:

        if record[field] != behavior[field]:

            errors.append(
                f"{fusion_id}: {field} mismatch."
            )

    expected_fusion_id = "FUS" + window_id[3:]

    if fusion_id != expected_fusion_id:

        errors.append(
            f"{fusion_id}: Invalid fusion ID mapping."
        )

    start = parse_datetime(record["window_start"])

    end = parse_datetime(record["window_end"])

    cutoff = parse_datetime(
        record["prediction_cutoff"]
    )

    if start >= end:

        errors.append(
            f"{fusion_id}: Invalid temporal window."
        )

    if cutoff != end:

        errors.append(
            f"{fusion_id}: Prediction cutoff "
            "must equal window end."
        )

    return errors


# =========================================================
# OBSERVATION VALIDATION
# =========================================================

def validate_observation_reference(
    record,
    observation_id,
    indexes,
    allowed_types
):

    errors = []

    fusion_id = record["fusion_id"]

    observation = indexes["observations"].get(
        observation_id
    )

    if observation is None:

        return [
            f"{fusion_id}: Observation "
            f"'{observation_id}' does not exist."
        ]

    if observation["participant_id"] != record[
        "participant_id"
    ]:

        errors.append(
            f"{fusion_id}: Observation participant mismatch."
        )

    if observation["input_type"] not in allowed_types:

        errors.append(
            f"{fusion_id}: Invalid observation input type."
        )

    if observation["data_origin"] != record["data_origin"]:

        errors.append(
            f"{fusion_id}: Observation origin mismatch."
        )

    if observation["privacy_status"] != "synthetic":

        errors.append(
            f"{fusion_id}: Invalid observation privacy status."
        )

    if observation["processing_status"] in (
        "failed",
        "excluded"
    ):

        errors.append(
            f"{fusion_id}: Ineligible observation status."
        )

    start = parse_datetime(record["window_start"])

    end = parse_datetime(record["window_end"])

    cutoff = parse_datetime(
        record["prediction_cutoff"]
    )

    content_time = parse_datetime(
        observation["content_created_at"]
    )

    submitted_at = parse_datetime(
        observation["submitted_at"]
    )

    if content_time is None:

        errors.append(
            f"{fusion_id}: Unknown content timestamp "
            f"for {observation_id}."
        )

    elif not start <= content_time < end:

        errors.append(
            f"{fusion_id}: Observation "
            f"{observation_id} outside window."
        )

    if submitted_at > cutoff:

        errors.append(
            f"{fusion_id}: Future submission leakage "
            f"detected for {observation_id}."
        )

    return errors


# =========================================================
# TEXT MODALITY VALIDATION
# =========================================================

def validate_text_modality(record, indexes):

    errors = []

    fusion_id = record["fusion_id"]

    text = record["modalities"]["text"]

    observation_ids = text["observation_ids"]

    for observation_id in observation_ids:

        errors.extend(
            validate_observation_reference(
                record,
                observation_id,
                indexes,
                ["text"]
            )
        )

        if observation_id not in indexes[
            "text_observation_ids"
        ]:

            errors.append(
                f"{fusion_id}: Missing DS02 text record "
                f"for {observation_id}."
            )

    if text["available"] != bool(observation_ids):

        errors.append(
            f"{fusion_id}: Text availability mismatch."
        )

    if text["available"] != (text["sample_count"] > 0):

        errors.append(
            f"{fusion_id}: Text sample count mismatch."
        )

    expected_languages = sorted({
        indexes["observations"][obs_id][
            "content_language"
        ]
        for obs_id in observation_ids
        if obs_id in indexes["observations"]
    })

    if sorted(text["languages"]) != expected_languages:

        errors.append(
            f"{fusion_id}: Text language mismatch."
        )

    return errors


# =========================================================
# IMAGE MODALITY VALIDATION
# =========================================================

def validate_image_modality(record, indexes):

    errors = []

    fusion_id = record["fusion_id"]

    image = record["modalities"]["image"]

    image_ids = image["image_ids"]

    linked_observations = set()

    screenshot_count = 0

    visual_count = 0

    for image_id in image_ids:

        source = indexes["images"].get(image_id)

        if source is None:

            errors.append(
                f"{fusion_id}: Image "
                f"'{image_id}' does not exist."
            )

            continue

        if source["participant_id"] != record[
            "participant_id"
        ]:

            errors.append(
                f"{fusion_id}: Image participant mismatch."
            )

        if source["data_origin"] != record["data_origin"]:

            errors.append(
                f"{fusion_id}: Image origin mismatch."
            )

        observation_id = source["observation_id"]

        linked_observations.add(observation_id)

        errors.extend(
            validate_observation_reference(
                record,
                observation_id,
                indexes,
                ["screenshot", "image"]
            )
        )

        if source["image_type"] == "screenshot":

            screenshot_count += 1

        elif source["image_type"] == "visual":

            visual_count += 1

    if set(image["observation_ids"]) != linked_observations:

        errors.append(
            f"{fusion_id}: Image observation mismatch."
        )

    if image["sample_count"] != len(image_ids):

        errors.append(
            f"{fusion_id}: Incorrect image sample count."
        )

    if image["screenshot_count"] != screenshot_count:

        errors.append(
            f"{fusion_id}: Incorrect screenshot count."
        )

    if image["visual_count"] != visual_count:

        errors.append(
            f"{fusion_id}: Incorrect visual image count."
        )

    if image["available"] != bool(image_ids):

        errors.append(
            f"{fusion_id}: Image availability mismatch."
        )

    return errors


# =========================================================
# BEHAVIORAL MODALITY VALIDATION
# =========================================================

def validate_behavior_modality(record, indexes):

    errors = []

    fusion_id = record["fusion_id"]

    behavior = record["modalities"]["behavior"]

    window_id = behavior["behavior_window_id"]

    if window_id != record["window_id"]:

        errors.append(
            f"{fusion_id}: Behavioral reference mismatch."
        )

    source = indexes["behavior"].get(window_id)

    if source is None:

        errors.append(
            f"{fusion_id}: Missing behavioral record."
        )

        return errors

    if source["participant_id"] != record["participant_id"]:

        errors.append(
            f"{fusion_id}: Behavioral participant mismatch."
        )

    quality = source["data_quality"]

    expected_available = (
        quality["covered_days"] > 0
        and any(
            value is not None
            for value in source["features"].values()
        )
    )

    if behavior["available"] != expected_available:

        errors.append(
            f"{fusion_id}: Behavioral availability mismatch."
        )

    for field in [
        "coverage_ratio",
        "coverage_status",
        "aggregation_origin"
    ]:

        if behavior[field] != quality[field]:

            errors.append(
                f"{fusion_id}: Behavioral {field} mismatch."
            )

    if behavior["feature_version"] != source[
        "feature_version"
    ]:

        errors.append(
            f"{fusion_id}: Behavioral version mismatch."
        )

    return errors


# =========================================================
# MODALITY MASK AND QUALITY VALIDATION
# =========================================================

def validate_quality(record):

    errors = []

    fusion_id = record["fusion_id"]

    modalities = record["modalities"]

    mask = record["modality_mask"]

    quality = record["data_quality"]

    for name in MODALITY_NAMES:

        expected = int(
            modalities[name]["available"]
        )

        if mask[name] != expected:

            errors.append(
                f"{fusion_id}: Modality mask mismatch "
                f"for {name}."
            )

    available_count = sum(
        mask.values()
    )

    if quality["available_modality_count"] != available_count:

        errors.append(
            f"{fusion_id}: Incorrect available modality count."
        )

    expected_missing = {
        name
        for name in MODALITY_NAMES
        if mask[name] == 0
    }

    if set(quality["missing_modalities"]) != expected_missing:

        errors.append(
            f"{fusion_id}: Missing modality list mismatch."
        )

    if available_count == 3:

        expected_status = "complete"

    elif available_count == 0:

        expected_status = "unavailable"

    else:

        expected_status = "partial"

    if quality["availability_status"] != expected_status:

        errors.append(
            f"{fusion_id}: Availability status mismatch."
        )

    behavior = modalities["behavior"]

    expected_partial = (
        behavior["coverage_status"] == "partial"
    )

    if quality["has_partial_behavior_coverage"] != expected_partial:

        errors.append(
            f"{fusion_id}: Partial coverage flag mismatch."
        )

    expected_simulated = (
        behavior["aggregation_origin"]
        == "simulated_aggregate"
    )

    if quality["has_simulated_behavior"] != expected_simulated:

        errors.append(
            f"{fusion_id}: Simulated behavior flag mismatch."
        )

    return errors


# =========================================================
# UNKNOWN-TIME EVIDENCE VALIDATION
# =========================================================

def validate_unknown_time_evidence(record, indexes):

    errors = []

    fusion_id = record["fusion_id"]

    unknown_ids = record["data_quality"][
        "unknown_time_observation_ids"
    ]

    included_ids = set(
        record["modalities"]["text"]["observation_ids"]
    )

    included_ids.update(
        record["modalities"]["image"]["observation_ids"]
    )

    start = parse_datetime(record["window_start"])

    end = parse_datetime(record["window_end"])

    for observation_id in unknown_ids:

        observation = indexes["observations"].get(
            observation_id
        )

        if observation is None:

            errors.append(
                f"{fusion_id}: Unknown-time reference "
                "does not exist."
            )

            continue

        if observation["participant_id"] != record[
            "participant_id"
        ]:

            errors.append(
                f"{fusion_id}: Unknown-time participant mismatch."
            )

        if observation["content_created_at"]:

            errors.append(
                f"{fusion_id}: Known timestamp incorrectly "
                "marked as unknown."
            )

        submitted_at = parse_datetime(
            observation["submitted_at"]
        )

        if not start <= submitted_at < end:

            errors.append(
                f"{fusion_id}: Unknown-time audit window mismatch."
            )

        if observation_id in included_ids:

            errors.append(
                f"{fusion_id}: Unknown-time observation "
                "incorrectly included as evidence."
            )

    return errors


# =========================================================
# SOURCE CONSISTENCY VALIDATION
# =========================================================

def validate_source_consistency(records, sources):

    errors = []

    expected_records = build_dataset(sources)

    expected_by_id = {
        record["fusion_id"]: record
        for record in expected_records
    }

    for record in records:

        fusion_id = record["fusion_id"]

        expected = expected_by_id.get(fusion_id)

        if expected is None:

            errors.append(
                f"{fusion_id}: Unexpected fusion record."
            )

            continue

        for field in expected:

            if record.get(field) != expected[field]:

                errors.append(
                    f"{fusion_id}: Source consistency "
                    f"mismatch in '{field}'."
                )

    return errors


# =========================================================
# MAIN VALIDATION PIPELINE
# =========================================================

def main():

    print("=" * 50)
    print("C4 - MULTIMODAL FUSION VALIDATION")
    print("=" * 50)

    previous_result = validate_behavior()

    if previous_result not in (0, None):

        print(
            "\nPrevious dataset validation failed."
        )

        return 1

    sources = load_sources()

    indexes = build_validation_indexes(sources)

    records = load_jsonl(DATASET_PATH)

    errors = validate_schema(records)

    if not errors:

        try:

            errors.extend(
                validate_structure(
                    records,
                    indexes
                )
            )

            for record in records:

                errors.extend(
                    validate_identity(
                        record,
                        indexes
                    )
                )

                errors.extend(
                    validate_text_modality(
                        record,
                        indexes
                    )
                )

                errors.extend(
                    validate_image_modality(
                        record,
                        indexes
                    )
                )

                errors.extend(
                    validate_behavior_modality(
                        record,
                        indexes
                    )
                )

                errors.extend(
                    validate_quality(record)
                )

                errors.extend(
                    validate_unknown_time_evidence(
                        record,
                        indexes
                    )
                )

            errors.extend(
                validate_source_consistency(
                    records,
                    sources
                )
            )

        except (ValueError, TypeError) as error:

            errors.append(
                f"Invalid dataset value: {error}"
            )

    if errors:

        print("\nFUSION VALIDATION FAILED")

        for error in errors:

            print(f" - {error}")

        print(
            f"\nTotal errors: {len(errors)}"
        )

        return 1

    print("\nFUSION VALIDATION PASSED")

    print("\nMULTIMODAL FUSION DATASET SUMMARY")

    print("-" * 50)

    print_summary(records)

    print(
        "\nContract version: fusion-v0.1.0"
    )

    print(
        "Data origin: synthetic"
    )

    print(
        "Clinical assessment: false"
    )

    return 0


if __name__ == "__main__":

    raise SystemExit(main())