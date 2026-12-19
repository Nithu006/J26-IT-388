import hashlib
import unicodedata

from collections import Counter
from pathlib import Path

from PIL import Image

from jsonschema import Draft202012Validator

from validate_registry import (
    ROOT_DIR,
    DATA_DIR,
    SCHEMA_DIR,
    load_csv,
    load_schema
)

from validate_multilingual import (
    load_jsonl,
    main as validate_multilingual
)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

METADATA_PATH = (
    DATA_DIR / "screenshot_metadata.jsonl"
)

SCHEMA_PATH = (
    SCHEMA_DIR / "screenshot_metadata.schema.json"
)

ALLOWED_SYNTHETIC_VISUAL_LABELS = {
    "tree",
    "sun",
    "park_bench",
    "path"
}


# ---------------------------------------------------------
# Utility functions
# ---------------------------------------------------------

def normalize_text(text):

    normalized = unicodedata.normalize(
        "NFC",
        text
    )

    return " ".join(normalized.split())


def calculate_sha256(file_path):

    return hashlib.sha256(
        file_path.read_bytes()
    ).hexdigest()


def is_valid_bbox(bbox, width, height):

    x_min, y_min, x_max, y_max = bbox

    return (
        0 <= x_min < x_max <= width
        and
        0 <= y_min < y_max <= height
    )


# ---------------------------------------------------------
# Schema validation
# ---------------------------------------------------------

def validate_schema(records, schema):

    errors = []

    Draft202012Validator.check_schema(schema)

    validator = Draft202012Validator(schema)

    if not records:
        errors.append("Image dataset is empty.")

    for index, record in enumerate(records, start=1):

        for error in validator.iter_errors(record):

            field = ".".join(
                str(item) for item in error.path
            )

            errors.append(
                f"Record {index}, "
                f"field '{field or 'record'}': "
                f"{error.message}"
            )

    return errors


# ---------------------------------------------------------
# Relationship validation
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

    image_counts = Counter(
        item["image_id"]
        for item in records
    )

    observation_counts = Counter(
        item["observation_id"]
        for item in records
    )

    path_counts = Counter(
        item["image_path"]
        for item in records
    )

    hash_counts = Counter(
        item["sha256"]
        for item in records
    )

    for image_id, count in image_counts.items():

        if count > 1:
            errors.append(
                f"Duplicate image ID: {image_id}"
            )

    for observation_id, count in observation_counts.items():

        if count > 1:
            errors.append(
                f"Duplicate image observation: {observation_id}"
            )

    for path, count in path_counts.items():

        if count > 1:
            errors.append(
                f"Duplicate image path: {path}"
            )

    for digest, count in hash_counts.items():

        if count > 1:
            errors.append(
                f"Duplicate image content: {digest}"
            )

    for record in records:

        image_id = record["image_id"]

        participant_id = record["participant_id"]

        observation_id = record["observation_id"]

        if participant_id not in participant_map:

            errors.append(
                f"{image_id}: Unknown participant "
                f"{participant_id}."
            )

            continue

        if observation_id not in observation_map:

            errors.append(
                f"{image_id}: Unknown observation "
                f"{observation_id}."
            )

            continue

        participant = participant_map[participant_id]

        observation = observation_map[observation_id]

        if observation["participant_id"] != participant_id:

            errors.append(
                f"{image_id}: Participant mismatch."
            )

        if observation["source_platform"] != record["source_platform"]:

            errors.append(
                f"{image_id}: Source platform mismatch."
            )

        if observation["content_language"] != record["language"]:

            errors.append(
                f"{image_id}: Content language mismatch."
            )

        if observation["input_type"] not in [
            "screenshot",
            "image"
        ]:

            errors.append(
                f"{image_id}: Invalid observation input type."
            )

        expected_type = (
            "screenshot"
            if record["image_type"] in [
                "screenshot",
                "mixed"
            ]
            else "image"
        )

        if observation["input_type"] != expected_type:

            errors.append(
                f"{image_id}: Image type mismatch."
            )

        if participant["consent_status"] != "granted":

            errors.append(
                f"{image_id}: Participant consent not granted."
            )

        if participant["participant_status"] != "active":

            errors.append(
                f"{image_id}: Participant is not active."
            )

        if record["data_origin"] != "synthetic":

            errors.append(
                f"{image_id}: Non-synthetic image record."
            )

        if record["data_origin"] != participant["data_origin"]:

            errors.append(
                f"{image_id}: Participant origin mismatch."
            )

        if record["data_origin"] != observation["data_origin"]:

            errors.append(
                f"{image_id}: Observation origin mismatch."
            )

        if record["privacy_status"] != "synthetic":

            errors.append(
                f"{image_id}: Invalid synthetic privacy status."
            )

        if record["annotation_status"] != "synthetic":

            errors.append(
                f"{image_id}: Invalid annotation status."
            )

    expected_observations = {
        item["observation_id"]
        for item in observations
        if item["input_type"] in [
            "screenshot",
            "image"
        ]
    }

    actual_observations = {
        item["observation_id"]
        for item in records
    }

    missing = (
        expected_observations
        - actual_observations
    )

    for observation_id in sorted(missing):

        errors.append(
            f"Missing image for observation "
            f"{observation_id}."
        )

    return errors


# ---------------------------------------------------------
# Physical image validation
# ---------------------------------------------------------

def validate_image_files(records):

    errors = []

    allowed_root = (
        DATA_DIR / "images"
    ).resolve()

    for record in records:

        image_id = record["image_id"]

        file_path = (
            DATA_DIR / record["image_path"]
        ).resolve()

        if not file_path.is_relative_to(allowed_root):

            errors.append(
                f"{image_id}: Invalid image path."
            )

            continue

        if not file_path.is_file():

            errors.append(
                f"{image_id}: Image file does not exist."
            )

            continue

        try:

            with Image.open(file_path) as image:

                image.verify()

            with Image.open(file_path) as image:

                image.load()

                if image.format != record["format"]:

                    errors.append(
                        f"{image_id}: Image format mismatch."
                    )

                if image.size != (
                    record["width"],
                    record["height"]
                ):

                    errors.append(
                        f"{image_id}: Image dimensions mismatch."
                    )

            actual_hash = calculate_sha256(
                file_path
            )

            if actual_hash != record["sha256"]:

                errors.append(
                    f"{image_id}: SHA-256 mismatch."
                )

        except (OSError, ValueError) as error:

            errors.append(
                f"{image_id}: Invalid image file: {error}"
            )

    return errors


# ---------------------------------------------------------
# OCR annotation validation
# ---------------------------------------------------------

def validate_ocr_annotations(records):

    errors = []

    for record in records:

        image_id = record["image_id"]

        width = record["width"]

        height = record["height"]

        text_regions = record["text_regions"]

        expected_ground_truth = "\n".join(
            region["rendered_text"]
            for region in text_regions
        )

        if record["ocr_ground_truth"] != expected_ground_truth:

            errors.append(
                f"{image_id}: OCR ground truth mismatch."
            )

        content_regions = [
            region
            for region in text_regions
            if region["role"] == "content"
        ]

        if record["image_type"] in [
            "screenshot",
            "mixed"
        ] and not content_regions:

            errors.append(
                f"{image_id}: Missing OCR content regions."
            )

        if record["image_type"] == "visual" and text_regions:

            errors.append(
                f"{image_id}: Visual-only image "
                "contains text annotations."
            )

        for index, region in enumerate(
            text_regions,
            start=1
        ):

            if not is_valid_bbox(
                region["bbox"],
                width,
                height
            ):

                errors.append(
                    f"{image_id}: Invalid text bounding box "
                    f"at region {index}."
                )

            if normalize_text(region["text"]) != normalize_text(
                region["rendered_text"]
            ):

                errors.append(
                    f"{image_id}: Rendered text mismatch "
                    f"at region {index}."
                )

            if (
                region["role"] == "content"
                and record["language"] not in [
                    "mixed",
                    "und"
                ]
                and region["language"] != record["language"]
            ):

                errors.append(
                    f"{image_id}: OCR content language mismatch."
                )

    return errors


# ---------------------------------------------------------
# Visual annotation validation
# ---------------------------------------------------------

def validate_visual_annotations(records):

    errors = []

    for record in records:

        image_id = record["image_id"]

        width = record["width"]

        height = record["height"]

        annotations = record["visual_annotations"]

        if record["image_type"] in [
            "visual",
            "mixed"
        ] and not annotations:

            errors.append(
                f"{image_id}: Missing visual annotations."
            )

        for index, annotation in enumerate(
            annotations,
            start=1
        ):

            if annotation["label"] not in ALLOWED_SYNTHETIC_VISUAL_LABELS:

                errors.append(
                    f"{image_id}: Unsupported visual label "
                    f"'{annotation['label']}'."
                )

            if not is_valid_bbox(
                annotation["bbox"],
                width,
                height
            ):

                errors.append(
                    f"{image_id}: Invalid visual bounding box "
                    f"at annotation {index}."
                )

    return errors


# ---------------------------------------------------------
# Dataset summary
# ---------------------------------------------------------

def print_summary(records):

    image_types = Counter(
        record["image_type"]
        for record in records
    )

    languages = Counter(
        record["language"]
        for record in records
    )

    text_roles = Counter(
        region["role"]
        for record in records
        for region in record["text_regions"]
    )

    visual_labels = Counter(
        annotation["label"]
        for record in records
        for annotation in record["visual_annotations"]
    )

    print("\nIMAGE DATASET SUMMARY")
    print("-" * 50)

    print(f"Total images: {len(records)}")

    print("\nImage types:")

    for label, count in sorted(image_types.items()):
        print(f"  {label}: {count}")

    print("\nImage content languages:")

    for label, count in sorted(languages.items()):
        print(f"  {label}: {count}")

    print("\nOCR text region roles:")

    for label, count in sorted(text_roles.items()):
        print(f"  {label}: {count}")

    print(
        f"\nTotal OCR text regions: "
        f"{sum(text_roles.values())}"
    )

    print("\nVisual annotations:")

    for label, count in sorted(visual_labels.items()):
        print(f"  {label}: {count}")

    print(
        f"\nTotal visual annotations: "
        f"{sum(visual_labels.values())}"
    )


# ---------------------------------------------------------
# Main validation pipeline
# ---------------------------------------------------------

def main():

    print("=" * 50)
    print("C4 - IMAGE DATASET VALIDATION")
    print("=" * 50)

    try:

        # Validate Step 3 and Step 4 first.

        if validate_multilingual() != 0:

            print(
                "\nImage validation stopped: "
                "previous dataset validation failed."
            )

            return 1

        participants = load_csv(
            DATA_DIR / "participants.csv"
        )

        observations = load_csv(
            DATA_DIR / "observations.csv"
        )

        records = load_jsonl(
            METADATA_PATH
        )

        schema = load_schema(
            SCHEMA_PATH
        )

    except (OSError, ValueError) as error:

        print(f"\nDATASET LOADING FAILED: {error}")

        return 1

    errors = validate_schema(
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
            validate_image_files(records)
        )

        errors.extend(
            validate_ocr_annotations(records)
        )

        errors.extend(
            validate_visual_annotations(records)
        )

    if errors:

        print("\nIMAGE VALIDATION FAILED")

        for error in errors:

            print(f" - {error}")

        print(f"\nTotal errors: {len(errors)}")

        return 1

    print("\nIMAGE VALIDATION PASSED")

    print_summary(records)

    return 0


if __name__ == "__main__":

    raise SystemExit(main())