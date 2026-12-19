import csv
import json

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


# =========================================================
# CONFIGURATION
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "synthetic"

OUTPUT_PATH = DATA_DIR / "multimodal_fusion.jsonl"

CONTRACT_VERSION = "fusion-v0.1.0"

MODALITY_NAMES = [
    "text",
    "image",
    "behavior"
]


# =========================================================
# FILE UTILITIES
# =========================================================

def load_csv(path):

    with open(
        path,
        "r",
        encoding="utf-8-sig"
    ) as file:

        return list(csv.DictReader(file))


def load_jsonl(path):

    records = []

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:

                records.append(json.loads(line))

            except json.JSONDecodeError as error:

                raise ValueError(
                    f"{path.name}: Invalid JSON "
                    f"at line {line_number}"
                ) from error

    return records


def parse_datetime(value):

    if not value:
        return None

    result = datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )

    if result.tzinfo is None:

        raise ValueError(
            "Timezone-aware timestamp required."
        )

    return result


# =========================================================
# LOAD SOURCE DATASETS
# =========================================================

def load_sources():

    participants = load_csv(
        DATA_DIR / "participants.csv"
    )

    observations = load_csv(
        DATA_DIR / "observations.csv"
    )

    text_records = load_jsonl(
        DATA_DIR / "multilingual_text.jsonl"
    )

    image_records = load_jsonl(
        DATA_DIR / "screenshot_metadata.jsonl"
    )

    behavior_records = load_jsonl(
        DATA_DIR / "behavioral_features.jsonl"
    )

    return {
        "participants": participants,
        "observations": observations,
        "text_records": text_records,
        "image_records": image_records,
        "behavior_records": behavior_records
    }


# =========================================================
# BUILD SOURCE INDEXES
# =========================================================

def build_indexes(sources):

    participants = {
        record["participant_id"]: record
        for record in sources["participants"]
    }

    observations_by_participant = defaultdict(list)

    for record in sources["observations"]:

        observations_by_participant[
            record["participant_id"]
        ].append(record)

    text_by_observation = defaultdict(list)

    for record in sources["text_records"]:

        text_by_observation[
            record["observation_id"]
        ].append(record)

    images_by_observation = defaultdict(list)

    for record in sources["image_records"]:

        images_by_observation[
            record["observation_id"]
        ].append(record)

    return {
        "participants": participants,

        "observations_by_participant":
            observations_by_participant,

        "text_by_observation":
            text_by_observation,

        "images_by_observation":
            images_by_observation
    }


# =========================================================
# PARTICIPANT ELIGIBILITY
# =========================================================

def is_eligible_participant(participant):

    return (
        participant["data_origin"] == "synthetic"
        and participant["consent_status"] == "granted"
        and participant["participant_status"] == "active"
    )


# =========================================================
# TEMPORAL ALIGNMENT
# =========================================================

def align_observations(
    observations,
    window_start,
    window_end,
    prediction_cutoff
):

    aligned = []

    unknown_time_ids = []

    for observation in observations:

        if observation["data_origin"] != "synthetic":
            continue

        if observation["privacy_status"] != "synthetic":
            continue

        if observation["processing_status"] in (
            "failed",
            "excluded"
        ):
            continue

        if observation["input_type"] not in (
            "text",
            "screenshot",
            "image"
        ):
            continue

        submitted_at = parse_datetime(
            observation["submitted_at"]
        )

        # Do not include observations submitted
        # after the prediction cutoff.

        if submitted_at > prediction_cutoff:
            continue

        content_time = parse_datetime(
            observation["content_created_at"]
        )

        if content_time is None:

            # Record unknown-time evidence for audit only.
            # Do not assign it to the temporal window.
            #
            # Report it once in its submission window.

            if window_start <= submitted_at < window_end:

                unknown_time_ids.append(
                    observation["observation_id"]
                )

            continue

        if not window_start <= content_time < window_end:
            continue

        aligned.append(observation)

    aligned.sort(
        key=lambda record: (
            parse_datetime(
                record["content_created_at"]
            ),
            record["observation_id"]
        )
    )

    return aligned, sorted(set(unknown_time_ids))


# =========================================================
# TEXT MODALITY
# =========================================================

def build_text_modality(
    aligned_observations,
    text_by_observation
):

    observation_ids = []

    languages = set()

    sample_count = 0

    for observation in aligned_observations:

        if observation["input_type"] != "text":
            continue

        observation_id = observation["observation_id"]

        text_records = text_by_observation.get(
            observation_id,
            []
        )

        if not text_records:
            continue

        observation_ids.append(observation_id)

        languages.add(
            observation["content_language"]
        )

        sample_count += len(text_records)

    return {
        "available": sample_count > 0,

        "observation_ids":
            sorted(set(observation_ids)),

        "languages": sorted(languages),

        "sample_count": sample_count
    }


# =========================================================
# IMAGE MODALITY
# =========================================================

def build_image_modality(
    aligned_observations,
    images_by_observation
):

    image_ids = []

    observation_ids = []

    screenshot_count = 0

    visual_count = 0

    for observation in aligned_observations:

        if observation["input_type"] not in (
            "screenshot",
            "image"
        ):
            continue

        observation_id = observation["observation_id"]

        image_records = images_by_observation.get(
            observation_id,
            []
        )

        for image_record in image_records:

            image_ids.append(
                image_record["image_id"]
            )

            observation_ids.append(
                observation_id
            )

            if image_record["image_type"] == "screenshot":

                screenshot_count += 1

            elif image_record["image_type"] == "visual":

                visual_count += 1

    return {
        "available": len(image_ids) > 0,

        "image_ids": sorted(set(image_ids)),

        "observation_ids":
            sorted(set(observation_ids)),

        "screenshot_count": screenshot_count,

        "visual_count": visual_count,

        "sample_count": len(image_ids)
    }


# =========================================================
# BEHAVIORAL MODALITY
# =========================================================

def build_behavior_modality(behavior_record):

    quality = behavior_record["data_quality"]

    features = behavior_record["features"]

    available = (
        quality["covered_days"] > 0
        and any(
            value is not None
            for value in features.values()
        )
    )

    return {
        "available": available,

        "behavior_window_id":
            behavior_record["window_id"],

        "coverage_ratio":
            quality["coverage_ratio"],

        "coverage_status":
            quality["coverage_status"],

        "aggregation_origin":
            quality["aggregation_origin"],

        "feature_version":
            behavior_record["feature_version"]
    }


# =========================================================
# MODALITY MASK
# =========================================================

def build_modality_mask(modalities):

    return {
        name: int(modalities[name]["available"])
        for name in MODALITY_NAMES
    }


# =========================================================
# DATA QUALITY
# =========================================================

def build_data_quality(
    modalities,
    modality_mask,
    unknown_time_ids
):

    available_count = sum(
        modality_mask.values()
    )

    missing_modalities = [
        name
        for name in MODALITY_NAMES
        if modality_mask[name] == 0
    ]

    if available_count == 3:

        availability_status = "complete"

    elif available_count == 0:

        availability_status = "unavailable"

    else:

        availability_status = "partial"

    behavior = modalities["behavior"]

    return {
        "available_modality_count":
            available_count,

        "missing_modalities":
            missing_modalities,

        "availability_status":
            availability_status,

        "unknown_time_observation_ids":
            unknown_time_ids,

        "has_partial_behavior_coverage": (
            behavior["coverage_status"] == "partial"
        ),

        "has_simulated_behavior": (
            behavior["aggregation_origin"]
            == "simulated_aggregate"
        )
    }


# =========================================================
# BUILD FUSION RECORD
# =========================================================

def build_fusion_record(
    behavior_record,
    indexes
):

    participant_id = behavior_record["participant_id"]

    participant = indexes["participants"].get(
        participant_id
    )

    if participant is None:

        raise ValueError(
            f"Unknown participant: {participant_id}"
        )

    if not is_eligible_participant(participant):

        raise ValueError(
            f"Ineligible participant: {participant_id}"
        )

    if behavior_record["data_origin"] != "synthetic":

        raise ValueError(
            "Only synthetic behavioral records "
            "are supported."
        )

    window_start = parse_datetime(
        behavior_record["window_start"]
    )

    window_end = parse_datetime(
        behavior_record["window_end"]
    )

    prediction_cutoff = window_end

    observations = indexes[
        "observations_by_participant"
    ].get(
        participant_id,
        []
    )

    aligned, unknown_time_ids = align_observations(
        observations,
        window_start,
        window_end,
        prediction_cutoff
    )

    text_modality = build_text_modality(
        aligned,
        indexes["text_by_observation"]
    )

    image_modality = build_image_modality(
        aligned,
        indexes["images_by_observation"]
    )

    behavior_modality = build_behavior_modality(
        behavior_record
    )

    modalities = {
        "text": text_modality,
        "image": image_modality,
        "behavior": behavior_modality
    }

    modality_mask = build_modality_mask(
        modalities
    )

    window_id = behavior_record["window_id"]

    # Stable one-to-one ID mapping for the
    # current synthetic contract.

    fusion_id = "FUS" + window_id[3:]

    return {
        "fusion_id": fusion_id,

        "participant_id": participant_id,

        "window_id": window_id,

        "window_start":
            behavior_record["window_start"],

        "window_end":
            behavior_record["window_end"],

        "prediction_cutoff":
            prediction_cutoff.isoformat(),

        "modalities": modalities,

        "modality_mask": modality_mask,

        "data_quality": build_data_quality(
            modalities,
            modality_mask,
            unknown_time_ids
        ),

        "provenance": {
            "contract_version":
                CONTRACT_VERSION,

            "alignment_strategy":
                "participant_and_content_time",

            "source_datasets": [
                "DS01",
                "DS01-B",
                "DS02",
                "DS03",
                "DS04"
            ],

            "availability_basis":
                "synthetic_submission_time",

            "feature_availability_verified":
                False
        },

        "data_origin": "synthetic",

        "is_clinical_assessment": False
    }


# =========================================================
# BUILD COMPLETE DATASET
# =========================================================

def build_dataset(sources):

    indexes = build_indexes(sources)

    behavior_records = sorted(
        sources["behavior_records"],
        key=lambda record: (
            record["participant_id"],
            parse_datetime(record["window_start"]),
            record["window_id"]
        )
    )

    records = []

    for behavior_record in behavior_records:

        records.append(
            build_fusion_record(
                behavior_record,
                indexes
            )
        )

    return records


# =========================================================
# DATASET SUMMARY
# =========================================================

def print_summary(records):

    participant_ids = {
        record["participant_id"]
        for record in records
    }

    availability_counts = Counter(
        record["data_quality"]["availability_status"]
        for record in records
    )

    modality_counts = Counter()

    combination_counts = Counter()

    unknown_time_ids = set()

    for record in records:

        mask = record["modality_mask"]

        for name, available in mask.items():

            modality_counts[name] += available

        combination = "".join(
            str(mask[name])
            for name in MODALITY_NAMES
        )

        combination_counts[combination] += 1

        unknown_time_ids.update(
            record["data_quality"][
                "unknown_time_observation_ids"
            ]
        )

    print(
        f"Total fusion records: {len(records)}"
    )

    print(
        f"Total participants: {len(participant_ids)}"
    )

    print("\nModality availability:")

    for name in MODALITY_NAMES:

        print(
            f"  {name}: {modality_counts[name]}"
        )

    print("\nAvailability status:")

    for name, count in sorted(
        availability_counts.items()
    ):

        print(f"  {name}: {count}")

    print(
        "\nModality combinations "
        "(text, image, behavior):"
    )

    for name, count in sorted(
        combination_counts.items()
    ):

        print(f"  {name}: {count}")

    print(
        "\nUnknown-time observations excluded: "
        f"{len(unknown_time_ids)}"
    )

    for observation_id in sorted(unknown_time_ids):

        print(f"  {observation_id}")


# =========================================================
# MAIN GENERATION PIPELINE
# =========================================================

def main():

    print("=" * 50)
    print("C4 - MULTIMODAL FUSION DATASET")
    print("=" * 50)

    sources = load_sources()

    records = build_dataset(sources)

    if not records:

        raise ValueError(
            "No fusion records generated."
        )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False
                ) + "\n"
            )

    print("\nGENERATION COMPLETED\n")

    print_summary(records)

    print(
        f"\nOutput: "
        f"{OUTPUT_PATH.relative_to(ROOT_DIR)}"
    )

    return 0


if __name__ == "__main__":

    raise SystemExit(main())