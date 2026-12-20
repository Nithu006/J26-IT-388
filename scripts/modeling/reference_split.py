
from __future__ import annotations

import json
import random
import sys

from collections import Counter
from pathlib import Path

import reference_features as rf

from generate_reference_benchmark import (
    ROOT_DIR,
    OUTPUT_DIR as BENCHMARK_DIR,
    DATA_FILES,
    canonical_json,
    stable_digest,
    file_digest,
    write_json,
    write_jsonl,
)

from validate_reference_benchmark import (
    assess_benchmark,
    read_json,
    read_jsonl,
)


CONFIG_PATH = (
    ROOT_DIR
    / "configs/modeling/reference_split_config.json"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "data/synthetic/reference_partitions"
)

PARTITIONS = ("train", "validation", "test")

ASSIGNMENT_FILES = (
    "participant_assignments.jsonl",
    "observation_assignments.jsonl",
)

CONFIG_VERSION = "reference-split-v1.0.0"


def load_config(path=CONFIG_PATH):

    with Path(path).open(
        encoding="utf-8-sig"
    ) as handle:

        return json.load(handle)


def expected_configuration():

    return {
        "config_version": CONFIG_VERSION,
        "dataset_id": "DS11",
        "dataset_version": "1.0.0",
        "split_version": "1.0.0",
        "random_seed": 42,
        "split_unit": "participant",
        "stratification_field": "language",
        "partition_ratios": {
            "train": 0.70,
            "validation": 0.15,
            "test": 0.15,
        },
        "participants_per_language": {
            "train": 70,
            "validation": 15,
            "test": 15,
        },
        "languages": ["en", "si", "ta"],
        "retain_all_missing_observations": True,
        "exclude_all_missing_from_supervised_learning": True,
        "require_zero_participant_overlap": True,
        "require_zero_observation_overlap": True,
        "allow_test_partition_for_model_selection": False,
        "allow_test_partition_for_preprocessing_fit": False,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
    }


def validate_config(config):

    try:

        if canonical_json(config) != canonical_json(
            expected_configuration()
        ):

            return ["Unexpected split configuration."]

    except (TypeError, ValueError):

        return ["Invalid split configuration."]

    return []


def require_valid_config(config):

    errors = validate_config(config)

    if errors:

        raise ValueError("; ".join(errors))


def require(condition, message):

    if not condition:

        raise ValueError(message)


def snapshot_benchmark(benchmark_dir=BENCHMARK_DIR):

    benchmark_dir = Path(benchmark_dir)

    filenames = (
        *DATA_FILES,
        "generation_manifest.json",
    )

    return {
        name: file_digest(benchmark_dir / name)
        for name in filenames
    }


def load_benchmark(benchmark_dir=BENCHMARK_DIR):

    benchmark_dir = Path(benchmark_dir)

    report = assess_benchmark(benchmark_dir)

    require(
        report["overall_status"]
        == "PASS_WITH_LIMITATIONS",
        "Benchmark suitability gate failed.",
    )

    return {
        name: read_jsonl(benchmark_dir / name)
        for name in DATA_FILES
    }


def build_participant_assignments(
    participants,
    config=None,
):

    if config is None:

        config = load_config()

    require_valid_config(config)

    require(
        len(participants) == 300,
        "Expected 300 participants.",
    )

    identifiers = set()

    grouped = {
        language: []
        for language in config["languages"]
    }

    for participant in participants:

        participant_id = participant["participant_id"]

        language = participant["language"]

        require(
            isinstance(participant_id, str)
            and bool(participant_id.strip()),
            "Invalid participant ID.",
        )

        require(
            participant_id not in identifiers,
            "Duplicate participant ID.",
        )

        require(
            language in grouped,
            "Unsupported language.",
        )

        require(
            participant["data_origin"] == "synthetic"
            and participant["is_clinical_assessment"]
            is False,
            "Invalid research boundary.",
        )

        identifiers.add(participant_id)

        grouped[language].append(participant_id)

    rng = random.Random(config["random_seed"])

    assignments = []

    for language in config["languages"]:

        # Sort before shuffling to remove dependency
        # on the input file's record order.

        participant_ids = sorted(grouped[language])

        require(
            len(participant_ids) == 100,
            "Unexpected language group size.",
        )

        rng.shuffle(participant_ids)

        offset = 0

        for partition in PARTITIONS:

            count = config[
                "participants_per_language"
            ][partition]

            selected = participant_ids[
                offset:offset + count
            ]

            for participant_id in selected:

                assignments.append({
                    "participant_id": participant_id,
                    "language": language,
                    "partition": partition,
                    "split_version": config[
                        "split_version"
                    ],
                    "data_origin": "synthetic",
                    "is_clinical_assessment": False,
                })

            offset += count

    return sorted(
        assignments,
        key=lambda item: item["participant_id"],
    )


def build_observation_assignments(
    feature_records,
    participant_assignments,
    config=None,
):

    if config is None:

        config = load_config()

    require_valid_config(config)

    participant_index = {}

    for assignment in participant_assignments:

        participant_id = assignment["participant_id"]

        require(
            participant_id not in participant_index,
            "Duplicate participant assignment.",
        )

        require(
            assignment["partition"] in PARTITIONS,
            "Invalid partition.",
        )

        participant_index[participant_id] = assignment

    feature_config = rf.load_config()

    seen_observations = set()

    participant_counts = Counter()

    assignments = []

    for record in feature_records:

        observation_id = record["observation_id"]

        participant_id = record["participant_id"]

        require(
            observation_id not in seen_observations,
            "Duplicate observation.",
        )

        require(
            participant_id in participant_index,
            "Unknown participant.",
        )

        vector = rf.build_ordered_vector(
            record["feature_values"],
            feature_config,
        )

        require(
            vector["input_status"]
            == record["input_status"],
            "Input status mismatch.",
        )

        eligible = (
            vector["input_status"] == "available"
        )

        assignments.append({
            "observation_id": observation_id,
            "participant_id": participant_id,
            "partition": participant_index[
                participant_id
            ]["partition"],
            "supervised_eligible": eligible,
            "exclusion_reason": (
                None
                if eligible
                else "all_features_missing"
            ),
            "split_version": config["split_version"],
            "data_origin": "synthetic",
            "is_clinical_assessment": False,
        })

        seen_observations.add(observation_id)

        participant_counts[participant_id] += 1

    require(
        len(assignments) == 3600,
        "Expected 3600 observations.",
    )

    require(
        set(participant_counts)
        == set(participant_index),
        "Participant coverage mismatch.",
    )

    require(
        all(
            count == 12
            for count in participant_counts.values()
        ),
        "Unexpected participant window count.",
    )

    return sorted(
        assignments,
        key=lambda item: item["observation_id"],
    )


def generate_assignments(records, config=None):

    if config is None:

        config = load_config()

    participants = build_participant_assignments(
        records["participants.jsonl"],
        config,
    )

    observations = build_observation_assignments(
        records["feature_records.jsonl"],
        participants,
        config,
    )

    return {
        "participant_assignments.jsonl": participants,
        "observation_assignments.jsonl": observations,
    }


def write_split(
    output_dir=OUTPUT_DIR,
    benchmark_dir=BENCHMARK_DIR,
):

    output_dir = Path(output_dir)

    if output_dir.exists():

        raise FileExistsError(
            f"Split directory already exists: {output_dir}"
        )

    config = load_config()

    require_valid_config(config)

    before = snapshot_benchmark(benchmark_dir)

    records = load_benchmark(benchmark_dir)

    assignments = generate_assignments(
        records,
        config,
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    for filename in ASSIGNMENT_FILES:

        write_jsonl(
            output_dir / filename,
            assignments[filename],
        )

    manifest = {
        "dataset_id": config["dataset_id"],
        "dataset_version": config["dataset_version"],
        "split_version": config["split_version"],
        "split_unit": "participant",
        "stratification_field": "language",
        "random_seed": config["random_seed"],
        "configuration_digest": stable_digest(config),
        "benchmark_file_digests": before,
        "assignment_file_digests": {
            name: file_digest(output_dir / name)
            for name in ASSIGNMENT_FILES
        },
        "record_counts": {
            name: len(assignments[name])
            for name in ASSIGNMENT_FILES
        },
        "preprocessing_fitted": False,
        "model_training_performed": False,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
    }

    manifest["manifest_digest"] = stable_digest(
        manifest
    )

    write_json(
        output_dir / "split_manifest.json",
        manifest,
    )

    require(
        before == snapshot_benchmark(benchmark_dir),
        "Source benchmark files changed.",
    )

    return manifest


def main():

    print("=" * 65)
    print("C4 - DS11 PARTICIPANT-LEVEL SPLITTING")
    print("=" * 65)

    try:

        manifest = write_split()

        print("Split generation: PASSED")

        for name, count in manifest[
            "record_counts"
        ].items():

            print(f"{name}: {count}")

        print("Split unit: participant")
        print("Language stratification: enabled")
        print("Preprocessing fitted: false")
        print("Model training performed: false")
        print("Clinical assessment: false")
        print("Output:", OUTPUT_DIR)

        return 0

    except Exception as error:

        print(
            f"SPLIT FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())
