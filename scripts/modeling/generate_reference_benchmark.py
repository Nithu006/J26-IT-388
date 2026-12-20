
from __future__ import annotations

import hashlib
import json
import random
import sys

from datetime import date, timedelta
from pathlib import Path

import reference_features as rf
import reference_target as rt


ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    ROOT_DIR
    / "configs/modeling/reference_benchmark_config.json"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "data/synthetic/reference_benchmark"
)

CONFIG_VERSION = "reference-benchmark-v1.0.0"

GENERATOR_VERSION = "1.0.0"

DATA_FILES = (
    "participants.jsonl",
    "feature_records.jsonl",
    "label_records.jsonl",
)

# Artificial measurement relationships.
# These are not clinical coefficients.

FEATURE_RELATIONSHIPS = {
    "text_sentiment_score": (0.70, -0.40),
    "text_negative_affect_score": (0.20, 0.55),
    "text_positive_affect_score": (0.75, -0.45),
    "text_topic_variability": (0.35, 0.20),
    "image_ocr_sentiment_score": (0.65, -0.35),
    "image_visual_affect_score": (0.25, 0.35),
    "image_content_variability": (0.40, 0.15),
    "image_ocr_text_density": (0.50, 0.00),
    "behavior_posting_frequency": (0.25, 0.20),
    "behavior_activity_variability": (0.20, 0.50),
    "behavior_interaction_frequency": (0.55, -0.20),
    "behavior_posting_regularity": (0.70, -0.40),
}


def load_config(path=CONFIG_PATH):

    with Path(path).open(
        encoding="utf-8-sig"
    ) as handle:

        return json.load(handle)


def canonical_json(value):

    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def stable_digest(value):

    return hashlib.sha256(
        canonical_json(value).encode("utf-8")
    ).hexdigest()


def file_digest(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def clip(value, minimum=0.0, maximum=1.0):

    return max(
        minimum,
        min(maximum, value),
    )


def expected_configuration():

    return {
        "config_version": CONFIG_VERSION,
        "dataset_id": "DS11",
        "dataset_version": "1.0.0",
        "random_seed": 42,
        "participant_count": 300,
        "windows_per_participant": 12,
        "start_date": "2025-01-01",
        "window_days": 7,
        "languages": ["en", "si", "ta"],
        "target_id": "REF-TARGET001",
        "feature_schema_id": "c4-reference-features",
        "state_parameters": {
            "baseline_minimum": 0.2,
            "baseline_maximum": 0.85,
            "temporal_noise": 0.12,
            "persistence": 0.65,
        },
        "measurement_parameters": {
            "participant_noise": 0.08,
            "measurement_noise": 0.18,
        },
        "missingness_parameters": {
            "text_probability": 0.1,
            "image_probability": 0.3,
            "behavior_probability": 0.1,
            "all_missing_probability": 0.03,
        },
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
    }


def validate_config(config):

    try:

        if canonical_json(config) != canonical_json(
            expected_configuration()
        ):

            return [
                "Unexpected benchmark configuration."
            ]

    except (TypeError, ValueError):

        return ["Invalid configuration values."]

    return []


def require_valid_config(config):

    errors = validate_config(config)

    if errors:

        raise ValueError("; ".join(errors))


def snapshot_existing_assets(root=ROOT_DIR):

    root = Path(root)

    directories = (
        "data/synthetic",
        "data/schemas",
        "data/configs",
        "contracts/schemas",
        "contracts/examples",
    )

    assets = {}

    for directory in directories:

        base = root / directory

        if not base.is_dir():

            raise FileNotFoundError(base)

        for path in sorted(base.rglob("*")):

            if not path.is_file():

                continue

            relative = path.relative_to(root)

            if relative.parts[:3] == (
                "data",
                "synthetic",
                "reference_benchmark",
            ):

                continue

            assets[
                relative.as_posix()
            ] = file_digest(path)

    return assets


def build_modality_availability(
    rng,
    config,
):

    parameters = config[
        "missingness_parameters"
    ]

    force_missing = (
        rng.random()
        < parameters["all_missing_probability"]
    )

    availability = {}

    for modality in rf.MODALITIES:

        draw = rng.random()

        availability[modality] = (
            not force_missing
            and draw >= parameters[
                f"{modality}_probability"
            ]
        )

    return availability


def generate_feature_values(
    reference_state,
    participant_effects,
    availability,
    rng,
    benchmark_config,
    feature_config,
):

    values = {}

    noise = benchmark_config[
        "measurement_parameters"
    ]["measurement_noise"]

    for definition in feature_config["features"]:

        name = definition["name"]

        intercept, coefficient = (
            FEATURE_RELATIONSHIPS[name]
        )

        normalized = clip(
            intercept
            + coefficient * reference_state
            + participant_effects[name]
            + rng.gauss(0.0, noise)
        )

        minimum = definition["minimum"]

        maximum = definition["maximum"]

        measurement = round(
            minimum
            + normalized * (maximum - minimum),
            6,
        )

        values[name] = (
            measurement
            if availability[
                definition["modality"]
            ]
            else None
        )

    errors = rf.validate_feature_values(
        values,
        feature_config,
    )

    if errors:

        raise ValueError("; ".join(errors))

    return values


def generate_benchmark(
    config=None,
    feature_config=None,
    target_config=None,
):

    if config is None:

        config = load_config()

    if feature_config is None:

        feature_config = rf.load_config()

    if target_config is None:

        target_config = rt.load_config()

    require_valid_config(config)

    rf.require_valid_config(feature_config)

    rt.require_valid_config(target_config)

    if config["target_id"] != target_config["target_id"]:

        raise ValueError("Target ID mismatch.")

    if config["feature_schema_id"] != feature_config[
        "feature_schema_id"
    ]:

        raise ValueError("Feature schema mismatch.")

    names = rf.get_feature_order(feature_config)

    if set(names) != set(FEATURE_RELATIONSHIPS):

        raise ValueError(
            "Feature relationship inventory mismatch."
        )

    # Separate deterministic random streams.

    seed = config["random_seed"]

    state_rng = random.Random(seed)

    measurement_rng = random.Random(seed + 1)

    missingness_rng = random.Random(seed + 2)

    state_parameters = config["state_parameters"]

    participant_noise = config[
        "measurement_parameters"
    ]["participant_noise"]

    start_date = date.fromisoformat(
        config["start_date"]
    )

    participants = []

    feature_records = []

    label_records = []

    for index in range(config["participant_count"]):

        participant_id = (
            f"DS11-P{index + 1:04d}"
        )

        language = config["languages"][
            index % len(config["languages"])
        ]

        participant = {
            "participant_id": participant_id,
            "language": language,
            "data_origin": "synthetic",
            "is_clinical_assessment": False,
        }

        participants.append(participant)

        baseline = state_rng.uniform(
            state_parameters["baseline_minimum"],
            state_parameters["baseline_maximum"],
        )

        state = baseline

        participant_effects = {
            name: measurement_rng.gauss(
                0.0,
                participant_noise,
            )
            for name in names
        }

        for sequence in range(
            config["windows_per_participant"]
        ):

            observation_id = (
                f"{participant_id}-W{sequence + 1:02d}"
            )

            window_start = start_date + timedelta(
                days=sequence * config["window_days"]
            )

            window_end = window_start + timedelta(
                days=config["window_days"]
            )

            persistence = state_parameters[
                "persistence"
            ]

            state = clip(
                persistence * state
                + (1.0 - persistence) * baseline
                + state_rng.gauss(
                    0.0,
                    state_parameters["temporal_noise"],
                )
            )

            reference_state = round(state, 6)

            availability = build_modality_availability(
                missingness_rng,
                config,
            )

            values = generate_feature_values(
                reference_state,
                participant_effects,
                availability,
                measurement_rng,
                config,
                feature_config,
            )

            vector = rf.build_ordered_vector(
                values,
                feature_config,
            )

            feature_record = {
                "observation_id": observation_id,
                "participant_id": participant_id,
                "sequence_index": sequence,
                "window_start": (
                    window_start.isoformat()
                    + "T00:00:00Z"
                ),
                "window_end": (
                    window_end.isoformat()
                    + "T00:00:00Z"
                ),
                "feature_schema_id": feature_config[
                    "feature_schema_id"
                ],
                "feature_schema_version": feature_config[
                    "feature_schema_version"
                ],
                "feature_values": values,
                "availability_mask": vector[
                    "availability_mask"
                ],
                "available_modalities": vector[
                    "available_modalities"
                ],
                "input_status": vector[
                    "input_status"
                ],
                "data_origin": "synthetic",
                "is_clinical_assessment": False,
            }

            label_record = rt.build_label_record(
                participant_id=participant_id,
                observation_id=observation_id,
                reference_state=reference_state,
                source_record_id=(
                    f"{observation_id}-STATE"
                ),
                source_kind="synthetic_reference_state",
                data_origin="synthetic",
                config=target_config,
            )

            feature_records.append(feature_record)

            label_records.append(label_record)

    return {
        "participants.jsonl": participants,
        "feature_records.jsonl": feature_records,
        "label_records.jsonl": label_records,
    }


def write_jsonl(path, records):

    with Path(path).open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as handle:

        for record in records:

            handle.write(
                canonical_json(record) + "\n"
            )


def write_json(path, value):

    with Path(path).open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as handle:

        handle.write(
            json.dumps(
                value,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            ) + "\n"
        )


def write_benchmark(
    output_dir=OUTPUT_DIR,
    config=None,
):

    if config is None:

        config = load_config()

    require_valid_config(config)

    output_dir = Path(output_dir)

    # Do not silently overwrite an existing benchmark.

    if output_dir.exists():

        raise FileExistsError(
            f"Output directory already exists: {output_dir}"
        )

    feature_config = rf.load_config()

    target_config = rt.load_config()

    records = generate_benchmark(
        config,
        feature_config,
        target_config,
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    for filename in DATA_FILES:

        write_jsonl(
            output_dir / filename,
            records[filename],
        )

    manifest = {
        "dataset_id": config["dataset_id"],
        "dataset_version": config["dataset_version"],
        "dataset_status": "generated",
        "generator_version": GENERATOR_VERSION,
        "config_digest": stable_digest(config),
        "feature_config_digest": stable_digest(
            feature_config
        ),
        "target_config_digest": stable_digest(
            target_config
        ),
        "random_seed": config["random_seed"],
        "record_counts": {
            filename: len(records[filename])
            for filename in DATA_FILES
        },
        "file_digests": {
            filename: file_digest(
                output_dir / filename
            )
            for filename in DATA_FILES
        },
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
        "actual_evidence_available": False,
        "participant_split_created": False,
        "model_training_performed": False,
    }

    manifest["manifest_digest"] = stable_digest(
        manifest
    )

    write_json(
        output_dir / "generation_manifest.json",
        manifest,
    )

    return manifest


def main():

    print("=" * 65)
    print("C4 - DS11 REFERENCE BENCHMARK GENERATION")
    print("=" * 65)

    try:

        before = snapshot_existing_assets()

        manifest = write_benchmark()

        after = snapshot_existing_assets()

        if before != after:

            raise RuntimeError(
                "Existing dataset assets changed."
            )

        print("Benchmark generation: PASSED")

        for filename, count in manifest[
            "record_counts"
        ].items():

            print(f"{filename}: {count}")

        print(
            "Existing assets preserved:",
            len(before),
        )

        print("DS11 status: GENERATED")
        print("Participant split: NOT CREATED")
        print("Model training: NOT PERFORMED")
        print("Clinical assessment: false")
        print("Output:", OUTPUT_DIR)

        return 0

    except Exception as error:

        print(
            f"GENERATION FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())
