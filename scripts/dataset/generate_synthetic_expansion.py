
import json
import random
import hashlib

from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    ROOT_DIR / "data" / "configs"
    / "synthetic_expansion_config.json"
)

OUTPUT_DIR = (
    ROOT_DIR / "data" / "synthetic" / "expanded"
)

MODALITIES = ["text", "image", "behavior"]

SPLITS = ["train", "validation", "test"]


# =========================================================
# CONFIGURATION
# =========================================================

def load_config():

    with CONFIG_PATH.open(
        encoding="utf-8"
    ) as file:

        return json.load(file)


def validate_config(config):

    count = config["participant_count"]

    languages = config["languages"]

    scenarios = config["scenarios"]

    if languages != ["en", "si", "ta"]:

        raise ValueError(
            "Expected en, si and ta languages."
        )

    if len(scenarios) != 6:

        raise ValueError(
            "Expected six synthetic scenarios."
        )

    if count <= 0 or count % 30 != 0:

        raise ValueError(
            "Participant count must be a positive "
            "multiple of 30."
        )

    if config["window_duration_days"] <= 0:

        raise ValueError(
            "Window duration must be positive."
        )

    if config["windows_per_participant"] <= 0:

        raise ValueError(
            "Window count must be positive."
        )

    if config["split_ratios"] != {
        "train": 0.7,
        "validation": 0.15,
        "test": 0.15
    }:

        raise ValueError(
            "Current contract requires 70/15/15 splits."
        )

    probabilities = config[
        "modality_availability_probabilities"
    ]

    if set(probabilities) != set(MODALITIES):

        raise ValueError(
            "Invalid modality probability keys."
        )

    for probability in probabilities.values():

        if not 0 <= probability <= 1:

            raise ValueError(
                "Invalid modality probability."
            )

    if not 0 <= config["score_noise"] <= 1:

        raise ValueError(
            "Invalid score noise."
        )

    for name, trajectory in scenarios.items():

        if len(trajectory) != config[
            "windows_per_participant"
        ]:

            raise ValueError(
                f"Invalid trajectory length: {name}"
            )

        for value in trajectory:

            if value is not None and not 0 <= value <= 1:

                raise ValueError(
                    f"Invalid scenario value: {name}"
                )


# =========================================================
# PARTICIPANT GENERATION
# =========================================================


def build_participants(config, rng):

    participants = []

    languages = config["languages"]

    scenarios = list(config["scenarios"])

    for index in range(config["participant_count"]):

        scenario_index = index % len(scenarios)

        language_index = (
            index // len(scenarios)
            + scenario_index
        ) % len(languages)

        participants.append({
            "record_type": "participant",

            "participant_id":
                f"XP{index + 1:04d}",

            "language":
                languages[language_index],

            "scenario_name":
                scenarios[scenario_index],

            "split": None,

            "data_origin": "synthetic",

            "is_clinical_assessment": False
        })

    rng.shuffle(participants)

    return participants


# =========================================================
# PARTICIPANT-LEVEL SPLITTING
# =========================================================

def assign_splits(participants, config):

    assignments = []

    count = len(participants)

    train_end = int(
        count * config["split_ratios"]["train"]
    )

    validation_end = train_end + int(
        count * config["split_ratios"]["validation"]
    )

    for index, participant in enumerate(participants):

        if index < train_end:

            split = "train"

        elif index < validation_end:

            split = "validation"

        else:

            split = "test"

        participant["split"] = split

        assignments.append({
            "record_type": "split_assignment",

            "participant_id":
                participant["participant_id"],

            "split": split,

            "assignment_unit": "participant",

            "random_seed":
                config["random_seed"]
        })

    return assignments


# =========================================================
# MODALITY AVAILABILITY
# =========================================================

def build_modality_mask(config, rng, forced_missing):

    if forced_missing:

        return {
            modality: 0
            for modality in MODALITIES
        }

    probabilities = config[
        "modality_availability_probabilities"
    ]

    return {
        modality: int(
            rng.random() < probabilities[modality]
        )
        for modality in MODALITIES
    }


def availability_status(count):

    if count == 0:

        return "unavailable"

    if count == 3:

        return "complete"

    return "partial"


# =========================================================
# SIMULATED NUMERICAL VALUES
# =========================================================

def simulate_score(base_score, noise, rng):

    value = base_score + rng.uniform(
        -noise,
        noise
    )

    return round(
        max(0.0, min(1.0, value)),
        4
    )


# =========================================================
# TEMPORAL WINDOW GENERATION
# =========================================================

def build_windows(participants, config, rng):

    records = []

    start_date = datetime.fromisoformat(
        config["start_date"]
    ).replace(tzinfo=timezone.utc)

    duration = timedelta(
        days=config["window_duration_days"]
    )

    counter = 1

    for participant in sorted(
        participants,
        key=lambda row: row["participant_id"]
    ):

        trajectory = config["scenarios"][
            participant["scenario_name"]
        ]

        previous_id = None

        previous_score = None

        for index, base_score in enumerate(
            trajectory,
            start=1
        ):

            window_id = f"XWIN{counter:06d}"

            counter += 1

            window_start = (
                start_date + duration * (index - 1)
            )

            window_end = window_start + duration

            mask = build_modality_mask(
                config,
                rng,
                forced_missing=base_score is None
            )

            count = sum(mask.values())

            if count == 0:

                score = None

                status = "insufficient_input"

            else:

                score = simulate_score(
                    base_score,
                    config["score_noise"],
                    rng
                )

                status = "generated"

            change = None

            if (
                score is not None
                and previous_score is not None
            ):

                change = round(
                    score - previous_score,
                    6
                )

            record = {
                "record_type": "temporal_window",

                "window_id": window_id,

                "participant_id":
                    participant["participant_id"],

                "language":
                    participant["language"],

                "scenario_name":
                    participant["scenario_name"],

                "split":
                    participant["split"],

                "sequence_index": index,

                "window_start":
                    window_start.isoformat(),

                "window_end":
                    window_end.isoformat(),

                "simulated_modality_mask": mask,

                "available_modality_count": count,

                "availability_status":
                    availability_status(count),

                "simulation_status": status,

                "simulated_score": score,

                "previous_valid_window_id":
                    previous_id,

                "score_change": change,

                "actual_evidence_available": False,

                "is_trained_model": False,

                "data_origin": "synthetic",

                "is_clinical_assessment": False
            }

            records.append(record)

            if score is not None:

                previous_id = window_id

                previous_score = score

    return records


# =========================================================
# COMPLETE DATASET
# =========================================================

def build_dataset(config):

    validate_config(config)

    rng = random.Random(
        config["random_seed"]
    )

    participants = build_participants(
        config,
        rng
    )

    assignments = assign_splits(
        participants,
        config
    )

    windows = build_windows(
        participants,
        config,
        rng
    )

    participants.sort(
        key=lambda row: row["participant_id"]
    )

    assignments.sort(
        key=lambda row: row["participant_id"]
    )

    return {
        "participants.jsonl": participants,

        "temporal_windows.jsonl": windows,

        "split_assignments.jsonl": assignments
    }


# =========================================================
# SERIALIZATION AND INTEGRITY
# =========================================================

def serialize_jsonl(records):

    return "".join(
        json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False
        ) + "\n"
        for record in records
    ).encode("utf-8")


def sha256_bytes(content):

    return hashlib.sha256(content).hexdigest()


def build_manifest(config, dataset):

    files = {}

    for filename, records in dataset.items():

        content = serialize_jsonl(records)

        files[filename] = {
            "record_count": len(records),

            "sha256": sha256_bytes(content)
        }

    config_content = json.dumps(
        config,
        sort_keys=True,
        allow_nan=False
    ).encode("utf-8")

    return {
        "dataset_id": "DS10",

        "contract_version":
            config["contract_version"],

        "random_seed":
            config["random_seed"],

        "config_sha256":
            sha256_bytes(config_content),

        "participant_count":
            config["participant_count"],

        "windows_per_participant":
            config["windows_per_participant"],

        "assignment_unit": "participant",

        "data_origin": "synthetic",

        "actual_evidence_available": False,

        "is_trained_model": False,

        "is_clinical_assessment": False,

        "files": files
    }


# =========================================================
# SUMMARY
# =========================================================

def print_summary(dataset):

    participants = dataset[
        "participants.jsonl"
    ]

    windows = dataset[
        "temporal_windows.jsonl"
    ]

    print(
        f"Total participants: {len(participants)}"
    )

    print(
        f"Total temporal windows: {len(windows)}"
    )

    for label, field in [
        ("Language distribution", "language"),
        ("Scenario distribution", "scenario_name"),
        ("Participant splits", "split")
    ]:

        print(f"\n{label}:")

        counts = Counter(
            row[field]
            for row in participants
        )

        for name, count in sorted(counts.items()):

            print(f"  {name}: {count}")

    print("\nWindow splits:")

    for name, count in sorted(
        Counter(
            row["split"] for row in windows
        ).items()
    ):

        print(f"  {name}: {count}")

    print("\nSimulation status:")

    for name, count in sorted(
        Counter(
            row["simulation_status"]
            for row in windows
        ).items()
    ):

        print(f"  {name}: {count}")

    print("\nModality availability:")

    for name, count in sorted(
        Counter(
            row["availability_status"]
            for row in windows
        ).items()
    ):

        print(f"  {name}: {count}")

    print("\nActual evidence available: false")

    print("Trained model: false")

    print("Clinical assessment: false")


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 60)

    print("C4 - SYNTHETIC EXPANSION GENERATION")

    print("=" * 60)

    config = load_config()

    dataset = build_dataset(config)

    manifest = build_manifest(
        config,
        dataset
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for filename, records in dataset.items():

        (OUTPUT_DIR / filename).write_bytes(
            serialize_jsonl(records)
        )

    (OUTPUT_DIR / "generation_manifest.json").write_text(
        json.dumps(
            manifest,
            indent=2,
            sort_keys=True
        ) + "\n",
        encoding="utf-8"
    )

    print("\nGENERATION COMPLETED\n")

    print_summary(dataset)

    print(
        f"\nRandom seed: {config['random_seed']}"
    )

    print(
        f"Output: {OUTPUT_DIR.relative_to(ROOT_DIR)}"
    )

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
