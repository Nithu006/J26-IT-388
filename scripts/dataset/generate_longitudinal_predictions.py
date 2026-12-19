
import json

from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path

from generate_multimodal_fusion import (
    load_jsonl,
    parse_datetime
)


# =========================================================
# CONFIGURATION
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "synthetic"

FUSION_PATH = DATA_DIR / "multimodal_fusion.jsonl"

OUTPUT_PATH = DATA_DIR / "longitudinal_predictions.jsonl"

CONTRACT_VERSION = "longitudinal-v0.1.0"

MODEL_NAME = "synthetic_trajectory_generator"

MODEL_VERSION = "simulator-v0.1.0"

SCORE_DEFINITION_VERSION = "provisional-signals-v0.1.0"

MODALITY_NAMES = ["text", "image", "behavior"]

SCORE_NAMES = [
    "overall_risk_score",
    "stress_signal_score",
    "anxiety_signal_score",
    "low_mood_signal_score",
    "social_withdrawal_signal_score",
    "sleep_disturbance_signal_score"
]


# =========================================================
# SYNTHETIC LONGITUDINAL SCENARIOS
# =========================================================

SCENARIOS = {
    "P001": {
        "scenario_id": "SCN001",
        "scenario_name": "gradual_increase",
        "scores": [
            0.18, 0.22, 0.28, 0.32,
            0.38, 0.42, 0.49, 0.53,
            0.59, 0.64, 0.69, 0.75
        ],
        "offsets": [0.08, 0.03, -0.04, -0.08, 0.05]
    },

    "P002": {
        "scenario_id": "SCN002",
        "scenario_name": "gradual_decrease",
        "scores": [
            0.78, 0.72, 0.67, 0.61,
            0.57, 0.51, 0.45, 0.39,
            0.34, 0.29, 0.25, 0.21
        ],
        "offsets": [0.04, 0.08, 0.02, -0.06, -0.03]
    },

    "P003": {
        "scenario_id": "SCN003",
        "scenario_name": "stable_low",
        "scores": [
            0.18, 0.20, 0.19, 0.22,
            0.20, 0.18, 0.21, 0.23,
            0.20, 0.18, 0.19, 0.21
        ],
        "offsets": [0.02, -0.04, -0.02, -0.06, 0.03]
    },

    "P004": {
        "scenario_id": "SCN004",
        "scenario_name": "sudden_increase_and_recovery",
        "scores": [
            0.20, 0.21, 0.23, 0.24,
            0.75, 0.81, 0.67, 0.50,
            0.38, 0.30, 0.25, 0.23
        ],
        "offsets": [0.10, 0.04, 0.03, -0.05, 0.07]
    },

    "P005": {
        "scenario_id": "SCN005",
        "scenario_name": "fluctuating_with_missing_windows",
        "scores": [
            0.25, 0.53, 0.29, 0.61,
            0.32, 0.68, 0.41, 0.36,
            0.57, 0.31, 0.62, 0.42
        ],
        "offsets": [0.06, 0.03, -0.05, 0.01, 0.09]
    },

    "P006": {
        "scenario_id": "SCN006",
        "scenario_name": "persistent_elevated",
        "scores": [
            0.68, 0.71, 0.69, 0.74,
            0.72, 0.76, 0.70, 0.73,
            0.75, 0.71, 0.74, 0.72
        ],
        "offsets": [0.04, -0.02, 0.08, 0.06, -0.04]
    }
}


# =========================================================
# SCORE UTILITIES
# =========================================================

def clamp_score(value):

    return round(
        max(0.0, min(1.0, value)),
        4
    )


def build_empty_scores():

    return {
        name: None
        for name in SCORE_NAMES
    }


def build_simulated_scores(scenario, sequence_index):

    overall = scenario["scores"][sequence_index - 1]

    scores = {
        "overall_risk_score": clamp_score(overall)
    }

    for name, offset in zip(
        SCORE_NAMES[1:],
        scenario["offsets"]
    ):

        scores[name] = clamp_score(
            overall + offset
        )

    return scores


# =========================================================
# UNCERTAINTY FIXTURES
# =========================================================

def build_uncertainty(prediction_status, fusion_record):

    if prediction_status != "generated":

        return {
            "available": False,
            "uncertainty_score": None,
            "method": "not_available",
            "is_calibrated": False
        }

    available_count = fusion_record["data_quality"][
        "available_modality_count"
    ]

    coverage_ratio = fusion_record["modalities"][
        "behavior"
    ]["coverage_ratio"]

    # Artificial uncertainty values for software testing.
    # This is not a statistical uncertainty estimator.

    uncertainty = (
        0.12
        + (3 - available_count) * 0.10
        + (1 - coverage_ratio) * 0.15
    )

    return {
        "available": True,
        "uncertainty_score": clamp_score(uncertainty),
        "method": "simulated",
        "is_calibrated": False
    }


# =========================================================
# HISTORICAL REFERENCES
# =========================================================

def build_longitudinal_information(
    sequence_index,
    previous_window,
    previous_valid_prediction,
    current_cutoff
):

    elapsed_days = None

    if previous_valid_prediction is not None:

        previous_cutoff = parse_datetime(
            previous_valid_prediction["prediction_cutoff"]
        )

        elapsed_days = round(
            (
                current_cutoff - previous_cutoff
            ).total_seconds() / 86400,
            6
        )

    return {
        "sequence_index": sequence_index,

        "previous_window_record_id": (
            previous_window["prediction_id"]
            if previous_window is not None
            else None
        ),

        "previous_valid_prediction_id": (
            previous_valid_prediction["prediction_id"]
            if previous_valid_prediction is not None
            else None
        ),

        "days_since_previous_valid_prediction":
            elapsed_days,

        "is_first_window": sequence_index == 1
    }


# =========================================================
# BUILD PREDICTION RECORD
# =========================================================

def build_prediction_record(
    fusion_record,
    scenario,
    sequence_index,
    previous_window,
    previous_valid_prediction
):

    if fusion_record["data_origin"] != "synthetic":

        raise ValueError(
            "Only synthetic fusion records are supported."
        )

    fusion_id = fusion_record["fusion_id"]

    prediction_id = "PRD" + fusion_id[3:]

    cutoff = parse_datetime(
        fusion_record["prediction_cutoff"]
    )

    available_mask = fusion_record["modality_mask"]

    available_count = sum(available_mask.values())

    # A fixture generation rule, not a clinical
    # sufficiency rule or actual model capability.

    if available_count == 0:

        prediction_status = "insufficient_input"

        scores = build_empty_scores()

        generated_at = None

    else:

        prediction_status = "generated"

        scores = build_simulated_scores(
            scenario,
            sequence_index
        )

        # Simulated historical execution timestamp.
        generated_at = (
            cutoff + timedelta(minutes=5)
        ).isoformat()

    return {
        "prediction_id": prediction_id,

        "participant_id":
            fusion_record["participant_id"],

        "fusion_id": fusion_id,

        "window_id":
            fusion_record["window_id"],

        "window_start":
            fusion_record["window_start"],

        "window_end":
            fusion_record["window_end"],

        "prediction_cutoff":
            fusion_record["prediction_cutoff"],

        "prediction_generated_at":
            generated_at,

        "prediction_status":
            prediction_status,

        "scores": scores,

        "uncertainty": build_uncertainty(
            prediction_status,
            fusion_record
        ),

        "input_information": {
            "available_modality_mask":
                dict(available_mask),

            "used_modality_mask": None,

            "modality_usage_verified": False
        },

        "model_information": {
            "model_name": MODEL_NAME,

            "model_version": MODEL_VERSION,

            "prediction_origin": "simulated",

            "score_definition_version":
                SCORE_DEFINITION_VERSION,

            "is_trained_model": False
        },

        "longitudinal_information":
            build_longitudinal_information(
                sequence_index,
                previous_window,
                previous_valid_prediction,
                cutoff
            ),

        "data_quality": {
            "available_modality_count":
                available_count,

            "availability_status":
                fusion_record["data_quality"][
                    "availability_status"
                ],

            "behavior_coverage_ratio":
                fusion_record["modalities"][
                    "behavior"
                ]["coverage_ratio"],

            "has_simulated_behavior":
                fusion_record["data_quality"][
                    "has_simulated_behavior"
                ],

            "feature_availability_verified":
                fusion_record["provenance"][
                    "feature_availability_verified"
                ]
        },

        "provenance": {
            "contract_version":
                CONTRACT_VERSION,

            "source_dataset": "DS05",

            "scenario_id":
                scenario["scenario_id"],

            "scenario_name":
                scenario["scenario_name"],

            "timestamp_basis": "simulated"
        },

        "data_origin": "synthetic",

        "is_clinical_assessment": False
    }


# =========================================================
# BUILD COMPLETE LONGITUDINAL DATASET
# =========================================================

def build_dataset(fusion_records):

    grouped_records = defaultdict(list)

    for record in fusion_records:

        grouped_records[
            record["participant_id"]
        ].append(record)

    output_records = []

    for participant_id in sorted(grouped_records):

        scenario = SCENARIOS.get(participant_id)

        if scenario is None:

            raise ValueError(
                f"No synthetic scenario for {participant_id}."
            )

        participant_records = sorted(
            grouped_records[participant_id],
            key=lambda record: (
                parse_datetime(record["window_start"]),
                record["window_id"]
            )
        )

        if len(participant_records) != len(scenario["scores"]):

            raise ValueError(
                f"{participant_id}: Scenario length does "
                "not match the number of fusion windows."
            )

        previous_window = None

        previous_valid_prediction = None

        for sequence_index, fusion_record in enumerate(
            participant_records,
            1
        ):

            record = build_prediction_record(
                fusion_record,
                scenario,
                sequence_index,
                previous_window,
                previous_valid_prediction
            )

            output_records.append(record)

            previous_window = record

            if record["prediction_status"] == "generated":

                previous_valid_prediction = record

    return output_records


# =========================================================
# DATASET SUMMARY
# =========================================================

def print_summary(records):

    grouped = defaultdict(list)

    for record in records:

        grouped[
            record["participant_id"]
        ].append(record)

    status_counts = Counter(
        record["prediction_status"]
        for record in records
    )

    print(f"Total longitudinal records: {len(records)}")

    print(f"Total participants: {len(grouped)}")

    print("\nPrediction status:")

    for status, count in sorted(status_counts.items()):

        print(f"  {status}: {count}")

    print("\nParticipant histories:")

    for participant_id, history in sorted(grouped.items()):

        valid = [
            record
            for record in history
            if record["prediction_status"] == "generated"
        ]

        scenario = history[0]["provenance"]["scenario_name"]

        print(
            f"  {participant_id}: "
            f"{len(history)} windows, "
            f"{len(valid)} generated, "
            f"{len(history) - len(valid)} missing"
        )

        print(f"    Scenario: {scenario}")

        if valid:

            scores = [
                record["scores"]["overall_risk_score"]
                for record in valid
            ]

            print(
                f"    Score range: "
                f"{min(scores):.2f} - {max(scores):.2f}"
            )

    gap_records = [
        record
        for record in records
        if record["prediction_status"] != "generated"
    ]

    print("\nMissing prediction records:")

    for record in gap_records:

        print(
            f"  {record['prediction_id']} | "
            f"{record['participant_id']} | "
            f"{record['prediction_status']}"
        )

    print("\nPrediction origin: simulated")

    print("Trained model: false")

    print("Clinical assessment: false")


# =========================================================
# MAIN GENERATION PIPELINE
# =========================================================

def main():

    print("=" * 55)

    print("C4 - LONGITUDINAL PREDICTION DATASET")

    print("=" * 55)

    fusion_records = load_jsonl(FUSION_PATH)

    records = build_dataset(fusion_records)

    if not records:

        raise ValueError(
            "No longitudinal records generated."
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
        f"\nOutput: {OUTPUT_PATH.relative_to(ROOT_DIR)}"
    )

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
