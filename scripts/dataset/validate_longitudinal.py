
import json

from collections import Counter, defaultdict
from pathlib import Path

from jsonschema import (
    Draft202012Validator,
    FormatChecker
)

from validate_fusion import main as validate_fusion

from generate_multimodal_fusion import (
    load_jsonl,
    parse_datetime
)

from generate_longitudinal_predictions import (
    build_dataset,
    print_summary,
    SCORE_NAMES,
    MODEL_NAME,
    MODEL_VERSION,
    SCORE_DEFINITION_VERSION,
    CONTRACT_VERSION
)


# =========================================================
# CONFIGURATION
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "synthetic"

SCHEMA_DIR = ROOT_DIR / "data" / "schemas"

DATASET_PATH = (
    DATA_DIR / "longitudinal_predictions.jsonl"
)

FUSION_PATH = (
    DATA_DIR / "multimodal_fusion.jsonl"
)

SCHEMA_PATH = (
    SCHEMA_DIR / "longitudinal_predictions.schema.json"
)


# =========================================================
# JSON SCHEMA VALIDATION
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
            "Longitudinal dataset is empty."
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
# DATASET STRUCTURE VALIDATION
# =========================================================

def validate_structure(records, fusion_index):

    errors = []

    prediction_ids = Counter(
        record["prediction_id"]
        for record in records
    )

    fusion_ids = Counter(
        record["fusion_id"]
        for record in records
    )

    window_keys = Counter(
        (
            record["participant_id"],
            record["window_id"]
        )
        for record in records
    )

    for prediction_id, count in prediction_ids.items():

        if count > 1:

            errors.append(
                f"Duplicate prediction ID: {prediction_id}"
            )

    for fusion_id, count in fusion_ids.items():

        if count > 1:

            errors.append(
                f"Duplicate fusion reference: {fusion_id}"
            )

    for key, count in window_keys.items():

        if count > 1:

            errors.append(
                f"Duplicate participant window: {key}"
            )

    expected_fusions = set(fusion_index)

    actual_fusions = set(fusion_ids)

    for fusion_id in sorted(
        expected_fusions - actual_fusions
    ):

        errors.append(
            f"Missing prediction for fusion: {fusion_id}"
        )

    for fusion_id in sorted(
        actual_fusions - expected_fusions
    ):

        errors.append(
            f"Unexpected fusion reference: {fusion_id}"
        )

    return errors


# =========================================================
# FUSION RELATIONSHIP VALIDATION
# =========================================================

def validate_fusion_reference(record, fusion_index):

    errors = []

    prediction_id = record["prediction_id"]

    fusion = fusion_index.get(record["fusion_id"])

    if fusion is None:

        return [
            f"{prediction_id}: Fusion reference does not exist."
        ]

    expected_id = "PRD" + fusion["fusion_id"][3:]

    if prediction_id != expected_id:

        errors.append(
            f"{prediction_id}: Invalid prediction ID mapping."
        )

    for field in [
        "participant_id",
        "window_id",
        "window_start",
        "window_end",
        "prediction_cutoff",
        "data_origin"
    ]:

        if record[field] != fusion[field]:

            errors.append(
                f"{prediction_id}: Fusion {field} mismatch."
            )

    inputs = record["input_information"]

    if inputs["available_modality_mask"] != fusion["modality_mask"]:

        errors.append(
            f"{prediction_id}: Available modality mask mismatch."
        )

    quality = record["data_quality"]

    expected_quality = {
        "available_modality_count":
            sum(fusion["modality_mask"].values()),

        "availability_status":
            fusion["data_quality"]["availability_status"],

        "behavior_coverage_ratio":
            fusion["modalities"]["behavior"]["coverage_ratio"],

        "has_simulated_behavior":
            fusion["data_quality"]["has_simulated_behavior"],

        "feature_availability_verified":
            fusion["provenance"]["feature_availability_verified"]
    }

    for field, expected in expected_quality.items():

        if quality[field] != expected:

            errors.append(
                f"{prediction_id}: Data quality "
                f"{field} mismatch."
            )

    return errors


# =========================================================
# PREDICTION STATUS AND SCORE VALIDATION
# =========================================================

def validate_prediction(record, fusion_index):

    errors = []

    prediction_id = record["prediction_id"]

    fusion = fusion_index.get(record["fusion_id"])

    if fusion is None:

        return errors

    status = record["prediction_status"]

    scores = record["scores"]

    available_count = sum(
        fusion["modality_mask"].values()
    )

    expected_status = (
        "generated"
        if available_count > 0
        else "insufficient_input"
    )

    if status != expected_status:

        errors.append(
            f"{prediction_id}: Prediction status "
            "does not match fixture input availability."
        )

    if status == "generated":

        for name in SCORE_NAMES:

            if scores[name] is None:

                errors.append(
                    f"{prediction_id}: Missing simulated "
                    f"score {name}."
                )

    else:

        for name in SCORE_NAMES:

            if scores[name] is not None:

                errors.append(
                    f"{prediction_id}: Unavailable prediction "
                    f"contains a numerical score: {name}."
                )

    start = parse_datetime(record["window_start"])

    end = parse_datetime(record["window_end"])

    cutoff = parse_datetime(record["prediction_cutoff"])

    generated_at = parse_datetime(
        record["prediction_generated_at"]
    )

    if start >= end:

        errors.append(
            f"{prediction_id}: Invalid temporal window."
        )

    if cutoff != end:

        errors.append(
            f"{prediction_id}: Prediction cutoff mismatch."
        )

    if status == "generated":

        if generated_at is None:

            errors.append(
                f"{prediction_id}: Missing generation timestamp."
            )

        elif generated_at < cutoff:

            errors.append(
                f"{prediction_id}: Prediction generated "
                "before input cutoff."
            )

    elif generated_at is not None:

        errors.append(
            f"{prediction_id}: Missing prediction "
            "has a generation timestamp."
        )

    return errors


# =========================================================
# MODEL AND PROVENANCE VALIDATION
# =========================================================

def validate_provenance(record):

    errors = []

    prediction_id = record["prediction_id"]

    model = record["model_information"]

    provenance = record["provenance"]

    inputs = record["input_information"]

    expected_model = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "prediction_origin": "simulated",
        "score_definition_version":
            SCORE_DEFINITION_VERSION,
        "is_trained_model": False
    }

    for field, expected in expected_model.items():

        if model[field] != expected:

            errors.append(
                f"{prediction_id}: Model provenance "
                f"mismatch in {field}."
            )

    if record["data_origin"] != "synthetic":

        errors.append(
            f"{prediction_id}: Only synthetic records allowed."
        )

    if provenance["contract_version"] != CONTRACT_VERSION:

        errors.append(
            f"{prediction_id}: Contract version mismatch."
        )

    if provenance["timestamp_basis"] != "simulated":

        errors.append(
            f"{prediction_id}: Incorrect timestamp provenance."
        )

    if inputs["used_modality_mask"] is not None:

        errors.append(
            f"{prediction_id}: Simulated prediction must not "
            "claim actual modality usage."
        )

    if inputs["modality_usage_verified"]:

        errors.append(
            f"{prediction_id}: Modality usage cannot be "
            "verified for a synthetic trajectory."
        )

    return errors


# =========================================================
# UNCERTAINTY VALIDATION
# =========================================================

def validate_uncertainty(record):

    errors = []

    prediction_id = record["prediction_id"]

    uncertainty = record["uncertainty"]

    status = record["prediction_status"]

    if uncertainty["is_calibrated"]:

        errors.append(
            f"{prediction_id}: Simulated uncertainty "
            "cannot be marked as calibrated."
        )

    if status == "generated":

        if not uncertainty["available"]:

            errors.append(
                f"{prediction_id}: Missing simulated uncertainty."
            )

        if uncertainty["method"] != "simulated":

            errors.append(
                f"{prediction_id}: Incorrect uncertainty method."
            )

        if uncertainty["uncertainty_score"] is None:

            errors.append(
                f"{prediction_id}: Missing uncertainty score."
            )

    else:

        if uncertainty["available"]:

            errors.append(
                f"{prediction_id}: Unavailable prediction "
                "contains uncertainty."
            )

        if uncertainty["uncertainty_score"] is not None:

            errors.append(
                f"{prediction_id}: Missing prediction "
                "contains numerical uncertainty."
            )

    return errors


# =========================================================
# LONGITUDINAL SEQUENCE VALIDATION
# =========================================================

def validate_longitudinal_sequences(records):

    errors = []

    grouped = defaultdict(list)

    for record in records:

        grouped[
            record["participant_id"]
        ].append(record)

    for participant_id, history in grouped.items():

        history = sorted(
            history,
            key=lambda record: (
                parse_datetime(record["window_start"]),
                record["window_id"]
            )
        )

        previous_window = None

        previous_valid = None

        for sequence_index, record in enumerate(history, 1):

            prediction_id = record["prediction_id"]

            longitudinal = record[
                "longitudinal_information"
            ]

            cutoff = parse_datetime(
                record["prediction_cutoff"]
            )

            if longitudinal["sequence_index"] != sequence_index:

                errors.append(
                    f"{prediction_id}: Invalid sequence index."
                )

            if longitudinal["is_first_window"] != (
                sequence_index == 1
            ):

                errors.append(
                    f"{prediction_id}: First-window flag mismatch."
                )

            expected_previous_window = (
                previous_window["prediction_id"]
                if previous_window is not None
                else None
            )

            if longitudinal["previous_window_record_id"] != (
                expected_previous_window
            ):

                errors.append(
                    f"{prediction_id}: Incorrect previous "
                    "window reference."
                )

            if previous_window is not None:

                previous_end = parse_datetime(
                    previous_window["window_end"]
                )

                current_start = parse_datetime(
                    record["window_start"]
                )

                if current_start != previous_end:

                    errors.append(
                        f"{prediction_id}: Non-contiguous "
                        "or overlapping temporal windows."
                    )

                previous_cutoff = parse_datetime(
                    previous_window["prediction_cutoff"]
                )

                if cutoff <= previous_cutoff:

                    errors.append(
                        f"{prediction_id}: Non-increasing "
                        "prediction cutoff."
                    )

            expected_previous_valid = (
                previous_valid["prediction_id"]
                if previous_valid is not None
                else None
            )

            if longitudinal["previous_valid_prediction_id"] != (
                expected_previous_valid
            ):

                errors.append(
                    f"{prediction_id}: Incorrect previous "
                    "valid prediction reference."
                )

            expected_days = None

            if previous_valid is not None:

                previous_cutoff = parse_datetime(
                    previous_valid["prediction_cutoff"]
                )

                expected_days = round(
                    (
                        cutoff - previous_cutoff
                    ).total_seconds() / 86400,
                    6
                )

            actual_days = longitudinal[
                "days_since_previous_valid_prediction"
            ]

            if actual_days != expected_days:

                errors.append(
                    f"{prediction_id}: Incorrect elapsed "
                    "prediction time."
                )

            previous_window = record

            if record["prediction_status"] == "generated":

                previous_valid = record

    return errors


# =========================================================
# DETERMINISTIC SOURCE CONSISTENCY
# =========================================================

def validate_source_consistency(records, fusion_records):

    errors = []

    expected_records = build_dataset(fusion_records)

    expected_index = {
        record["prediction_id"]: record
        for record in expected_records
    }

    for record in records:

        prediction_id = record["prediction_id"]

        expected = expected_index.get(prediction_id)

        if expected is None:

            errors.append(
                f"{prediction_id}: Unexpected prediction record."
            )

            continue

        for field in expected:

            if record.get(field) != expected[field]:

                errors.append(
                    f"{prediction_id}: Source consistency "
                    f"mismatch in '{field}'."
                )

    return errors


# =========================================================
# MAIN VALIDATION PIPELINE
# =========================================================

def main():

    print("=" * 55)

    print("C4 - LONGITUDINAL PREDICTION VALIDATION")

    print("=" * 55)

    previous_result = validate_fusion()

    if previous_result not in (0, None):

        print(
            "\nPrevious dataset validation failed."
        )

        return 1

    try:

        fusion_records = load_jsonl(FUSION_PATH)

        records = load_jsonl(DATASET_PATH)

        fusion_index = {
            record["fusion_id"]: record
            for record in fusion_records
        }

        errors = validate_schema(records)

        if not errors:

            errors.extend(
                validate_structure(
                    records,
                    fusion_index
                )
            )

            for record in records:

                errors.extend(
                    validate_fusion_reference(
                        record,
                        fusion_index
                    )
                )

                errors.extend(
                    validate_prediction(
                        record,
                        fusion_index
                    )
                )

                errors.extend(
                    validate_provenance(record)
                )

                errors.extend(
                    validate_uncertainty(record)
                )

            errors.extend(
                validate_longitudinal_sequences(records)
            )

            errors.extend(
                validate_source_consistency(
                    records,
                    fusion_records
                )
            )

    except (
        ValueError,
        TypeError,
        KeyError,
        OSError
    ) as error:

        errors = [
            f"Invalid dataset or source file: {error}"
        ]

    if errors:

        print("\nLONGITUDINAL VALIDATION FAILED")

        for error in errors:

            print(f" - {error}")

        print(f"\nTotal errors: {len(errors)}")

        return 1

    print("\nLONGITUDINAL VALIDATION PASSED")

    print("\nLONGITUDINAL DATASET SUMMARY")

    print("-" * 55)

    print_summary(records)

    print(
        f"\nContract version: {CONTRACT_VERSION}"
    )

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
