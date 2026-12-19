
import json

from collections import Counter
from pathlib import Path

from jsonschema import (
    Draft202012Validator,
    FormatChecker
)

from validate_longitudinal import (
    main as validate_longitudinal
)

from generate_multimodal_fusion import load_jsonl

from generate_explainability_references import (
    build_dataset,
    print_summary,
    CONTRACT_VERSION,
    TARGET_NAME,
    MODALITY_DATASETS
)


# =========================================================
# CONFIGURATION
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "synthetic"

SCHEMA_PATH = (
    ROOT_DIR
    / "data"
    / "schemas"
    / "explainability_references.schema.json"
)

DATASET_PATH = (
    DATA_DIR / "explainability_references.jsonl"
)

PREDICTION_PATH = (
    DATA_DIR / "longitudinal_predictions.jsonl"
)

FUSION_PATH = (
    DATA_DIR / "multimodal_fusion.jsonl"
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
            "Explainability dataset is empty."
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
# DATASET STRUCTURE
# =========================================================

def validate_structure(records, prediction_index):

    errors = []

    explanation_ids = Counter(
        record["explanation_id"]
        for record in records
    )

    prediction_ids = Counter(
        record["prediction_id"]
        for record in records
    )

    for identifier, count in explanation_ids.items():

        if count > 1:

            errors.append(
                f"Duplicate explanation ID: {identifier}"
            )

    for identifier, count in prediction_ids.items():

        if count > 1:

            errors.append(
                f"Duplicate prediction reference: "
                f"{identifier}"
            )

    expected = set(prediction_index)

    actual = set(prediction_ids)

    for identifier in sorted(expected - actual):

        errors.append(
            f"Missing explanation for prediction: "
            f"{identifier}"
        )

    for identifier in sorted(actual - expected):

        errors.append(
            f"Unknown prediction reference: {identifier}"
        )

    return errors


# =========================================================
# SOURCE RELATIONSHIPS
# =========================================================

def validate_relationships(
    record,
    prediction_index,
    fusion_index
):

    errors = []

    explanation_id = record["explanation_id"]

    prediction = prediction_index.get(
        record["prediction_id"]
    )

    fusion = fusion_index.get(
        record["fusion_id"]
    )

    if prediction is None:

        errors.append(
            f"{explanation_id}: Unknown prediction."
        )

    if fusion is None:

        errors.append(
            f"{explanation_id}: Unknown fusion record."
        )

    if prediction is None or fusion is None:

        return errors

    expected_id = (
        "EXP" + prediction["prediction_id"][3:]
    )

    if explanation_id != expected_id:

        errors.append(
            f"{explanation_id}: Invalid explanation ID mapping."
        )

    for field in [
        "participant_id",
        "fusion_id",
        "window_id"
    ]:

        if record[field] != prediction[field]:

            errors.append(
                f"{explanation_id}: "
                f"Prediction {field} mismatch."
            )

        if record[field] != fusion[field]:

            errors.append(
                f"{explanation_id}: "
                f"Fusion {field} mismatch."
            )

    target = record["target_information"]

    if target["target_name"] != TARGET_NAME:

        errors.append(
            f"{explanation_id}: Unexpected target indicator."
        )

    if target["target_score"] != (
        prediction["scores"][TARGET_NAME]
    ):

        errors.append(
            f"{explanation_id}: Target score mismatch."
        )

    expected_status = (
        "reference_only"
        if prediction["prediction_status"] == "generated"
        else "prediction_unavailable"
    )

    if record["explanation_status"] != expected_status:

        errors.append(
            f"{explanation_id}: Explanation status mismatch."
        )

    return errors


# =========================================================
# EVIDENCE REFERENCE VALIDATION
# =========================================================

def validate_evidence(record, fusion_index):

    errors = []

    explanation_id = record["explanation_id"]

    fusion = fusion_index.get(record["fusion_id"])

    if fusion is None:

        return errors

    references = record["evidence_references"]

    for modality, dataset_id in MODALITY_DATASETS.items():

        reference = references[modality]

        expected_available = bool(
            fusion["modality_mask"][modality]
        )

        if reference["available"] != expected_available:

            errors.append(
                f"{explanation_id}: "
                f"{modality} availability mismatch."
            )

        if reference["source_dataset"] != dataset_id:

            errors.append(
                f"{explanation_id}: "
                f"Incorrect {modality} source dataset."
            )

        if reference["source_record_id"] != fusion["fusion_id"]:

            errors.append(
                f"{explanation_id}: "
                f"Incorrect {modality} source record."
            )

        expected_pointer = f"/modalities/{modality}"

        if reference["source_pointer"] != expected_pointer:

            errors.append(
                f"{explanation_id}: "
                f"Incorrect {modality} source pointer."
            )

        if modality not in fusion["modalities"]:

            errors.append(
                f"{explanation_id}: "
                f"Unresolvable {modality} source pointer."
            )

        if reference["usage_verified"]:

            errors.append(
                f"{explanation_id}: "
                "Actual model usage cannot be verified "
                "for synthetic predictions."
            )

    return errors


# =========================================================
# ATTRIBUTION INTEGRITY
# =========================================================

def validate_attribution(record):

    errors = []

    explanation_id = record["explanation_id"]

    attribution = record["attribution_information"]

    if attribution["available"]:

        errors.append(
            f"{explanation_id}: "
            "Actual attribution is unavailable."
        )

    if attribution["method"] is not None:

        errors.append(
            f"{explanation_id}: "
            "Unexpected attribution method."
        )

    if attribution["items"]:

        errors.append(
            f"{explanation_id}: "
            "Unexpected attribution values."
        )

    if attribution["is_actual_model_attribution"]:

        errors.append(
            f"{explanation_id}: "
            "Synthetic records cannot claim actual attribution."
        )

    expected_status = (
        "prediction_unavailable"
        if record["explanation_status"] ==
        "prediction_unavailable"
        else "not_computed"
    )

    if attribution["status"] != expected_status:

        errors.append(
            f"{explanation_id}: "
            "Attribution status mismatch."
        )

    return errors


# =========================================================
# TEMPORAL COMPARISON VALIDATION
# =========================================================

def validate_temporal(record, prediction_index):

    errors = []

    explanation_id = record["explanation_id"]

    prediction = prediction_index.get(
        record["prediction_id"]
    )

    if prediction is None:

        return errors

    temporal = record["temporal_explanation"]

    longitudinal = prediction[
        "longitudinal_information"
    ]

    previous_id = longitudinal[
        "previous_valid_prediction_id"
    ]

    current_score = prediction["scores"][TARGET_NAME]

    if temporal["current_score"] != current_score:

        errors.append(
            f"{explanation_id}: Current score mismatch."
        )

    if temporal["previous_prediction_id"] != previous_id:

        errors.append(
            f"{explanation_id}: "
            "Incorrect previous prediction reference."
        )

    previous = None

    if previous_id is not None:

        previous = prediction_index.get(previous_id)

        if previous is None:

            errors.append(
                f"{explanation_id}: "
                "Unknown historical prediction."
            )

            return errors

        if previous["participant_id"] != (
            prediction["participant_id"]
        ):

            errors.append(
                f"{explanation_id}: "
                "Cross-participant historical comparison."
            )

        if previous["prediction_status"] != "generated":

            errors.append(
                f"{explanation_id}: "
                "Historical prediction is unavailable."
            )

    expected_previous_score = (
        previous["scores"][TARGET_NAME]
        if previous is not None
        else None
    )

    expected_days = (
        longitudinal[
            "days_since_previous_valid_prediction"
        ]
        if previous is not None
        else None
    )

    if temporal["previous_score"] != expected_previous_score:

        errors.append(
            f"{explanation_id}: Previous score mismatch."
        )

    if temporal["elapsed_days"] != expected_days:

        errors.append(
            f"{explanation_id}: Elapsed time mismatch."
        )

    expected_change = None

    expected_direction = "unavailable"

    if current_score is None:

        expected_status = (
            "current_prediction_unavailable"
        )

    elif previous is None:

        expected_status = "no_previous_prediction"

    else:

        current_model = prediction["model_information"]

        previous_model = previous["model_information"]

        fields = [
            "model_name",
            "model_version",
            "prediction_origin",
            "score_definition_version"
        ]

        comparable = all(
            current_model[field] == previous_model[field]
            for field in fields
        )

        if not comparable or expected_previous_score is None:

            expected_status = "incompatible_scores"

        else:

            expected_status = "available"

            expected_change = round(
                current_score - expected_previous_score,
                6
            )

            if expected_change > 0:

                expected_direction = "increase"

            elif expected_change < 0:

                expected_direction = "decrease"

            else:

                expected_direction = "unchanged"

    if temporal["comparison_status"] != expected_status:

        errors.append(
            f"{explanation_id}: Comparison status mismatch."
        )

    if temporal["score_change"] != expected_change:

        errors.append(
            f"{explanation_id}: Incorrect score change."
        )

    if temporal["change_direction"] != expected_direction:

        errors.append(
            f"{explanation_id}: Incorrect change direction."
        )

    return errors


# =========================================================
# MULTILINGUAL AND QUALITY VALIDATION
# =========================================================

def validate_quality(record):

    errors = []

    explanation_id = record["explanation_id"]

    descriptions = record[
        "human_readable_explanation"
    ]

    for language in ["en", "si", "ta"]:

        if not descriptions[language].strip():

            errors.append(
                f"{explanation_id}: "
                f"Empty {language} description."
            )

    if descriptions["translation_reviewed"]:

        errors.append(
            f"{explanation_id}: "
            "Translation review has not been performed."
        )

    quality = record["explanation_quality"]

    for field in [
        "faithfulness_score",
        "stability_score"
    ]:

        if quality[field] is not None:

            errors.append(
                f"{explanation_id}: "
                f"Unverified evaluation metric: {field}."
            )

    for field in [
        "human_review_status",
        "expert_review_status"
    ]:

        if quality[field] != "pending":

            errors.append(
                f"{explanation_id}: "
                f"Unverified review status: {field}."
            )

    return errors


# =========================================================
# PROVENANCE VALIDATION
# =========================================================

def validate_provenance(record):

    errors = []

    explanation_id = record["explanation_id"]

    provenance = record["provenance"]

    if record["data_origin"] != "synthetic":

        errors.append(
            f"{explanation_id}: "
            "Only synthetic records are supported."
        )

    if provenance["contract_version"] != CONTRACT_VERSION:

        errors.append(
            f"{explanation_id}: Contract version mismatch."
        )

    if provenance["explanation_origin"] != (
        "synthetic_reference"
    ):

        errors.append(
            f"{explanation_id}: Explanation origin mismatch."
        )

    if provenance["is_trained_model"]:

        errors.append(
            f"{explanation_id}: "
            "Synthetic record claims trained model output."
        )

    if provenance["is_model_explanation"]:

        errors.append(
            f"{explanation_id}: "
            "Synthetic reference claims model explanation."
        )

    return errors


# =========================================================
# DETERMINISTIC SOURCE CONSISTENCY
# =========================================================

def validate_source_consistency(
    records,
    predictions,
    fusion_records
):

    errors = []

    expected_records = build_dataset(
        predictions,
        fusion_records
    )

    expected_index = {
        record["explanation_id"]: record
        for record in expected_records
    }

    for record in records:

        explanation_id = record["explanation_id"]

        expected = expected_index.get(explanation_id)

        if expected is None:

            errors.append(
                f"{explanation_id}: "
                "Unexpected explanation record."
            )

            continue

        for field, value in expected.items():

            if record.get(field) != value:

                errors.append(
                    f"{explanation_id}: "
                    f"Source consistency mismatch in "
                    f"'{field}'."
                )

    return errors


# =========================================================
# MAIN VALIDATION PIPELINE
# =========================================================

def main():

    print("=" * 60)

    print("C4 - EXPLAINABILITY REFERENCE VALIDATION")

    print("=" * 60)

    previous_result = validate_longitudinal()

    if previous_result != 0:

        print(
            "\nPrevious dataset validation failed."
        )

        return 1

    try:

        records = load_jsonl(DATASET_PATH)

        predictions = load_jsonl(PREDICTION_PATH)

        fusion_records = load_jsonl(FUSION_PATH)

        prediction_index = {
            record["prediction_id"]: record
            for record in predictions
        }

        fusion_index = {
            record["fusion_id"]: record
            for record in fusion_records
        }

        errors = validate_schema(records)

        if not errors:

            errors.extend(
                validate_structure(
                    records,
                    prediction_index
                )
            )

            for record in records:

                errors.extend(
                    validate_relationships(
                        record,
                        prediction_index,
                        fusion_index
                    )
                )

                errors.extend(
                    validate_evidence(
                        record,
                        fusion_index
                    )
                )

                errors.extend(
                    validate_attribution(record)
                )

                errors.extend(
                    validate_temporal(
                        record,
                        prediction_index
                    )
                )

                errors.extend(
                    validate_quality(record)
                )

                errors.extend(
                    validate_provenance(record)
                )

            errors.extend(
                validate_source_consistency(
                    records,
                    predictions,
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

        print("\nEXPLAINABILITY VALIDATION FAILED")

        for error in errors:

            print(f" - {error}")

        print(f"\nTotal errors: {len(errors)}")

        return 1

    print("\nEXPLAINABILITY VALIDATION PASSED")

    print("\nEXPLAINABILITY DATASET SUMMARY")

    print("-" * 60)

    print_summary(records)

    print(
        f"\nContract version: {CONTRACT_VERSION}"
    )

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
