
import json

from collections import Counter
from pathlib import Path

from jsonschema import (
    Draft202012Validator,
    FormatChecker
)

from validate_explanation_evaluations import (
    main as validate_previous_datasets
)

from generate_multimodal_fusion import load_jsonl

from generate_decision_support import (
    load_sources,
    build_dataset,
    print_summary
)


# =========================================================
# CONFIGURATION
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

SCHEMA_PATH = (
    ROOT_DIR
    / "data"
    / "schemas"
    / "decision_support_evaluations.schema.json"
)

DATASET_PATH = (
    ROOT_DIR
    / "data"
    / "synthetic"
    / "decision_support_evaluations.jsonl"
)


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
            "Decision support dataset is empty."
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
# STRUCTURAL VALIDATION
# =========================================================

def validate_structure(records, sources):

    errors = []

    decision_ids = Counter(
        record["decision_support_id"]
        for record in records
    )

    evaluation_ids = Counter(
        record["evaluation_id"]
        for record in records
    )

    for identifier, count in decision_ids.items():

        if count > 1:

            errors.append(
                f"Duplicate decision support ID: {identifier}"
            )

    for identifier, count in evaluation_ids.items():

        if count > 1:

            errors.append(
                f"Duplicate evaluation reference: {identifier}"
            )

    expected_ids = {
        record["evaluation_id"]
        for record in sources["evaluations"]
    }

    actual_ids = set(evaluation_ids)

    for identifier in sorted(expected_ids - actual_ids):

        errors.append(
            f"Missing decision support record: {identifier}"
        )

    for identifier in sorted(actual_ids - expected_ids):

        errors.append(
            f"Unknown evaluation reference: {identifier}"
        )

    return errors


# =========================================================
# INDEPENDENT SEMANTIC CHECKS
# =========================================================

def validate_semantics(record):

    errors = []

    identifier = record["decision_support_id"]

    prediction = record["prediction_context"]

    temporal = record["temporal_context"]

    evidence = record["evidence_context"]

    explanation = record["explanation_context"]

    review = record["review_information"]

    flags = set(review["information_flags"])

    expected_id = (
        "DSP" + record["evaluation_id"][4:]
    )

    if identifier != expected_id:

        errors.append(
            f"{identifier}: Invalid identifier mapping."
        )

    required_flags = {
        "synthetic_data",
        "simulated_prediction",
        "human_review_pending",
        "expert_review_pending",
        "not_clinically_validated",
        "actual_attribution_unavailable"
    }

    if not required_flags.issubset(flags):

        errors.append(
            f"{identifier}: Missing required disclosure flags."
        )

    generated = (
        prediction["prediction_status"] == "generated"
    )

    if generated != (
        prediction["overall_risk_score"] is not None
    ):

        errors.append(
            f"{identifier}: Prediction availability mismatch."
        )

    if (
        ("prediction_unavailable" in flags)
        != (not generated)
    ):

        errors.append(
            f"{identifier}: Missing prediction flag mismatch."
        )

    count = sum(
        evidence["modality_mask"].values()
    )

    if count != evidence["available_modality_count"]:

        errors.append(
            f"{identifier}: Incorrect modality count."
        )

    expected_availability = (
        "complete" if count == 3
        else "unavailable" if count == 0
        else "partial"
    )

    if evidence[
        "availability_status"
    ] != expected_availability:

        errors.append(
            f"{identifier}: Incorrect availability status."
        )

    if (
        ("partial_modality_availability" in flags)
        != (0 < count < 3)
    ):

        errors.append(
            f"{identifier}: Partial modality flag mismatch."
        )

    if (
        ("no_modalities_available" in flags)
        != (count == 0)
    ):

        errors.append(
            f"{identifier}: No-modality flag mismatch."
        )

    comparable = (
        temporal["comparison_status"] == "available"
    )

    if (
        ("temporal_comparison_unavailable" in flags)
        != (not comparable)
    ):

        errors.append(
            f"{identifier}: Temporal availability flag mismatch."
        )

    if comparable:

        current = prediction["overall_risk_score"]

        previous = temporal["previous_score"]

        if (
            current is None
            or previous is None
            or temporal["previous_prediction_id"] is None
            or temporal["elapsed_days"] is None
        ):

            errors.append(
                f"{identifier}: Incomplete temporal comparison."
            )

        else:

            expected_change = round(
                current - previous,
                6
            )

            if temporal["score_change"] != expected_change:

                errors.append(
                    f"{identifier}: Incorrect temporal score change."
                )

            direction = (
                "increase" if expected_change > 0
                else "decrease" if expected_change < 0
                else "unchanged"
            )

            if temporal["change_direction"] != direction:

                errors.append(
                    f"{identifier}: Incorrect change direction."
                )

    else:

        if (
            temporal["score_change"] is not None
            or temporal["change_direction"] != "unavailable"
        ):

            errors.append(
                f"{identifier}: Invalid unavailable comparison."
            )

    technical_status = explanation[
        "technical_evaluation_status"
    ]

    expected_status = (
        "technical_issue"
        if technical_status != "passed"
        else "research_preview_available"
        if generated
        else "prediction_unavailable"
    )

    if review["presentation_status"] != expected_status:

        errors.append(
            f"{identifier}: Incorrect presentation status."
        )

    if review["clinical_action_authorized"]:

        errors.append(
            f"{identifier}: Unauthorized clinical action."
        )

    if review["clinical_recommendation"] is not None:

        errors.append(
            f"{identifier}: Unsupported clinical recommendation."
        )

    return errors


# =========================================================
# SOURCE CONSISTENCY VALIDATION
# =========================================================

def validate_source_consistency(records, sources):

    errors = []

    expected_records = build_dataset(sources)

    expected_index = {
        record["decision_support_id"]: record
        for record in expected_records
    }

    for record in records:

        identifier = record["decision_support_id"]

        expected = expected_index.get(identifier)

        if expected is None:

            errors.append(
                f"{identifier}: Unknown decision support record."
            )

            continue

        for field, value in expected.items():

            if record.get(field) != value:

                errors.append(
                    f"{identifier}: "
                    f"Source consistency mismatch in '{field}'."
                )

    return errors


# =========================================================
# MAIN VALIDATION PIPELINE
# =========================================================

def main():

    print("=" * 60)

    print("C4 - DECISION SUPPORT DATASET VALIDATION")

    print("=" * 60)

    previous_result = validate_previous_datasets()

    if previous_result != 0:

        print(
            "\nPrevious dataset validation failed."
        )

        return 1

    try:

        records = load_jsonl(DATASET_PATH)

        sources = load_sources()

        errors = validate_schema(records)

        if not errors:

            errors.extend(
                validate_structure(
                    records,
                    sources
                )
            )

            for record in records:

                errors.extend(
                    validate_semantics(record)
                )

            errors.extend(
                validate_source_consistency(
                    records,
                    sources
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

        print(
            "\nDECISION SUPPORT VALIDATION FAILED"
        )

        for error in errors:

            print(f" - {error}")

        print(
            f"\nTotal errors: {len(errors)}"
        )

        return 1

    print(
        "\nDECISION SUPPORT VALIDATION PASSED"
    )

    print(
        "\nDECISION SUPPORT DATASET SUMMARY"
    )

    print("-" * 60)

    print_summary(records)

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
