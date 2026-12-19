
import json

from collections import Counter
from pathlib import Path

from jsonschema import (
    Draft202012Validator,
    FormatChecker
)

from validate_explainability import (
    main as validate_explainability
)

from generate_multimodal_fusion import load_jsonl

from generate_explanation_evaluations import (
    load_sources,
    build_dataset,
    print_summary,
    CHECK_DEFINITIONS,
    CONTRACT_VERSION,
    METHOD_VERSION
)


# =========================================================
# CONFIGURATION
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

SCHEMA_PATH = (
    ROOT_DIR
    / "data"
    / "schemas"
    / "explanation_evaluations.schema.json"
)

DATASET_PATH = (
    ROOT_DIR
    / "data"
    / "synthetic"
    / "explanation_evaluations.jsonl"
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
            "Explanation evaluation dataset is empty."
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

def validate_structure(records, explanation_index):

    errors = []

    evaluation_ids = Counter(
        record["evaluation_id"]
        for record in records
    )

    explanation_ids = Counter(
        record["explanation_id"]
        for record in records
    )

    for identifier, count in evaluation_ids.items():

        if count > 1:

            errors.append(
                f"Duplicate evaluation ID: {identifier}"
            )

    for identifier, count in explanation_ids.items():

        if count > 1:

            errors.append(
                f"Duplicate explanation reference: "
                f"{identifier}"
            )

    expected = set(explanation_index)

    actual = set(explanation_ids)

    for identifier in sorted(expected - actual):

        errors.append(
            f"Missing evaluation for explanation: "
            f"{identifier}"
        )

    for identifier in sorted(actual - expected):

        errors.append(
            f"Unknown explanation reference: "
            f"{identifier}"
        )

    return errors


# =========================================================
# SOURCE RELATIONSHIPS
# =========================================================

def validate_relationships(
    record,
    explanation_index
):

    errors = []

    evaluation_id = record["evaluation_id"]

    explanation = explanation_index.get(
        record["explanation_id"]
    )

    if explanation is None:

        return [
            f"{evaluation_id}: Unknown explanation."
        ]

    expected_id = (
        "EVAL" + explanation["explanation_id"][3:]
    )

    if evaluation_id != expected_id:

        errors.append(
            f"{evaluation_id}: "
            "Invalid evaluation ID mapping."
        )

    for field in [
        "prediction_id",
        "participant_id",
        "fusion_id",
        "window_id"
    ]:

        if record[field] != explanation[field]:

            errors.append(
                f"{evaluation_id}: "
                f"Explanation {field} mismatch."
            )

    return errors


# =========================================================
# AUTOMATED EVALUATION VALIDATION
# =========================================================

def validate_automated_evaluation(record):

    errors = []

    evaluation_id = record["evaluation_id"]

    automated = record["automated_evaluation"]

    checks = automated["checks"]

    check_ids = [
        check["check_id"]
        for check in checks
    ]

    if (
        len(set(check_ids)) != len(check_ids)
        or set(check_ids) != set(CHECK_DEFINITIONS)
    ):

        errors.append(
            f"{evaluation_id}: "
            "Missing or duplicate evaluation criteria."
        )

    for check in checks:

        expected_criterion = CHECK_DEFINITIONS[
            check["check_id"]
        ]

        if check["criterion"] != expected_criterion:

            errors.append(
                f"{evaluation_id}: "
                f"Incorrect criterion for {check['check_id']}."
            )

        if not check["details"].strip():

            errors.append(
                f"{evaluation_id}: "
                "Empty evaluation details."
            )

    counts = Counter(
        check["status"]
        for check in checks
    )

    passed = counts["passed"]

    failed = counts["failed"]

    not_applicable = counts["not_applicable"]

    applicable = passed + failed

    expected_score = (
        round(passed / applicable, 6)
        if applicable > 0
        else None
    )

    if applicable == 0:

        expected_status = "not_applicable"

    elif failed > 0:

        expected_status = "failed"

    else:

        expected_status = "passed"

    expected_fields = {
        "total_checks": len(checks),

        "passed_checks": passed,

        "failed_checks": failed,

        "not_applicable_checks": not_applicable,

        "applicable_checks": applicable,

        "technical_consistency_score": expected_score,

        "status": expected_status
    }

    for field, expected in expected_fields.items():

        if automated[field] != expected:

            errors.append(
                f"{evaluation_id}: "
                f"Incorrect automated evaluation {field}."
            )

    return errors


# =========================================================
# MODEL EVALUATION INTEGRITY
# =========================================================

def validate_model_evaluation(record):

    errors = []

    evaluation_id = record["evaluation_id"]

    model = record["model_based_evaluation"]

    if model["status"] != "not_available":

        errors.append(
            f"{evaluation_id}: "
            "Actual model evaluation is unavailable."
        )

    if model["actual_model_evaluated"]:

        errors.append(
            f"{evaluation_id}: "
            "Unsupported actual model evaluation claim."
        )

    for field in [
        "comprehensiveness",
        "sufficiency",
        "stability_score",
        "attribution_completeness_error",
        "evaluation_protocol_id"
    ]:

        if model[field] is not None:

            errors.append(
                f"{evaluation_id}: "
                f"Unverified model evaluation field: {field}."
            )

    return errors


# =========================================================
# HUMAN EVALUATION INTEGRITY
# =========================================================

def validate_human_evaluation(record):

    errors = []

    evaluation_id = record["evaluation_id"]

    human = record["human_evaluation"]

    if human["status"] != "pending":

        errors.append(
            f"{evaluation_id}: "
            "Human evaluation must remain pending."
        )

    if human["review_references"]:

        errors.append(
            f"{evaluation_id}: "
            "Unexpected human review references."
        )

    if human["completed_review_count"] != 0:

        errors.append(
            f"{evaluation_id}: "
            "Unverified completed human reviews."
        )

    if human["mean_rating"] is not None:

        errors.append(
            f"{evaluation_id}: "
            "Unverified human rating."
        )

    if human["language_review_completed"]:

        errors.append(
            f"{evaluation_id}: "
            "Language review has not been performed."
        )

    if human["expert_review_completed"]:

        errors.append(
            f"{evaluation_id}: "
            "Expert review has not been performed."
        )

    return errors


# =========================================================
# EVALUATION SUMMARY VALIDATION
# =========================================================

def validate_evaluation_summary(record):

    errors = []

    evaluation_id = record["evaluation_id"]

    summary = record["evaluation_summary"]

    automated = record["automated_evaluation"]

    status_mapping = {
        "passed": "technical_only",
        "failed": "technical_failed",
        "not_applicable": "pending"
    }

    expected_status = status_mapping[
        automated["status"]
    ]

    if summary["evaluation_status"] != expected_status:

        errors.append(
            f"{evaluation_id}: "
            "Evaluation summary status mismatch."
        )

    if not summary["technical_evaluation_completed"]:

        errors.append(
            f"{evaluation_id}: "
            "Technical evaluation completion mismatch."
        )

    if summary["model_evaluation_completed"]:

        errors.append(
            f"{evaluation_id}: "
            "Model evaluation is not completed."
        )

    if summary["human_evaluation_completed"]:

        errors.append(
            f"{evaluation_id}: "
            "Human evaluation is not completed."
        )

    if summary["overall_quality_score"] is not None:

        errors.append(
            f"{evaluation_id}: "
            "Overall XAI quality score is unavailable."
        )

    return errors


# =========================================================
# PROVENANCE VALIDATION
# =========================================================

def validate_provenance(record, explanation_index):

    errors = []

    evaluation_id = record["evaluation_id"]

    provenance = record["provenance"]

    expected_fields = {
        "contract_version": CONTRACT_VERSION,

        "evaluation_method_version": METHOD_VERSION,

        "source_datasets": ["DS05", "DS06", "DS07"],

        "evaluation_origin":
            "automated_synthetic_evaluation"
    }

    for field, expected in expected_fields.items():

        if provenance[field] != expected:

            errors.append(
                f"{evaluation_id}: "
                f"Evaluation provenance mismatch: {field}."
            )

    explanation = explanation_index.get(
        record["explanation_id"]
    )

    if explanation is not None:

        expected_version = explanation[
            "provenance"
        ]["contract_version"]

        if provenance[
            "explanation_contract_version"
        ] != expected_version:

            errors.append(
                f"{evaluation_id}: "
                "Explanation contract version mismatch."
            )

    if record["data_origin"] != "synthetic":

        errors.append(
            f"{evaluation_id}: "
            "Only synthetic records are supported."
        )

    return errors


# =========================================================
# SOURCE CONSISTENCY
# =========================================================

def validate_source_consistency(records, sources):

    errors = []

    expected_records = build_dataset(sources)

    expected_index = {
        record["evaluation_id"]: record
        for record in expected_records
    }

    for record in records:

        evaluation_id = record["evaluation_id"]

        expected = expected_index.get(evaluation_id)

        if expected is None:

            errors.append(
                f"{evaluation_id}: "
                "Unexpected evaluation record."
            )

            continue

        for field, value in expected.items():

            if record.get(field) != value:

                errors.append(
                    f"{evaluation_id}: "
                    f"Source consistency mismatch in '{field}'."
                )

    return errors


# =========================================================
# MAIN VALIDATION PIPELINE
# =========================================================

def main():

    print("=" * 60)

    print("C4 - EXPLANATION EVALUATION VALIDATION")

    print("=" * 60)

    previous_result = validate_explainability()

    if previous_result != 0:

        print(
            "\nPrevious dataset validation failed."
        )

        return 1

    try:

        records = load_jsonl(DATASET_PATH)

        sources = load_sources()

        explanation_index = {
            record["explanation_id"]: record
            for record in sources["explanations"]
        }

        errors = validate_schema(records)

        if not errors:

            errors.extend(
                validate_structure(
                    records,
                    explanation_index
                )
            )

            for record in records:

                errors.extend(
                    validate_relationships(
                        record,
                        explanation_index
                    )
                )

                errors.extend(
                    validate_automated_evaluation(record)
                )

                errors.extend(
                    validate_model_evaluation(record)
                )

                errors.extend(
                    validate_human_evaluation(record)
                )

                errors.extend(
                    validate_evaluation_summary(record)
                )

                errors.extend(
                    validate_provenance(
                        record,
                        explanation_index
                    )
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
            "\nEXPLANATION EVALUATION VALIDATION FAILED"
        )

        for error in errors:

            print(f" - {error}")

        print(f"\nTotal errors: {len(errors)}")

        return 1

    print(
        "\nEXPLANATION EVALUATION VALIDATION PASSED"
    )

    print("\nEXPLANATION EVALUATION DATASET SUMMARY")

    print("-" * 60)

    print_summary(records)

    print(f"\nContract version: {CONTRACT_VERSION}")

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
