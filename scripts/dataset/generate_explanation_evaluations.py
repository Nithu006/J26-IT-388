
import json
import re

from collections import Counter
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

PREDICTION_PATH = DATA_DIR / "longitudinal_predictions.jsonl"

EXPLANATION_PATH = DATA_DIR / "explainability_references.jsonl"

OUTPUT_PATH = DATA_DIR / "explanation_evaluations.jsonl"

CONTRACT_VERSION = "evaluation-v0.1.0"

METHOD_VERSION = "technical-checks-v0.1.0"

TARGET_NAME = "overall_risk_score"

LANGUAGES = ["en", "si", "ta"]

MODALITY_DATASETS = {
    "text": "DS02",
    "image": "DS03",
    "behavior": "DS04"
}

IDENTITY_FIELDS = [
    "participant_id",
    "fusion_id",
    "window_id"
]

CHECK_DEFINITIONS = {
    "AC01": "Prediction identity consistency",
    "AC02": "Prediction target score consistency",
    "AC03": "Evidence reference integrity",
    "AC04": "Modality availability consistency",
    "AC05": "Historical prediction reference consistency",
    "AC06": "Temporal numerical consistency",
    "AC07": "Missing prediction handling",
    "AC08": "Multilingual field completeness",
    "AC09": "Multilingual numerical consistency",
    "AC10": "Attribution and synthetic provenance integrity"
}


# =========================================================
# SOURCE LOADING
# =========================================================

def load_sources():

    return {
        "fusion_records": load_jsonl(FUSION_PATH),
        "predictions": load_jsonl(PREDICTION_PATH),
        "explanations": load_jsonl(EXPLANATION_PATH)
    }


def build_unique_index(records, key):

    index = {}

    for record in records:

        identifier = record[key]

        if identifier in index:

            raise ValueError(
                f"Duplicate {key}: {identifier}"
            )

        index[identifier] = record

    return index


# =========================================================
# CHECK RESULT CONSTRUCTION
# =========================================================

def make_check(
    check_id,
    condition,
    passed_details,
    failed_details
):

    return {
        "check_id": check_id,
        "criterion": CHECK_DEFINITIONS[check_id],
        "status": "passed" if condition else "failed",
        "details": (
            passed_details
            if condition
            else failed_details
        )
    }


def not_applicable(check_id, reason):

    return {
        "check_id": check_id,
        "criterion": CHECK_DEFINITIONS[check_id],
        "status": "not_applicable",
        "details": reason
    }


# =========================================================
# AC01 - PREDICTION IDENTITY
# =========================================================

def check_identity(explanation, prediction, fusion):

    expected_explanation_id = (
        "EXP" + prediction["prediction_id"][3:]
    )

    valid = (
        explanation["explanation_id"]
        == expected_explanation_id
        and explanation["prediction_id"]
        == prediction["prediction_id"]
        and all(
            explanation[field]
            == prediction[field]
            == fusion[field]
            for field in IDENTITY_FIELDS
        )
    )

    return make_check(
        "AC01",
        valid,
        "Prediction and fusion identities are consistent.",
        "Prediction or fusion identity mismatch."
    )


# =========================================================
# AC02 - TARGET SCORE
# =========================================================

def check_target_score(explanation, prediction):

    target = explanation["target_information"]

    model = prediction["model_information"]

    valid = (
        target["target_name"] == TARGET_NAME
        and target["target_score"]
        == prediction["scores"][TARGET_NAME]
        and target["prediction_origin"]
        == model["prediction_origin"]
        and target["score_definition_version"]
        == model["score_definition_version"]
    )

    return make_check(
        "AC02",
        valid,
        "Target score and definition match DS06.",
        "Target score or definition mismatch."
    )


# =========================================================
# AC03 - EVIDENCE REFERENCE INTEGRITY
# =========================================================

def check_evidence_references(explanation, fusion):

    references = explanation["evidence_references"]

    valid = (
        references["reference_level"]
        == "fusion_modality"
    )

    for modality, dataset_id in MODALITY_DATASETS.items():

        reference = references[modality]

        valid = valid and (
            reference["source_dataset"] == dataset_id
            and reference["source_record_id"]
            == fusion["fusion_id"]
            and reference["source_pointer"]
            == f"/modalities/{modality}"
            and modality in fusion["modalities"]
        )

    return make_check(
        "AC03",
        valid,
        "All modality references resolve to DS05.",
        "One or more evidence references are invalid."
    )


# =========================================================
# AC04 - MODALITY AVAILABILITY
# =========================================================

def check_modality_availability(
    explanation,
    prediction,
    fusion
):

    references = explanation["evidence_references"]

    prediction_mask = prediction[
        "input_information"
    ]["available_modality_mask"]

    valid = all(
        references[modality]["available"]
        == bool(fusion["modality_mask"][modality])
        and prediction_mask[modality]
        == fusion["modality_mask"][modality]
        for modality in MODALITY_DATASETS
    )

    return make_check(
        "AC04",
        valid,
        "Modality availability matches DS05 and DS06.",
        "Modality availability is inconsistent."
    )


# =========================================================
# HISTORICAL SOURCE RESOLUTION
# =========================================================

def find_previous_prediction(
    prediction,
    participant_history
):

    current_cutoff = parse_datetime(
        prediction["prediction_cutoff"]
    )

    earlier = [
        record
        for record in participant_history
        if (
            record["participant_id"]
            == prediction["participant_id"]
            and record["prediction_status"] == "generated"
            and parse_datetime(
                record["prediction_cutoff"]
            ) < current_cutoff
        )
    ]

    if not earlier:

        return None

    return max(
        earlier,
        key=lambda record: parse_datetime(
            record["prediction_cutoff"]
        )
    )


def scores_are_comparable(current, previous):

    fields = [
        "model_name",
        "model_version",
        "prediction_origin",
        "score_definition_version"
    ]

    return all(
        current["model_information"][field]
        == previous["model_information"][field]
        for field in fields
    )


# =========================================================
# AC05 - HISTORICAL REFERENCE
# =========================================================

def check_historical_reference(
    explanation,
    prediction,
    previous
):

    expected_id = (
        previous["prediction_id"]
        if previous is not None
        else None
    )

    temporal = explanation["temporal_explanation"]

    longitudinal = prediction[
        "longitudinal_information"
    ]

    valid = (
        temporal["previous_prediction_id"]
        == expected_id
        and longitudinal[
            "previous_valid_prediction_id"
        ] == expected_id
    )

    return make_check(
        "AC05",
        valid,
        "Historical reference matches earlier participant records.",
        "Historical reference is missing or incorrect."
    )


# =========================================================
# AC06 - TEMPORAL NUMERICAL CONSISTENCY
# =========================================================

def check_temporal_consistency(
    explanation,
    prediction,
    previous
):

    temporal = explanation["temporal_explanation"]

    current_score = prediction["scores"][TARGET_NAME]

    previous_score = (
        previous["scores"][TARGET_NAME]
        if previous is not None
        else None
    )

    expected_days = None

    if previous is not None:

        current_cutoff = parse_datetime(
            prediction["prediction_cutoff"]
        )

        previous_cutoff = parse_datetime(
            previous["prediction_cutoff"]
        )

        expected_days = round(
            (
                current_cutoff - previous_cutoff
            ).total_seconds() / 86400,
            6
        )

    base_valid = (
        temporal["current_score"] == current_score
        and temporal["previous_score"] == previous_score
        and temporal["elapsed_days"] == expected_days
    )

    expected_change = None

    expected_direction = "unavailable"

    if current_score is None:

        expected_status = "current_prediction_unavailable"

    elif previous is None:

        expected_status = "no_previous_prediction"

    elif (
        previous_score is None
        or not scores_are_comparable(prediction, previous)
    ):

        expected_status = "incompatible_scores"

    else:

        expected_status = "available"

        expected_change = round(
            current_score - previous_score,
            6
        )

        if expected_change > 0:

            expected_direction = "increase"

        elif expected_change < 0:

            expected_direction = "decrease"

        else:

            expected_direction = "unchanged"

    valid = (
        base_valid
        and temporal["comparison_status"]
        == expected_status
        and temporal["score_change"]
        == expected_change
        and temporal["change_direction"]
        == expected_direction
    )

    return make_check(
        "AC06",
        valid,
        "Temporal values match independently calculated results.",
        "Temporal score, elapsed time or direction mismatch."
    )


# =========================================================
# AC07 - MISSING PREDICTION HANDLING
# =========================================================

def check_missing_prediction(explanation, prediction):

    if prediction["prediction_status"] == "generated":

        return not_applicable(
            "AC07",
            "Current prediction is available."
        )

    temporal = explanation["temporal_explanation"]

    descriptions = explanation[
        "human_readable_explanation"
    ]

    expected_messages = {
        "en": "No numerical prediction is available",
        "si": "සංඛ්‍යාත්මක පුරෝකථනයක් නොමැත",
        "ta": "எண்ணியல் கணிப்பு கிடைக்கவில்லை"
    }

    valid = (
        explanation["explanation_status"]
        == "prediction_unavailable"
        and explanation["target_information"][
            "target_score"
        ] is None
        and temporal["current_score"] is None
        and temporal["score_change"] is None
        and temporal["change_direction"] == "unavailable"
        and all(
            expected_messages[language]
            in descriptions[language]
            for language in LANGUAGES
        )
    )

    return make_check(
        "AC07",
        valid,
        "Missing prediction remains null and is disclosed.",
        "Missing prediction is incorrectly represented."
    )


# =========================================================
# AC08 - MULTILINGUAL COMPLETENESS
# =========================================================

def check_language_completeness(explanation):

    descriptions = explanation[
        "human_readable_explanation"
    ]

    valid = all(
        isinstance(descriptions.get(language), str)
        and bool(descriptions[language].strip())
        for language in LANGUAGES
    )

    return make_check(
        "AC08",
        valid,
        "English, Sinhala and Tamil descriptions exist.",
        "One or more language descriptions are missing."
    )


# =========================================================
# AC09 - MULTILINGUAL NUMERICAL CONSISTENCY
# =========================================================

def extract_numbers(text):

    return re.findall(
        r"(?<![0-9.])[+-]?[0-9]+(?:\.[0-9]+)?",
        text
    )


def check_language_numbers(explanation, prediction):

    current_score = prediction["scores"][TARGET_NAME]

    descriptions = explanation[
        "human_readable_explanation"
    ]

    if current_score is None:

        return not_applicable(
            "AC09",
            "No numerical prediction is available."
        )

    temporal = explanation["temporal_explanation"]

    expected_numbers = [
        f"{current_score:.2f}"
    ]

    if temporal["comparison_status"] == "available":

        expected_numbers.extend([
            f"{temporal['previous_score']:.2f}",
            f"{temporal['elapsed_days']:g}",
            f"{temporal['score_change']:+.2f}"
        ])

    expected_counter = Counter(expected_numbers)

    valid = all(
        Counter(
            extract_numbers(descriptions[language])
        ) == expected_counter
        for language in LANGUAGES
    )

    return make_check(
        "AC09",
        valid,
        "All languages preserve expected numerical values.",
        "Numerical values differ across explanation languages."
    )


# =========================================================
# AC10 - ATTRIBUTION AND PROVENANCE
# =========================================================

def check_attribution_integrity(
    explanation,
    prediction,
    fusion
):

    attribution = explanation["attribution_information"]

    provenance = explanation["provenance"]

    model = prediction["model_information"]

    references = explanation["evidence_references"]

    quality = explanation["explanation_quality"]

    descriptions = explanation[
        "human_readable_explanation"
    ]

    generated = (
        prediction["prediction_status"] == "generated"
    )

    expected_status = (
        "reference_only"
        if generated
        else "prediction_unavailable"
    )

    expected_attribution_status = (
        "not_computed"
        if generated
        else "prediction_unavailable"
    )

    required_disclosures = {
        "en": [
            "synthetic development data",
            "Actual model attribution is unavailable",
            "not a clinical assessment"
        ],
        "si": [
            "කෘත්‍රිම",
            "දායකත්ව",
            "සායනික ඇගයීමක් නොවේ"
        ],
        "ta": [
            "செயற்கைத் தரவு",
            "பங்களிப்பு",
            "மருத்துவ மதிப்பீடு அல்ல"
        ]
    }

    valid = (
        explanation["data_origin"] == "synthetic"
        and prediction["data_origin"] == "synthetic"
        and fusion["data_origin"] == "synthetic"
        and explanation["explanation_status"]
        == expected_status
        and attribution["available"] is False
        and attribution["status"]
        == expected_attribution_status
        and attribution["method"] is None
        and attribution["items"] == []
        and attribution["is_actual_model_attribution"] is False
        and provenance["model_name"] == model["model_name"]
        and provenance["model_version"] == model["model_version"]
        and provenance["explanation_origin"]
        == "synthetic_reference"
        and provenance["is_model_explanation"] is False
        and provenance["is_trained_model"] is False
        and model["is_trained_model"] is False
        and model["prediction_origin"] == "simulated"
        and explanation["is_clinical_assessment"] is False
        and descriptions["is_causal_explanation"] is False
        and descriptions["translation_reviewed"] is False
        and quality["faithfulness_score"] is None
        and quality["stability_score"] is None
        and quality["human_review_status"] == "pending"
        and quality["expert_review_status"] == "pending"
        and all(
            references[modality]["usage_verified"] is False
            for modality in MODALITY_DATASETS
        )
        and all(
            all(
                phrase in descriptions[language]
                for phrase in required_disclosures[language]
            )
            for language in LANGUAGES
        )
    )

    return make_check(
        "AC10",
        valid,
        "Synthetic origin and attribution limitations are preserved.",
        "Unsupported attribution or provenance claim detected."
    )


# =========================================================
# AUTOMATED EVALUATION
# =========================================================

def summarize_checks(checks):

    counts = Counter(
        check["status"]
        for check in checks
    )

    passed = counts["passed"]

    failed = counts["failed"]

    not_applicable_count = counts["not_applicable"]

    applicable = passed + failed

    score = (
        round(passed / applicable, 6)
        if applicable > 0
        else None
    )

    if applicable == 0:

        status = "not_applicable"

    elif failed > 0:

        status = "failed"

    else:

        status = "passed"

    return {
        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": passed,
        "failed_checks": failed,
        "not_applicable_checks": not_applicable_count,
        "applicable_checks": applicable,
        "technical_consistency_score": score,
        "status": status
    }


def evaluate_automatically(
    explanation,
    prediction,
    fusion,
    participant_history
):

    previous = find_previous_prediction(
        prediction,
        participant_history
    )

    checks = [
        check_identity(
            explanation, prediction, fusion
        ),

        check_target_score(
            explanation, prediction
        ),

        check_evidence_references(
            explanation, fusion
        ),

        check_modality_availability(
            explanation, prediction, fusion
        ),

        check_historical_reference(
            explanation, prediction, previous
        ),

        check_temporal_consistency(
            explanation, prediction, previous
        ),

        check_missing_prediction(
            explanation, prediction
        ),

        check_language_completeness(
            explanation
        ),

        check_language_numbers(
            explanation, prediction
        ),

        check_attribution_integrity(
            explanation, prediction, fusion
        )
    ]

    return summarize_checks(checks)


# =========================================================
# MODEL-BASED EVALUATION PLACEHOLDER
# =========================================================

def build_model_evaluation():

    return {
        "status": "not_available",
        "comprehensiveness": None,
        "sufficiency": None,
        "stability_score": None,
        "attribution_completeness_error": None,
        "evaluation_protocol_id": None,
        "actual_model_evaluated": False
    }


# =========================================================
# HUMAN EVALUATION PLACEHOLDER
# =========================================================

def build_human_evaluation():

    return {
        "status": "pending",
        "review_references": [],
        "completed_review_count": 0,
        "mean_rating": None,
        "language_review_completed": False,
        "expert_review_completed": False
    }


# =========================================================
# BUILD EVALUATION RECORD
# =========================================================

def build_evaluation_record(
    explanation,
    prediction,
    fusion,
    participant_history
):

    automated = evaluate_automatically(
        explanation,
        prediction,
        fusion,
        participant_history
    )

    explanation_id = explanation["explanation_id"]

    evaluation_id = "EVAL" + explanation_id[3:]

    if automated["status"] == "passed":

        evaluation_status = "technical_only"

    elif automated["status"] == "failed":

        evaluation_status = "technical_failed"

    else:

        evaluation_status = "pending"

    return {
        "evaluation_id": evaluation_id,

        "explanation_id": explanation_id,

        "prediction_id": explanation["prediction_id"],

        "participant_id": explanation["participant_id"],

        "fusion_id": explanation["fusion_id"],

        "window_id": explanation["window_id"],

        "automated_evaluation": automated,

        "model_based_evaluation": build_model_evaluation(),

        "human_evaluation": build_human_evaluation(),

        "evaluation_summary": {
            "evaluation_status": evaluation_status,

            "technical_evaluation_completed": True,

            "model_evaluation_completed": False,

            "human_evaluation_completed": False,

            "overall_quality_score": None,

            "is_clinically_validated": False
        },

        "provenance": {
            "contract_version": CONTRACT_VERSION,

            "evaluation_method_version": METHOD_VERSION,

            "source_datasets": ["DS05", "DS06", "DS07"],

            "evaluation_origin":
                "automated_synthetic_evaluation",

            "explanation_contract_version":
                explanation["provenance"]["contract_version"]
        },

        "data_origin": "synthetic",

        "is_clinical_assessment": False
    }


# =========================================================
# BUILD COMPLETE DATASET
# =========================================================

def build_dataset(sources):

    predictions = sources["predictions"]

    fusion_records = sources["fusion_records"]

    explanations = sources["explanations"]

    prediction_index = build_unique_index(
        predictions,
        "prediction_id"
    )

    fusion_index = build_unique_index(
        fusion_records,
        "fusion_id"
    )

    build_unique_index(
        explanations,
        "explanation_id"
    )

    histories = {}

    for prediction in predictions:

        participant_id = prediction["participant_id"]

        histories.setdefault(
            participant_id, []
        ).append(prediction)

    records = []

    for explanation in explanations:

        prediction = prediction_index.get(
            explanation["prediction_id"]
        )

        fusion = fusion_index.get(
            explanation["fusion_id"]
        )

        if prediction is None or fusion is None:

            raise ValueError(
                f"{explanation['explanation_id']}: "
                "Missing source prediction or fusion record."
            )

        if any(
            source["data_origin"] != "synthetic"
            for source in [
                explanation,
                prediction,
                fusion
            ]
        ):

            raise ValueError(
                "Current evaluator supports synthetic data only."
            )

        participant_history = histories[
            prediction["participant_id"]
        ]

        records.append(
            build_evaluation_record(
                explanation,
                prediction,
                fusion,
                participant_history
            )
        )

    return records


# =========================================================
# DATASET SUMMARY
# =========================================================

def print_summary(records):

    print(f"Total evaluation records: {len(records)}")

    participants = {
        record["participant_id"]
        for record in records
    }

    print(f"Total participants: {len(participants)}")

    statuses = Counter(
        record["evaluation_summary"]["evaluation_status"]
        for record in records
    )

    print("\nEvaluation status:")

    for status, count in sorted(statuses.items()):

        print(f"  {status}: {count}")

    all_checks = [
        check
        for record in records
        for check in record[
            "automated_evaluation"
        ]["checks"]
    ]

    check_counts = Counter(
        check["status"]
        for check in all_checks
    )

    print("\nAutomated evaluation checks:")

    print(f"  Total: {len(all_checks)}")

    print(f"  Passed: {check_counts['passed']}")

    print(f"  Failed: {check_counts['failed']}")

    print(
        f"  Not applicable: "
        f"{check_counts['not_applicable']}"
    )

    applicable = (
        check_counts["passed"]
        + check_counts["failed"]
    )

    print(f"  Applicable: {applicable}")

    if applicable > 0:

        score = (
            check_counts["passed"] / applicable
        )

        print(
            f"\nTechnical consistency rate: "
            f"{score:.2%}"
        )

    print("\nResults by evaluation criterion:")

    for check_id, criterion in CHECK_DEFINITIONS.items():

        results = Counter(
            check["status"]
            for check in all_checks
            if check["check_id"] == check_id
        )

        print(f"  {check_id} - {criterion}")

        print(
            f"    Passed: {results['passed']}, "
            f"Failed: {results['failed']}, "
            f"N/A: {results['not_applicable']}"
        )

    model_count = sum(
        record["model_based_evaluation"][
            "actual_model_evaluated"
        ]
        for record in records
    )

    human_count = sum(
        record["human_evaluation"][
            "completed_review_count"
        ]
        for record in records
    )

    print(f"\nActual model evaluations: {model_count}")

    print(f"Completed human reviews: {human_count}")

    print("Overall XAI quality score: not available")

    print("Clinical validation: false")


# =========================================================
# MAIN GENERATION PIPELINE
# =========================================================

def main():

    print("=" * 60)

    print("C4 - EXPLANATION EVALUATION GENERATION")

    print("=" * 60)

    sources = load_sources()

    records = build_dataset(sources)

    if not records:

        raise ValueError(
            "No evaluation records generated."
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
