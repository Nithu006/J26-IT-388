
import json

from collections import Counter
from pathlib import Path

from generate_multimodal_fusion import load_jsonl


# =========================================================
# CONFIGURATION
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "synthetic"

OUTPUT_PATH = DATA_DIR / "decision_support_evaluations.jsonl"

CONTRACT_VERSION = "decision-support-v0.1.0"

POLICY_VERSION = "research-preview-v0.1.0"

LANGUAGES = ["en", "si", "ta"]

MODALITIES = ["text", "image", "behavior"]

SOURCE_FILES = {
    "fusion": "multimodal_fusion.jsonl",
    "predictions": "longitudinal_predictions.jsonl",
    "explanations": "explainability_references.jsonl",
    "evaluations": "explanation_evaluations.jsonl"
}


# =========================================================
# SOURCE LOADING
# =========================================================

def load_sources():

    return {
        key: load_jsonl(DATA_DIR / filename)
        for key, filename in SOURCE_FILES.items()
    }


def build_index(records, key):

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
# SOURCE RELATIONSHIP VALIDATION
# =========================================================

def verify_sources(
    fusion,
    prediction,
    explanation,
    evaluation
):

    records = [
        fusion,
        prediction,
        explanation,
        evaluation
    ]

    for record in records:

        if record["data_origin"] != "synthetic":

            raise ValueError(
                "DS09 currently supports synthetic data only."
            )

        if record["is_clinical_assessment"] is not False:

            raise ValueError(
                "Unexpected clinical assessment claim."
            )

    for field in [
        "participant_id",
        "fusion_id",
        "window_id"
    ]:

        values = {
            record[field]
            for record in records
        }

        if len(values) != 1:

            raise ValueError(
                f"Source relationship mismatch: {field}"
            )

    if not (
        prediction["prediction_id"]
        == explanation["prediction_id"]
        == evaluation["prediction_id"]
    ):

        raise ValueError(
            "Prediction reference mismatch."
        )

    if (
        explanation["explanation_id"]
        != evaluation["explanation_id"]
    ):

        raise ValueError(
            "Explanation reference mismatch."
        )

    model = prediction["model_information"]

    if (
        model["prediction_origin"] != "simulated"
        or model["is_trained_model"] is not False
    ):

        raise ValueError(
            "Unsupported prediction origin."
        )

    if prediction["uncertainty"]["is_calibrated"]:

        raise ValueError(
            "Calibrated uncertainty is unsupported."
        )

    if prediction["input_information"][
        "modality_usage_verified"
    ]:

        raise ValueError(
            "Unexpected verified modality usage."
        )

    if explanation["attribution_information"]["available"]:

        raise ValueError(
            "Actual attribution is unsupported."
        )

    summary = evaluation["evaluation_summary"]

    if (
        summary["model_evaluation_completed"]
        or summary["human_evaluation_completed"]
        or summary["is_clinically_validated"]
    ):

        raise ValueError(
            "Unsupported evaluation completion claim."
        )


# =========================================================
# PREDICTION CONTEXT
# =========================================================

def build_prediction_context(prediction):

    model = prediction["model_information"]

    uncertainty = prediction["uncertainty"]

    return {
        "prediction_status":
            prediction["prediction_status"],

        "overall_risk_score":
            prediction["scores"]["overall_risk_score"],

        "prediction_origin":
            model["prediction_origin"],

        "uncertainty_available":
            uncertainty["available"],

        "uncertainty_score":
            uncertainty["uncertainty_score"],

        "uncertainty_calibrated":
            uncertainty["is_calibrated"],

        "is_trained_model":
            model["is_trained_model"]
    }


# =========================================================
# TEMPORAL CONTEXT
# =========================================================

def build_temporal_context(explanation):

    temporal = explanation["temporal_explanation"]

    return {
        "comparison_status":
            temporal["comparison_status"],

        "previous_prediction_id":
            temporal["previous_prediction_id"],

        "previous_score":
            temporal["previous_score"],

        "score_change":
            temporal["score_change"],

        "elapsed_days":
            temporal["elapsed_days"],

        "change_direction":
            temporal["change_direction"]
    }


# =========================================================
# EVIDENCE CONTEXT
# =========================================================

def build_evidence_context(fusion, prediction):

    mask = fusion["modality_mask"]

    quality = prediction["data_quality"]

    input_information = prediction["input_information"]

    if mask != input_information[
        "available_modality_mask"
    ]:

        raise ValueError(
            "Fusion and prediction modality masks differ."
        )

    count = sum(mask[modality] for modality in MODALITIES)

    if count != quality["available_modality_count"]:

        raise ValueError(
            "Available modality count mismatch."
        )

    expected_status = (
        "complete" if count == 3
        else "unavailable" if count == 0
        else "partial"
    )

    if quality["availability_status"] != expected_status:

        raise ValueError(
            "Modality availability status mismatch."
        )

    return {
        "modality_mask": dict(mask),

        "available_modality_count": count,

        "availability_status":
            quality["availability_status"],

        "behavior_coverage_ratio":
            quality["behavior_coverage_ratio"],

        "modality_usage_verified":
            input_information["modality_usage_verified"]
    }


# =========================================================
# EXPLANATION CONTEXT
# =========================================================

def build_explanation_context(
    explanation,
    evaluation
):

    automated = evaluation["automated_evaluation"]

    summary = evaluation["evaluation_summary"]

    descriptions = explanation[
        "human_readable_explanation"
    ]

    available_languages = [
        language
        for language in LANGUAGES
        if (
            isinstance(descriptions.get(language), str)
            and descriptions[language].strip()
        )
    ]

    return {
        "explanation_status":
            explanation["explanation_status"],

        "technical_evaluation_status":
            automated["status"],

        "technical_consistency_score":
            automated["technical_consistency_score"],

        "actual_attribution_available":
            explanation["attribution_information"][
                "available"
            ],

        "model_evaluation_completed":
            summary["model_evaluation_completed"],

        "human_evaluation_completed":
            summary["human_evaluation_completed"],

        "available_languages":
            available_languages
    }


# =========================================================
# RESEARCH PRESENTATION STATUS
# =========================================================

def determine_presentation_status(
    prediction_context,
    explanation_context
):

    technical_status = explanation_context[
        "technical_evaluation_status"
    ]

    if technical_status != "passed":

        return "technical_issue"

    if prediction_context[
        "prediction_status"
    ] != "generated":

        return "prediction_unavailable"

    return "research_preview_available"


# =========================================================
# INFORMATION FLAGS
# =========================================================

def build_information_flags(
    prediction_context,
    temporal_context,
    evidence_context,
    explanation_context
):

    flags = [
        "synthetic_data",
        "simulated_prediction",
        "human_review_pending",
        "expert_review_pending",
        "not_clinically_validated"
    ]

    if prediction_context[
        "prediction_status"
    ] != "generated":

        flags.append(
            "prediction_unavailable"
        )

    availability = evidence_context[
        "availability_status"
    ]

    if availability == "partial":

        flags.append(
            "partial_modality_availability"
        )

    elif availability == "unavailable":

        flags.append(
            "no_modalities_available"
        )

    if temporal_context[
        "comparison_status"
    ] != "available":

        flags.append(
            "temporal_comparison_unavailable"
        )

    if not prediction_context[
        "uncertainty_available"
    ]:

        flags.append(
            "uncertainty_unavailable"
        )

    elif not prediction_context[
        "uncertainty_calibrated"
    ]:

        flags.append(
            "uncertainty_not_calibrated"
        )

    if not explanation_context[
        "actual_attribution_available"
    ]:

        flags.append(
            "actual_attribution_unavailable"
        )

    technical_status = explanation_context[
        "technical_evaluation_status"
    ]

    if technical_status == "failed":

        flags.append(
            "technical_evaluation_failed"
        )

    elif technical_status == "not_applicable":

        flags.append(
            "technical_evaluation_not_applicable"
        )

    return sorted(set(flags))


# =========================================================
# REVIEW INFORMATION
# =========================================================

def build_review_information(
    prediction_context,
    temporal_context,
    evidence_context,
    explanation_context
):

    return {
        "presentation_status":
            determine_presentation_status(
                prediction_context,
                explanation_context
            ),

        "information_flags":
            build_information_flags(
                prediction_context,
                temporal_context,
                evidence_context,
                explanation_context
            ),

        "review_status": "pending",

        "reviewer_id": None,

        "reviewed_at": None,

        "requires_human_review": True,

        "clinical_recommendation": None,

        "clinical_action_authorized": False
    }


# =========================================================
# FUTURE HUMAN EVALUATION
# =========================================================

def build_evaluation_information():

    return {
        "evaluation_status": "pending",

        "clarity_rating": None,

        "usefulness_rating": None,

        "interpretation_accuracy": None,

        "task_completion_time_seconds": None,

        "reviewer_feedback": None,

        "actual_user_evaluation_completed": False
    }


# =========================================================
# BUILD DECISION SUPPORT RECORD
# =========================================================

def build_record(
    fusion,
    prediction,
    explanation,
    evaluation
):

    verify_sources(
        fusion,
        prediction,
        explanation,
        evaluation
    )

    prediction_context = build_prediction_context(
        prediction
    )

    temporal_context = build_temporal_context(
        explanation
    )

    evidence_context = build_evidence_context(
        fusion,
        prediction
    )

    explanation_context = build_explanation_context(
        explanation,
        evaluation
    )

    evaluation_id = evaluation["evaluation_id"]

    return {
        "decision_support_id":
            "DSP" + evaluation_id[4:],

        "evaluation_id":
            evaluation_id,

        "explanation_id":
            explanation["explanation_id"],

        "prediction_id":
            prediction["prediction_id"],

        "participant_id":
            prediction["participant_id"],

        "fusion_id":
            fusion["fusion_id"],

        "window_id":
            prediction["window_id"],

        "prediction_context":
            prediction_context,

        "temporal_context":
            temporal_context,

        "evidence_context":
            evidence_context,

        "explanation_context":
            explanation_context,

        "review_information":
            build_review_information(
                prediction_context,
                temporal_context,
                evidence_context,
                explanation_context
            ),

        "evaluation_information":
            build_evaluation_information(),

        "provenance": {
            "contract_version": CONTRACT_VERSION,

            "presentation_policy_version":
                POLICY_VERSION,

            "source_datasets": [
                "DS05",
                "DS06",
                "DS07",
                "DS08"
            ],

            "evaluation_origin":
                "synthetic_research_fixture"
        },

        "data_origin": "synthetic",

        "is_clinical_assessment": False
    }


# =========================================================
# BUILD COMPLETE DATASET
# =========================================================

def build_dataset(sources):

    fusion_index = build_index(
        sources["fusion"],
        "fusion_id"
    )

    prediction_index = build_index(
        sources["predictions"],
        "prediction_id"
    )

    explanation_index = build_index(
        sources["explanations"],
        "explanation_id"
    )

    evaluation_index = build_index(
        sources["evaluations"],
        "evaluation_id"
    )

    if not evaluation_index:

        raise ValueError(
            "No source evaluations available."
        )

    records = []

    for evaluation in evaluation_index.values():

        try:

            fusion = fusion_index[
                evaluation["fusion_id"]
            ]

            prediction = prediction_index[
                evaluation["prediction_id"]
            ]

            explanation = explanation_index[
                evaluation["explanation_id"]
            ]

        except KeyError as error:

            raise ValueError(
                f"Missing source reference: {error}"
            ) from error

        records.append(
            build_record(
                fusion,
                prediction,
                explanation,
                evaluation
            )
        )

    return records


# =========================================================
# DATASET SUMMARY
# =========================================================

def print_summary(records):

    print(
        f"Total decision support records: {len(records)}"
    )

    participants = {
        record["participant_id"]
        for record in records
    }

    print(
        f"Total participants: {len(participants)}"
    )

    statuses = Counter(
        record["review_information"][
            "presentation_status"
        ]
        for record in records
    )

    print("\nPresentation status:")

    for status, count in sorted(statuses.items()):

        print(f"  {status}: {count}")

    temporal = Counter(
        record["temporal_context"][
            "comparison_status"
        ]
        for record in records
    )

    print("\nTemporal comparison status:")

    for status, count in sorted(temporal.items()):

        print(f"  {status}: {count}")

    flags = Counter(
        flag
        for record in records
        for flag in record["review_information"][
            "information_flags"
        ]
    )

    print("\nInformation flags:")

    for flag, count in sorted(flags.items()):

        print(f"  {flag}: {count}")

    completed_reviews = sum(
        record["review_information"][
            "review_status"
        ] == "completed"
        for record in records
    )

    actual_evaluations = sum(
        record["evaluation_information"][
            "actual_user_evaluation_completed"
        ]
        for record in records
    )

    authorized_actions = sum(
        record["review_information"][
            "clinical_action_authorized"
        ]
        for record in records
    )

    print(
        f"\nCompleted reviews: {completed_reviews}"
    )

    print(
        f"Actual user evaluations: {actual_evaluations}"
    )

    print(
        f"Authorized clinical actions: {authorized_actions}"
    )

    print("Clinical assessment: false")

    print(
        f"Contract version: {CONTRACT_VERSION}"
    )


# =========================================================
# MAIN GENERATION PIPELINE
# =========================================================

def main():

    print("=" * 60)

    print("C4 - DECISION SUPPORT DATASET GENERATION")

    print("=" * 60)

    sources = load_sources()

    records = build_dataset(sources)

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
