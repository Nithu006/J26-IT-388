
import json

from collections import Counter
from pathlib import Path

from generate_multimodal_fusion import load_jsonl


# =========================================================
# CONFIGURATION
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "synthetic"

FUSION_PATH = DATA_DIR / "multimodal_fusion.jsonl"

PREDICTION_PATH = DATA_DIR / "longitudinal_predictions.jsonl"

OUTPUT_PATH = DATA_DIR / "explainability_references.jsonl"

CONTRACT_VERSION = "explainability-v0.1.0"

TARGET_NAME = "overall_risk_score"

MODALITY_DATASETS = {
    "text": "DS02",
    "image": "DS03",
    "behavior": "DS04"
}


# =========================================================
# EVIDENCE REFERENCES
# =========================================================

def build_evidence_references(fusion):

    references = {}

    for modality, dataset_id in MODALITY_DATASETS.items():

        if modality not in fusion["modalities"]:

            raise ValueError(
                f"{fusion['fusion_id']}: "
                f"Missing modality section {modality}."
            )

        references[modality] = {
            "available": bool(
                fusion["modality_mask"][modality]
            ),

            "source_dataset": dataset_id,

            "source_record_id": fusion["fusion_id"],

            "source_pointer":
                f"/modalities/{modality}",

            "usage_verified": False
        }

    references["reference_level"] = "fusion_modality"

    return references


# =========================================================
# ATTRIBUTION INFORMATION
# =========================================================

def build_attribution_information(prediction):

    status = (
        "not_computed"
        if prediction["prediction_status"] == "generated"
        else "prediction_unavailable"
    )

    return {
        "available": False,
        "status": status,
        "method": None,
        "items": [],
        "is_actual_model_attribution": False
    }


# =========================================================
# SCORE COMPARABILITY
# =========================================================

def are_scores_comparable(current, previous):

    current_model = current["model_information"]

    previous_model = previous["model_information"]

    comparison_fields = [
        "model_name",
        "model_version",
        "prediction_origin",
        "score_definition_version"
    ]

    return all(
        current_model[field] == previous_model[field]
        for field in comparison_fields
    )


# =========================================================
# TEMPORAL EXPLANATION
# =========================================================

def build_temporal_explanation(
    prediction,
    prediction_index
):

    current_score = prediction["scores"][TARGET_NAME]

    longitudinal = prediction[
        "longitudinal_information"
    ]

    previous_id = longitudinal[
        "previous_valid_prediction_id"
    ]

    result = {
        "comparison_status": "no_previous_prediction",

        "previous_prediction_id": previous_id,

        "previous_score": None,

        "current_score": current_score,

        "score_change": None,

        "elapsed_days": None,

        "change_direction": "unavailable",

        "comparison_type":
            "descriptive_score_comparison"
    }

    previous = None

    if previous_id is not None:

        previous = prediction_index.get(previous_id)

        if previous is None:

            raise ValueError(
                f"Unknown previous prediction: {previous_id}"
            )

        if previous["participant_id"] != (
            prediction["participant_id"]
        ):

            raise ValueError(
                "Cross-participant prediction comparison."
            )

        if previous["prediction_status"] != "generated":

            raise ValueError(
                "Previous prediction is unavailable."
            )

        result["previous_score"] = (
            previous["scores"][TARGET_NAME]
        )

        result["elapsed_days"] = longitudinal[
            "days_since_previous_valid_prediction"
        ]

    if prediction["prediction_status"] != "generated":

        result["comparison_status"] = (
            "current_prediction_unavailable"
        )

        return result

    if previous is None:

        return result

    if not are_scores_comparable(prediction, previous):

        result["comparison_status"] = "incompatible_scores"

        return result

    previous_score = previous["scores"][TARGET_NAME]

    if current_score is None or previous_score is None:

        result["comparison_status"] = "incompatible_scores"

        return result

    change = round(
        current_score - previous_score,
        6
    )

    if change > 0:

        direction = "increase"

    elif change < 0:

        direction = "decrease"

    else:

        direction = "unchanged"

    result.update({
        "comparison_status": "available",
        "score_change": change,
        "change_direction": direction
    })

    return result


# =========================================================
# MULTILINGUAL TEMPLATE GENERATION
# =========================================================

def build_human_readable_explanation(
    prediction,
    temporal
):

    score = prediction["scores"][TARGET_NAME]

    status = temporal["comparison_status"]

    if prediction["prediction_status"] != "generated":

        en = (
            "No numerical prediction is available "
            "for this window. Missing predictions "
            "must not be interpreted as zero risk."
        )

        si = (
            "මෙම කාල පරාසය සඳහා සංඛ්‍යාත්මක "
            "පුරෝකථනයක් නොමැත. පුරෝකථනයක් "
            "නොමැති වීම අවදානම ශූන්‍ය බව "
            "අදහස් නොකරයි."
        )

        ta = (
            "இந்தக் காலப்பகுதிக்கான எண்ணியல் "
            "கணிப்பு கிடைக்கவில்லை. கணிப்பு "
            "இல்லாதது ஆபத்து பூஜ்ஜியம் "
            "என்பதைக் குறிக்காது."
        )

    else:

        en = (
            f"The simulated overall score is "
            f"{score:.2f}."
        )

        si = (
            f"කෘත්‍රිමව ජනනය කළ සමස්ත "
            f"ලකුණ {score:.2f} වේ."
        )

        ta = (
            f"உருவகப்படுத்தப்பட்ட ஒட்டுமொத்த "
            f"மதிப்பெண் {score:.2f} ஆகும்."
        )

        if status == "available":

            previous = temporal["previous_score"]

            change = temporal["score_change"]

            days = temporal["elapsed_days"]

            en += (
                f" The previous available score was "
                f"{previous:.2f}. The numerical change "
                f"is {change:+.2f} over {days:g} days."
            )

            si += (
                f" පෙර ලබාගත හැකි ලකුණ "
                f"{previous:.2f} විය. "
                f"දින {days:g} ක් තුළ සංඛ්‍යාත්මක "
                f"වෙනස {change:+.2f} වේ."
            )

            ta += (
                f" முந்தைய கிடைக்கக்கூடிய "
                f"மதிப்பெண் {previous:.2f}. "
                f"{days:g} நாட்களில் எண்ணியல் "
                f"மாற்றம் {change:+.2f} ஆகும்."
            )

        elif status == "no_previous_prediction":

            en += (
                " No earlier available prediction "
                "exists for comparison."
            )

            si += (
                " සංසන්දනය සඳහා පෙර ලබාගත "
                "හැකි පුරෝකථනයක් නොමැත."
            )

            ta += (
                " ஒப்பிடுவதற்கு முந்தைய "
                "கணிப்பு கிடைக்கவில்லை."
            )

        elif status == "incompatible_scores":

            en += (
                " Historical scores are not "
                "directly comparable."
            )

            si += (
                " පෙර ලකුණු සෘජුව "
                "සංසන්දනය කළ නොහැක."
            )

            ta += (
                " முந்தைய மதிப்பெண்களை "
                "நேரடியாக ஒப்பிட முடியாது."
            )

    en += (
        " This is synthetic development data. "
        "Actual model attribution is unavailable. "
        "This is not a clinical assessment."
    )

    si += (
        " මෙය සංවර්ධන කටයුතු සඳහා කෘත්‍රිම "
        "දත්ත වේ. සැබෑ ආකෘති දායකත්ව "
        "විශ්ලේෂණයක් නොමැත. "
        "මෙය සායනික ඇගයීමක් නොවේ."
    )

    ta += (
        " இது மேம்பாட்டிற்கான செயற்கைத் தரவு. "
        "உண்மையான மாதிரிப் பங்களிப்பு "
        "பகுப்பாய்வு கிடைக்கவில்லை. "
        "இது மருத்துவ மதிப்பீடு அல்ல."
    )

    return {
        "en": en,
        "si": si,
        "ta": ta,
        "generation_method": "deterministic_template",
        "translation_reviewed": False,
        "is_causal_explanation": False
    }


# =========================================================
# EXPLANATION RECORD
# =========================================================

def build_explanation_record(
    prediction,
    fusion,
    prediction_index
):

    if prediction["data_origin"] != "synthetic":

        raise ValueError(
            "Only synthetic predictions are supported."
        )

    if fusion["data_origin"] != "synthetic":

        raise ValueError(
            "Only synthetic fusion records are supported."
        )

    model = prediction["model_information"]

    if (
        model["prediction_origin"] != "simulated"
        or model["is_trained_model"]
    ):

        raise ValueError(
            "Unexpected prediction model provenance."
        )

    for field in [
        "participant_id",
        "fusion_id",
        "window_id"
    ]:

        if prediction[field] != fusion[field]:

            raise ValueError(
                f"Prediction/fusion mismatch: {field}"
            )

    prediction_id = prediction["prediction_id"]

    explanation_id = "EXP" + prediction_id[3:]

    status = (
        "reference_only"
        if prediction["prediction_status"] == "generated"
        else "prediction_unavailable"
    )

    temporal = build_temporal_explanation(
        prediction,
        prediction_index
    )

    return {
        "explanation_id": explanation_id,

        "prediction_id": prediction_id,

        "participant_id":
            prediction["participant_id"],

        "fusion_id":
            prediction["fusion_id"],

        "window_id":
            prediction["window_id"],

        "explanation_status": status,

        "target_information": {
            "target_name": TARGET_NAME,

            "target_score":
                prediction["scores"][TARGET_NAME],

            "prediction_origin":
                model["prediction_origin"],

            "score_definition_version":
                model["score_definition_version"]
        },

        "evidence_references":
            build_evidence_references(fusion),

        "attribution_information":
            build_attribution_information(prediction),

        "temporal_explanation": temporal,

        "human_readable_explanation":
            build_human_readable_explanation(
                prediction,
                temporal
            ),

        "explanation_quality": {
            "reference_validation_status": "pending",

            "faithfulness_score": None,

            "stability_score": None,

            "human_review_status": "pending",

            "expert_review_status": "pending"
        },

        "provenance": {
            "contract_version": CONTRACT_VERSION,

            "source_datasets": ["DS05", "DS06"],

            "model_name": model["model_name"],

            "model_version": model["model_version"],

            "explanation_origin":
                "synthetic_reference",

            "is_trained_model": False,

            "is_model_explanation": False
        },

        "data_origin": "synthetic",

        "is_clinical_assessment": False
    }


# =========================================================
# BUILD COMPLETE DATASET
# =========================================================

def build_dataset(predictions, fusion_records):

    prediction_index = {
        record["prediction_id"]: record
        for record in predictions
    }

    fusion_index = {
        record["fusion_id"]: record
        for record in fusion_records
    }

    if len(prediction_index) != len(predictions):

        raise ValueError(
            "Duplicate prediction identifiers."
        )

    if len(fusion_index) != len(fusion_records):

        raise ValueError(
            "Duplicate fusion identifiers."
        )

    records = []

    for prediction in predictions:

        fusion = fusion_index.get(
            prediction["fusion_id"]
        )

        if fusion is None:

            raise ValueError(
                f"Missing fusion record for "
                f"{prediction['prediction_id']}."
            )

        records.append(
            build_explanation_record(
                prediction,
                fusion,
                prediction_index
            )
        )

    return records


# =========================================================
# DATASET SUMMARY
# =========================================================

def print_summary(records):

    print(
        f"Total explanation records: {len(records)}"
    )

    participants = {
        record["participant_id"]
        for record in records
    }

    print(
        f"Total participants: {len(participants)}"
    )

    statuses = Counter(
        record["explanation_status"]
        for record in records
    )

    print("\nExplanation status:")

    for status, count in sorted(statuses.items()):

        print(f"  {status}: {count}")

    comparisons = Counter(
        record["temporal_explanation"][
            "comparison_status"
        ]
        for record in records
    )

    print("\nTemporal comparison status:")

    for status, count in sorted(comparisons.items()):

        print(f"  {status}: {count}")

    directions = Counter(
        record["temporal_explanation"][
            "change_direction"
        ]
        for record in records
        if record["temporal_explanation"][
            "comparison_status"
        ] == "available"
    )

    print("\nScore change directions:")

    for direction, count in sorted(directions.items()):

        print(f"  {direction}: {count}")

    print("\nAvailable evidence references:")

    for modality in MODALITY_DATASETS:

        count = sum(
            record["evidence_references"][
                modality
            ]["available"]
            for record in records
        )

        print(f"  {modality}: {count}")

    attribution_count = sum(
        record["attribution_information"]["available"]
        for record in records
    )

    print(
        f"\nActual model attributions: {attribution_count}"
    )

    print("Explanation languages: en, si, ta")

    print(
        f"Multilingual descriptions: {len(records) * 3}"
    )

    print("Human review: pending")

    print("Expert review: pending")

    print("Clinical assessment: false")


# =========================================================
# MAIN GENERATION PIPELINE
# =========================================================

def main():

    print("=" * 60)

    print("C4 - EXPLAINABILITY REFERENCE GENERATION")

    print("=" * 60)

    predictions = load_jsonl(PREDICTION_PATH)

    fusion_records = load_jsonl(FUSION_PATH)

    records = build_dataset(
        predictions,
        fusion_records
    )

    if not records:

        raise ValueError(
            "No explanation records generated."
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
