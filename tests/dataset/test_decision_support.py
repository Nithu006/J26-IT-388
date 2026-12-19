
import sys

from copy import deepcopy
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts" / "dataset")
)

from generate_decision_support import (
    load_sources,
    build_dataset,
    build_record,
    determine_presentation_status,
    build_information_flags
)

from validate_decision_support import (
    validate_schema,
    validate_semantics,
    validate_structure,
    validate_source_consistency
)


# =========================================================
# FIXTURES
# =========================================================

@pytest.fixture(scope="module")
def sources():

    return load_sources()


@pytest.fixture(scope="module")
def records(sources):

    return build_dataset(sources)


def get_record(records, identifier):

    return deepcopy(
        next(
            record
            for record in records
            if record["decision_support_id"] == identifier
        )
    )


# =========================================================
# POSITIVE TESTS
# =========================================================

def test_expected_record_count(records):

    assert len(records) == 72


def test_schema_valid(records):

    assert validate_schema(records) == []


def test_structure_valid(records, sources):

    assert validate_structure(
        records,
        sources
    ) == []


def test_all_semantics_valid(records):

    for record in records:

        assert validate_semantics(record) == []


def test_source_consistency(records, sources):

    assert validate_source_consistency(
        records,
        sources
    ) == []


def test_available_prediction(records):

    record = get_record(records, "DSP001")

    assert record["prediction_context"][
        "prediction_status"
    ] == "generated"

    assert record["review_information"][
        "presentation_status"
    ] == "research_preview_available"


@pytest.mark.parametrize(
    "identifier",
    ["DSP051", "DSP056"]
)
def test_missing_prediction(records, identifier):

    record = get_record(records, identifier)

    assert record["prediction_context"][
        "overall_risk_score"
    ] is None

    assert record["review_information"][
        "presentation_status"
    ] == "prediction_unavailable"

    assert "prediction_unavailable" in record[
        "review_information"
    ]["information_flags"]


def test_gap_aware_comparison(records):

    record = get_record(records, "DSP052")

    assert record["temporal_context"][
        "previous_prediction_id"
    ] == "PRD050"

    assert record["temporal_context"][
        "comparison_status"
    ] == "available"


# =========================================================
# NEGATIVE TESTS
# =========================================================

def test_wrong_participant_detected(records, sources):

    record = get_record(records, "DSP001")

    record["participant_id"] = "P002"

    assert validate_source_consistency(
        [record],
        sources
    )


def test_wrong_modality_count_detected(records):

    record = get_record(records, "DSP001")

    record["evidence_context"][
        "available_modality_count"
    ] = 99

    assert validate_semantics(record)


def test_missing_disclosure_detected(records):

    record = get_record(records, "DSP001")

    record["review_information"][
        "information_flags"
    ].remove("synthetic_data")

    assert validate_semantics(record)


def test_missing_prediction_as_zero_detected(records):

    record = get_record(records, "DSP051")

    record["prediction_context"][
        "overall_risk_score"
    ] = 0.0

    assert validate_schema([record])

    assert validate_semantics(record)


def test_wrong_temporal_change_detected(records):

    record = get_record(records, "DSP002")

    record["temporal_context"][
        "score_change"
    ] = 0.99

    assert validate_semantics(record)


def test_fabricated_review_detected(records):

    record = get_record(records, "DSP001")

    record["review_information"][
        "review_status"
    ] = "completed"

    assert validate_schema([record])


def test_fabricated_user_rating_detected(records):

    record = get_record(records, "DSP001")

    record["evaluation_information"][
        "usefulness_rating"
    ] = 5

    assert validate_schema([record])


def test_clinical_action_claim_detected(records):

    record = get_record(records, "DSP001")

    record["review_information"][
        "clinical_action_authorized"
    ] = True

    assert validate_schema([record])

    assert validate_semantics(record)


def test_duplicate_record_detected(records, sources):

    modified = deepcopy(records)

    modified.append(
        deepcopy(modified[0])
    )

    assert validate_structure(
        modified,
        sources
    )


def test_missing_record_detected(records, sources):

    modified = deepcopy(records[:-1])

    assert validate_structure(
        modified,
        sources
    )


# =========================================================
# PRESENTATION POLICY TESTS
# =========================================================

def test_technical_failure_status(records):

    record = get_record(records, "DSP001")

    record["explanation_context"][
        "technical_evaluation_status"
    ] = "failed"

    status = determine_presentation_status(
        record["prediction_context"],
        record["explanation_context"]
    )

    assert status == "technical_issue"


def test_technical_failure_flag(records):

    record = get_record(records, "DSP001")

    record["explanation_context"][
        "technical_evaluation_status"
    ] = "failed"

    flags = build_information_flags(
        record["prediction_context"],
        record["temporal_context"],
        record["evidence_context"],
        record["explanation_context"]
    )

    assert "technical_evaluation_failed" in flags


def test_uncertainty_unavailable_flag(records):

    record = get_record(records, "DSP001")

    prediction = record["prediction_context"]

    prediction["uncertainty_available"] = False

    prediction["uncertainty_score"] = None

    flags = build_information_flags(
        prediction,
        record["temporal_context"],
        record["evidence_context"],
        record["explanation_context"]
    )

    assert "uncertainty_unavailable" in flags

    assert "uncertainty_not_calibrated" not in flags


def test_cross_participant_source_rejected(sources):

    evaluation = deepcopy(
        sources["evaluations"][0]
    )

    fusion = next(
        record
        for record in sources["fusion"]
        if record["fusion_id"]
        == evaluation["fusion_id"]
    )

    prediction = next(
        record
        for record in sources["predictions"]
        if record["prediction_id"]
        == evaluation["prediction_id"]
    )

    explanation = next(
        record
        for record in sources["explanations"]
        if record["explanation_id"]
        == evaluation["explanation_id"]
    )

    evaluation["participant_id"] = "P999"

    with pytest.raises(ValueError):

        build_record(
            fusion,
            prediction,
            explanation,
            evaluation
        )
