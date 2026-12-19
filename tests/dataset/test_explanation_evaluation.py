
import sys

from copy import deepcopy
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts" / "dataset")
)

from generate_explanation_evaluations import (
    load_sources,
    evaluate_automatically
)


# =========================================================
# TEST FIXTURES
# =========================================================

@pytest.fixture(scope="module")
def sources():

    return load_sources()


def get_case(sources, explanation_id):

    explanation = next(
        record
        for record in sources["explanations"]
        if record["explanation_id"] == explanation_id
    )

    prediction = next(
        record
        for record in sources["predictions"]
        if record["prediction_id"]
        == explanation["prediction_id"]
    )

    fusion = next(
        record
        for record in sources["fusion_records"]
        if record["fusion_id"]
        == explanation["fusion_id"]
    )

    history = [
        record
        for record in sources["predictions"]
        if record["participant_id"]
        == prediction["participant_id"]
    ]

    return (
        deepcopy(explanation),
        deepcopy(prediction),
        deepcopy(fusion),
        deepcopy(history)
    )


def get_check_status(result, check_id):

    return next(
        check["status"]
        for check in result["checks"]
        if check["check_id"] == check_id
    )


# =========================================================
# POSITIVE TESTS
# =========================================================

def test_valid_first_prediction(sources):

    case = get_case(sources, "EXP001")

    result = evaluate_automatically(*case)

    assert result["status"] == "passed"

    assert result["passed_checks"] == 9

    assert result["not_applicable_checks"] == 1

    assert result["technical_consistency_score"] == 1.0


def test_valid_missing_prediction(sources):

    case = get_case(sources, "EXP051")

    result = evaluate_automatically(*case)

    assert result["status"] == "passed"

    assert get_check_status(result, "AC07") == "passed"

    assert (
        get_check_status(result, "AC09")
        == "not_applicable"
    )


def test_valid_gap_aware_comparison(sources):

    case = get_case(sources, "EXP052")

    result = evaluate_automatically(*case)

    assert get_check_status(result, "AC05") == "passed"

    assert get_check_status(result, "AC06") == "passed"

    assert get_check_status(result, "AC09") == "passed"


# =========================================================
# NEGATIVE TESTS
# =========================================================

def test_wrong_participant_detected(sources):

    case = get_case(sources, "EXP001")

    explanation = case[0]

    explanation["participant_id"] = "P002"

    result = evaluate_automatically(*case)

    assert get_check_status(result, "AC01") == "failed"


def test_wrong_target_score_detected(sources):

    case = get_case(sources, "EXP001")

    case[0]["target_information"]["target_score"] = 0.99

    result = evaluate_automatically(*case)

    assert get_check_status(result, "AC02") == "failed"


def test_wrong_evidence_reference_detected(sources):

    case = get_case(sources, "EXP001")

    case[0]["evidence_references"]["text"][
        "source_record_id"
    ] = "FUS013"

    result = evaluate_automatically(*case)

    assert get_check_status(result, "AC03") == "failed"


def test_wrong_modality_availability_detected(sources):

    case = get_case(sources, "EXP001")

    case[0]["evidence_references"]["text"][
        "available"
    ] = False

    result = evaluate_automatically(*case)

    assert get_check_status(result, "AC04") == "failed"


def test_wrong_historical_reference_detected(sources):

    case = get_case(sources, "EXP052")

    case[0]["temporal_explanation"][
        "previous_prediction_id"
    ] = "PRD051"

    result = evaluate_automatically(*case)

    assert get_check_status(result, "AC05") == "failed"


def test_wrong_temporal_change_detected(sources):

    case = get_case(sources, "EXP002")

    case[0]["temporal_explanation"][
        "score_change"
    ] = 0.99

    result = evaluate_automatically(*case)

    assert get_check_status(result, "AC06") == "failed"


def test_missing_prediction_as_zero_detected(sources):

    case = get_case(sources, "EXP051")

    case[0]["target_information"][
        "target_score"
    ] = 0.0

    result = evaluate_automatically(*case)

    assert get_check_status(result, "AC07") == "failed"


def test_missing_language_detected(sources):

    case = get_case(sources, "EXP001")

    case[0]["human_readable_explanation"]["ta"] = ""

    result = evaluate_automatically(*case)

    assert get_check_status(result, "AC08") == "failed"


def test_wrong_translation_number_detected(sources):

    case = get_case(sources, "EXP001")

    descriptions = case[0]["human_readable_explanation"]

    descriptions["si"] = descriptions["si"].replace(
        "0.18",
        "0.99"
    )

    result = evaluate_automatically(*case)

    assert get_check_status(result, "AC09") == "failed"


def test_fabricated_attribution_detected(sources):

    case = get_case(sources, "EXP001")

    case[0]["attribution_information"]["method"] = "SHAP"

    result = evaluate_automatically(*case)

    assert get_check_status(result, "AC10") == "failed"


def test_failed_check_reduces_score(sources):

    case = get_case(sources, "EXP001")

    case[0]["target_information"]["target_score"] = 0.99

    result = evaluate_automatically(*case)

    assert result["status"] == "failed"

    assert result["failed_checks"] == 1

    assert result["passed_checks"] == 8

    assert result["technical_consistency_score"] == (
        round(8 / 9, 6)
    )
