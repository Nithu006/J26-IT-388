
import sys

from copy import deepcopy
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts" / "architecture")
)

from validate_prediction_contract import (
    EXAMPLE_PATH,
    FEATURE_EXAMPLE_PATH,
    OBSERVATION_EXAMPLE_PATH,
    load_json,
    validate_prediction,
    build_input_information,
    check_longitudinal_compatibility
)


@pytest.fixture
def records():

    return (
        load_json(EXAMPLE_PATH),
        load_json(FEATURE_EXAMPLE_PATH),
        load_json(OBSERVATION_EXAMPLE_PATH)
    )


def validate(records):

    return validate_prediction(*records)


def make_unavailable(
    prediction,
    status="insufficient_input"
):

    prediction["prediction_status"] = status

    prediction["prediction_generated_at"] = None

    prediction["failure_reason"] = (
        "insufficient_features"
        if status == "insufficient_input"
        else "execution_error"
    )

    for score in prediction["scores"]:

        score["value"] = None

        score["uncertainty"] = {
            "status": "not_estimated",
            "method": None,
            "lower_bound": None,
            "upper_bound": None,
            "confidence_level": None
        }


def make_reference_model(prediction):

    prediction["prediction_origin"] = (
        "reference_model"
    )

    model = prediction["model_information"]

    model["provider_id"] = "test-reference-provider"

    model["model_id"] = "test-reference-model"

    model["model_version"] = "1.0.0"

    model["is_trained_model"] = True

    model["preprocessing_version"] = "1.0.0"


def make_integrated_records(records):

    prediction, feature_set, observation = records

    observation["data_origin"] = "external"

    for evidence in observation["evidence"]:

        evidence["data_origin"] = "external"

        evidence["source_component"] = "C3"

    feature_set["data_origin"] = "external"

    for feature in feature_set["features"]:

        feature["data_origin"] = "external"

        if feature["value_status"] == "available":

            feature["extraction_status"] = "computed"

            feature["extraction_method"] = (
                "test_external_extractor"
            )

    prediction["data_origin"] = "external"

    prediction["execution_mode"] = "integrated"

    prediction["prediction_origin"] = "external_model"

    model = prediction["model_information"]

    model["provider_id"] = "test-external-provider"

    model["source_component"] = "C3"

    model["model_id"] = "test-external-model"

    model["model_version"] = "1.0.0"

    model["is_trained_model"] = True

    model["preprocessing_version"] = "1.0.0"


def test_valid_prediction(records):

    assert validate(records) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("contract_version", "unknown"),
        ("observation_id", "OTHER-OBS"),
        ("participant_id", "OTHER-P"),
        ("feature_set_id", "OTHER-FSET"),
        ("feature_schema_id", "OTHER-SCHEMA"),
        ("feature_schema_version", "2.0.0"),
        ("data_origin", "external"),
        ("is_clinical_assessment", True)
    ]
)
def test_invalid_top_level_fields(
    records,
    field,
    value
):

    records[0][field] = value

    assert validate(records)


def test_missing_required_field(records):

    del records[0]["target_schema_id"]

    assert validate(records)


def test_unknown_field_rejected(records):

    records[0]["unsupported_field"] = True

    assert validate(records)


def test_invalid_feature_contract(records):

    records[1]["feature_order"].reverse()

    assert validate(records)


def test_invalid_observation_contract(records):

    records[2]["is_clinical_assessment"] = True

    assert validate(records)


@pytest.mark.parametrize(
    "field,value",
    [
        (
            "window_start",
            "2026-01-02T00:00:00+05:30"
        ),
        (
            "window_end",
            "2026-01-31T00:00:00+05:30"
        ),
        (
            "prediction_cutoff",
            "2026-02-01T00:01:00+05:30"
        )
    ]
)
def test_observation_time_mismatch(
    records,
    field,
    value
):

    records[0][field] = value

    assert validate(records)


@pytest.mark.parametrize(
    "timestamp",
    [
        None,
        "2026-01-31T23:59:00+05:30",
        "2026-02-01T00:02:00+05:30",
        "2026-02-01T00:04:00"
    ]
)
def test_invalid_generation_timestamp(
    records,
    timestamp
):

    records[0]["prediction_generated_at"] = (
        timestamp
    )

    assert validate(records)


def test_equivalent_timezone_accepted(records):

    records[0]["prediction_cutoff"] = (
        "2026-01-31T18:30:00Z"
    )

    assert validate(records) == []


@pytest.mark.parametrize(
    "value",
    [
        None,
        -0.1,
        1.1,
        True,
        float("nan"),
        float("inf"),
        float("-inf")
    ]
)
def test_invalid_generated_score(
    records,
    value
):

    records[0]["scores"][0]["value"] = value

    assert validate(records)


@pytest.mark.parametrize(
    "value",
    [0.0, 1.0]
)
def test_valid_score_boundaries(
    records,
    value
):

    records[0]["scores"][0]["value"] = value

    assert validate(records) == []


def test_duplicate_target_rejected(records):

    prediction = records[0]

    prediction["scores"].append(
        deepcopy(prediction["scores"][0])
    )

    assert validate(records)


def test_multiple_targets_accepted(records):

    prediction = records[0]

    score = deepcopy(prediction["scores"][0])

    score["target_id"] = "DEMO-TARGET002"

    score["target_name"] = "secondary_demo_score"

    prediction["scores"].append(score)

    assert validate(records) == []


def test_insufficient_input_accepted(records):

    make_unavailable(records[0])

    assert validate(records) == []


def test_failed_prediction_accepted(records):

    make_unavailable(
        records[0],
        status="failed"
    )

    assert validate(records) == []


def test_unavailable_score_zero_rejected(records):

    make_unavailable(records[0])

    records[0]["scores"][0]["value"] = 0.0

    assert validate(records)


def test_unavailable_timestamp_rejected(records):

    make_unavailable(records[0])

    records[0]["prediction_generated_at"] = (
        "2026-02-01T00:04:00+05:30"
    )

    assert validate(records)


def test_missing_failure_reason_rejected(records):

    make_unavailable(records[0])

    records[0]["failure_reason"] = None

    assert validate(records)


def test_generated_failure_reason_rejected(records):

    records[0]["failure_reason"] = "execution_error"

    assert validate(records)


def test_invalid_failure_reason_rejected(records):

    make_unavailable(records[0])

    records[0]["failure_reason"] = "execution_error"

    assert validate(records)


@pytest.mark.parametrize(
    "field,value",
    [
        ("total_feature_count", 7),
        ("available_feature_count", 6),
        ("missing_feature_count", 0),
        (
            "feature_availability_mask",
            [1, 1, 1, 1, 1, 1]
        ),
        (
            "available_modalities",
            ["text", "behavior"]
        )
    ]
)
def test_input_information_mismatch(
    records,
    field,
    value
):

    records[0]["input_information"][field] = value

    assert validate(records)


def test_input_information_builder(records):

    prediction, feature_set, _ = records

    assert build_input_information(
        feature_set
    ) == prediction["input_information"]


def test_all_missing_feature_set(records):

    prediction, feature_set, _ = records

    for feature in feature_set["features"]:

        feature["value"] = None

        feature["value_status"] = "missing"

        feature["evidence_ids"] = []

        feature["extraction_status"] = "not_computed"

        feature["missing_reason"] = "not_computed"

    prediction["input_information"] = (
        build_input_information(feature_set)
    )

    assert validate(records)

    make_unavailable(prediction)

    assert validate(records) == []


def test_simulated_trained_model_rejected(records):

    records[0]["model_information"][
        "is_trained_model"
    ] = True

    assert validate(records)


def test_simulated_probability_rejected(records):

    score = records[0]["scores"][0]

    score["score_semantics"] = "probability"

    score["calibration_status"] = "not_evaluated"

    assert validate(records)


def test_reference_model_metadata_accepted(records):

    make_reference_model(records[0])

    assert validate(records) == []


def test_reference_model_preprocessing_required(records):

    make_reference_model(records[0])

    records[0]["model_information"][
        "preprocessing_version"
    ] = None

    assert validate(records)


def test_external_model_standalone_rejected(records):

    make_integrated_records(records)

    records[0]["execution_mode"] = "standalone"

    assert validate(records)


def test_integrated_metadata_accepted(records):

    make_integrated_records(records)

    assert validate(records) == []


def test_integrated_simulated_rejected(records):

    records[0]["execution_mode"] = "integrated"

    assert validate(records)


def test_hybrid_metadata_accepted(records):

    make_integrated_records(records)

    records[0]["execution_mode"] = "hybrid"

    assert validate(records) == []


def test_normalized_calibration_rejected(records):

    records[0]["scores"][0][
        "calibration_status"
    ] = "calibrated"

    assert validate(records)


def test_probability_metadata_accepted(records):

    make_reference_model(records[0])

    score = records[0]["scores"][0]

    score["score_semantics"] = "probability"

    score["calibration_status"] = "not_evaluated"

    assert validate(records) == []


def test_unestimated_uncertainty_metadata_rejected(records):

    records[0]["scores"][0]["uncertainty"][
        "lower_bound"
    ] = 0.2

    assert validate(records)


def test_estimated_uncertainty_accepted(records):

    make_reference_model(records[0])

    records[0]["scores"][0]["uncertainty"] = {
        "status": "estimated",
        "method": "test_interval_method",
        "lower_bound": 0.5,
        "upper_bound": 0.8,
        "confidence_level": 0.95
    }

    assert validate(records) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("method", None),
        ("lower_bound", 0.9),
        ("upper_bound", 0.4),
        ("confidence_level", 1.0)
    ]
)
def test_invalid_uncertainty_interval(
    records,
    field,
    value
):

    make_reference_model(records[0])

    uncertainty = {
        "status": "estimated",
        "method": "test_interval_method",
        "lower_bound": 0.5,
        "upper_bound": 0.8,
        "confidence_level": 0.95
    }

    uncertainty[field] = value

    records[0]["scores"][0]["uncertainty"] = (
        uncertainty
    )

    assert validate(records)


def test_simulated_uncertainty_claim_rejected(records):

    records[0]["scores"][0]["uncertainty"] = {
        "status": "estimated",
        "method": "test_interval_method",
        "lower_bound": 0.5,
        "upper_bound": 0.8,
        "confidence_level": 0.95
    }

    assert validate(records)


@pytest.fixture
def comparison_pair(records):

    # Synthetic metadata fixtures for testing
    # the longitudinal comparison helper only.

    previous = records[0]

    current = deepcopy(previous)

    current["prediction_id"] = "EXAMPLE-PRD002"

    current["observation_id"] = "EXAMPLE-OBS002"

    current["feature_set_id"] = "EXAMPLE-FSET002"

    current["window_start"] = (
        "2026-02-01T00:00:00+05:30"
    )

    current["window_end"] = (
        "2026-03-01T00:00:00+05:30"
    )

    current["prediction_cutoff"] = (
        "2026-03-01T00:00:00+05:30"
    )

    current["prediction_generated_at"] = (
        "2026-03-01T00:04:00+05:30"
    )

    return previous, current


def test_compatible_longitudinal_metadata(
    comparison_pair
):

    result = check_longitudinal_compatibility(
        *comparison_pair
    )

    assert result["compatible"] is True

    assert result["reasons"] == []


def test_longitudinal_participant_mismatch(
    comparison_pair
):

    comparison_pair[1]["participant_id"] = "OTHER-P"

    result = check_longitudinal_compatibility(
        *comparison_pair
    )

    assert result["compatible"] is False


def test_longitudinal_model_version_mismatch(
    comparison_pair
):

    comparison_pair[1]["model_information"][
        "model_version"
    ] = "2.0.0"

    result = check_longitudinal_compatibility(
        *comparison_pair
    )

    assert result["compatible"] is False


def test_longitudinal_target_version_mismatch(
    comparison_pair
):

    comparison_pair[1][
        "target_schema_version"
    ] = "2.0.0"

    result = check_longitudinal_compatibility(
        *comparison_pair
    )

    assert result["compatible"] is False


def test_longitudinal_unavailable_prediction(
    comparison_pair
):

    make_unavailable(comparison_pair[1])

    result = check_longitudinal_compatibility(
        *comparison_pair
    )

    assert result["compatible"] is False


def test_longitudinal_reverse_chronology(
    comparison_pair
):

    previous, current = comparison_pair

    result = check_longitudinal_compatibility(
        current,
        previous
    )

    assert result["compatible"] is False


def test_longitudinal_overlapping_windows(
    comparison_pair
):

    comparison_pair[1]["window_start"] = (
        "2026-01-31T00:00:00+05:30"
    )

    result = check_longitudinal_compatibility(
        *comparison_pair
    )

    assert result["compatible"] is False


def test_longitudinal_availability_change(
    comparison_pair
):

    comparison_pair[1]["input_information"][
        "feature_availability_mask"
    ] = [1, 1, 1, 1, 1, 1]

    result = check_longitudinal_compatibility(
        *comparison_pair
    )

    assert result["compatible"] is False
