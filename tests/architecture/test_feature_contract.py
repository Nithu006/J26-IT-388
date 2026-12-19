
import sys

from copy import deepcopy
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts" / "architecture")
)

from validate_feature_contract import (
    EXAMPLE_PATH,
    OBSERVATION_EXAMPLE_PATH,
    load_json,
    validate_feature_set,
    build_ordered_vector,
    combine_origins
)


@pytest.fixture
def feature_set():

    return load_json(EXAMPLE_PATH)


@pytest.fixture
def observation():

    return load_json(
        OBSERVATION_EXAMPLE_PATH
    )


def test_valid_feature_set(
    feature_set,
    observation
):

    assert validate_feature_set(
        feature_set,
        observation
    ) == []


def test_contract_version_rejected(
    feature_set,
    observation
):

    feature_set["contract_version"] = "unknown"

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_missing_required_field(
    feature_set,
    observation
):

    del feature_set["feature_schema_id"]

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_invalid_schema_version(
    feature_set,
    observation
):

    feature_set["feature_schema_version"] = "invalid"

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_observation_mismatch(
    feature_set,
    observation
):

    feature_set["observation_id"] = "OTHER-OBS"

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_participant_mismatch(
    feature_set,
    observation
):

    feature_set["participant_id"] = "OTHER-P"

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_cutoff_mismatch(
    feature_set,
    observation
):

    feature_set["prediction_cutoff"] = (
        "2026-02-01T00:01:00+05:30"
    )

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_generation_before_cutoff(
    feature_set,
    observation
):

    feature_set["feature_set_generated_at"] = (
        "2026-01-31T23:59:00+05:30"
    )

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_timezone_required(
    feature_set,
    observation
):

    feature_set["feature_set_generated_at"] = (
        "2026-02-01T00:03:00"
    )

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_invalid_observation_rejected(
    feature_set,
    observation
):

    observation["is_clinical_assessment"] = True

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_duplicate_feature_id(
    feature_set,
    observation
):

    feature_set["features"][1]["feature_id"] = (
        feature_set["features"][0]["feature_id"]
    )

    errors = validate_feature_set(
        feature_set,
        observation
    )

    assert any(
        "Duplicate feature identifiers" in error
        for error in errors
    )


def test_duplicate_feature_name(
    feature_set,
    observation
):

    feature_set["features"][1]["feature_name"] = (
        feature_set["features"][0]["feature_name"]
    )

    errors = validate_feature_set(
        feature_set,
        observation
    )

    assert any(
        "Duplicate feature names" in error
        for error in errors
    )


def test_feature_order_mismatch(
    feature_set,
    observation
):

    feature_set["feature_order"].reverse()

    errors = validate_feature_set(
        feature_set,
        observation
    )

    assert any(
        "Feature ordering mismatch" in error
        for error in errors
    )


def test_unknown_evidence_reference(
    feature_set,
    observation
):

    feature_set["features"][0]["evidence_ids"] = [
        "UNKNOWN-EVIDENCE"
    ]

    errors = validate_feature_set(
        feature_set,
        observation
    )

    assert any(
        "Unknown evidence reference" in error
        for error in errors
    )


def test_evidence_modality_mismatch(
    feature_set,
    observation
):

    feature_set["features"][0]["evidence_ids"] = [
        "EXAMPLE-EVD002"
    ]

    errors = validate_feature_set(
        feature_set,
        observation
    )

    assert any(
        "Evidence modality mismatch" in error
        for error in errors
    )


def test_future_evidence_rejected(
    feature_set,
    observation
):

    observation["evidence"][0]["available_at"] = (
        "2026-02-02T00:00:00+05:30"
    )

    errors = validate_feature_set(
        feature_set,
        observation
    )

    assert any(
        "after prediction cutoff" in error
        for error in errors
    )


def test_available_feature_requires_evidence(
    feature_set,
    observation
):

    feature_set["features"][0]["evidence_ids"] = []

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_available_feature_requires_value(
    feature_set,
    observation
):

    feature_set["features"][0]["value"] = None

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_missing_feature_requires_null(
    feature_set,
    observation
):

    feature_set["features"][3]["value"] = 0.0

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_missing_feature_requires_reason(
    feature_set,
    observation
):

    feature_set["features"][3]["missing_reason"] = None

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_missing_feature_not_computed(
    feature_set,
    observation
):

    feature_set["features"][3]["extraction_status"] = (
        "computed"
    )

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_available_feature_no_missing_reason(
    feature_set,
    observation
):

    feature_set["features"][0]["missing_reason"] = (
        "not_computed"
    )

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_unavailable_modality_rejected(
    feature_set,
    observation
):

    observation["evidence"].pop(0)

    observation["modality_status"]["text"] = (
        "unavailable"
    )

    errors = validate_feature_set(
        feature_set,
        observation
    )

    assert any(
        "unavailable source modality" in error
        for error in errors
    )


def test_missing_reason_modality_conflict(
    feature_set,
    observation
):

    feature_set["features"][3]["missing_reason"] = (
        "modality_unavailable"
    )

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_simulated_external_origin_rejected(
    feature_set,
    observation
):

    feature_set["features"][0]["data_origin"] = (
        "external"
    )

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_fixture_computed_claim_rejected(
    feature_set,
    observation
):

    feature_set["features"][0]["extraction_status"] = (
        "computed"
    )

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_feature_set_origin_mismatch(
    feature_set,
    observation
):

    feature_set["data_origin"] = "external"

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_simulated_non_synthetic_evidence(
    feature_set,
    observation
):

    observation["evidence"][0]["data_origin"] = (
        "external"
    )

    observation["data_origin"] = "mixed"

    errors = validate_feature_set(
        feature_set,
        observation
    )

    assert any(
        "non-synthetic evidence" in error
        for error in errors
    )


def test_computed_synthetic_feature_accepted(
    feature_set,
    observation
):

    feature = feature_set["features"][0]

    feature["extraction_status"] = "computed"

    feature["extraction_method"] = "test_extractor"

    assert validate_feature_set(
        feature_set,
        observation
    ) == []


def test_computed_origin_mismatch(
    feature_set,
    observation
):

    feature = feature_set["features"][0]

    feature["extraction_status"] = "computed"

    feature["extraction_method"] = "test_extractor"

    feature["data_origin"] = "external"

    errors = validate_feature_set(
        feature_set,
        observation
    )

    assert any(
        "Feature provenance" in error
        for error in errors
    )


def test_mixed_origin_accepted(
    feature_set,
    observation
):

    observation["evidence"][0]["data_origin"] = (
        "external"
    )

    observation["data_origin"] = "mixed"

    for feature in feature_set["features"]:

        if feature["modality"] == "text":

            feature["data_origin"] = "external"

            feature["extraction_status"] = "computed"

            feature["extraction_method"] = (
                "test_external_extractor"
            )

    feature_set["data_origin"] = "mixed"

    assert validate_feature_set(
        feature_set,
        observation
    ) == []


def test_clinical_claim_rejected(
    feature_set,
    observation
):

    feature_set["is_clinical_assessment"] = True

    assert validate_feature_set(
        feature_set,
        observation
    )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf")
    ]
)
def test_non_finite_values_rejected(
    feature_set,
    observation,
    value
):

    feature_set["features"][0]["value"] = value

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_boolean_value_rejected(
    feature_set,
    observation
):

    feature_set["features"][0]["value"] = True

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_ordered_vector(
    feature_set,
    observation
):

    vector = build_ordered_vector(
        feature_set,
        observation
    )

    assert vector["feature_names"] == (
        feature_set["feature_order"]
    )

    assert vector["values"] == [
        -0.25,
        0.35,
        48,
        None,
        2.4,
        0.0
    ]

    assert vector["availability_mask"] == [
        1, 1, 1, 0, 1, 1
    ]


def test_zero_not_treated_as_missing(
    feature_set,
    observation
):

    vector = build_ordered_vector(
        feature_set,
        observation
    )

    assert vector["values"][5] == 0.0

    assert vector["availability_mask"][5] == 1


def test_invalid_vector_rejected(
    feature_set,
    observation
):

    feature_set["feature_order"].reverse()

    with pytest.raises(ValueError):

        build_ordered_vector(
            feature_set,
            observation
        )


def test_all_missing_features_accepted(
    feature_set,
    observation
):

    for feature in feature_set["features"]:

        feature["value"] = None

        feature["value_status"] = "missing"

        feature["evidence_ids"] = []

        feature["extraction_status"] = "not_computed"

        feature["missing_reason"] = "not_computed"

    assert validate_feature_set(
        feature_set,
        observation
    ) == []

    vector = build_ordered_vector(
        feature_set,
        observation
    )

    assert vector["values"] == [None] * 6

    assert vector["availability_mask"] == [0] * 6


def test_unknown_field_rejected(
    feature_set,
    observation
):

    feature_set["unsupported_field"] = True

    assert validate_feature_set(
        feature_set,
        observation
    )


def test_origin_combination():

    assert combine_origins([]) is None

    assert combine_origins(
        ["synthetic"]
    ) == "synthetic"

    assert combine_origins(
        ["external"]
    ) == "external"

    assert combine_origins(
        ["synthetic", "external"]
    ) == "mixed"


def test_duplicate_source_evidence_rejected(
    feature_set,
    observation
):

    duplicate = deepcopy(
        observation["evidence"][0]
    )

    observation["evidence"].append(duplicate)

    assert validate_feature_set(
        feature_set,
        observation
    )
