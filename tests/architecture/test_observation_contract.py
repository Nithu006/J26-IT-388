
import sys

from copy import deepcopy
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts" / "architecture")
)

from validate_observation_contract import (
    EXAMPLE_PATH,
    load_json,
    validate_observation
)


@pytest.fixture
def observation():

    return load_json(EXAMPLE_PATH)


def test_valid_observation(observation):

    assert validate_observation(observation) == []


def test_contract_version_rejected(observation):

    observation["contract_version"] = "unknown"

    assert validate_observation(observation)


def test_missing_participant_rejected(observation):

    del observation["participant_id"]

    assert validate_observation(observation)


def test_invalid_window_rejected(observation):

    observation["window_end"] = (
        observation["window_start"]
    )

    assert validate_observation(observation)


def test_cutoff_before_window_end_rejected(observation):

    observation["prediction_cutoff"] = (
        observation["window_start"]
    )

    assert validate_observation(observation)


def test_timezone_required(observation):

    observation["window_start"] = (
        "2026-01-01T00:00:00"
    )

    assert validate_observation(observation)


def test_duplicate_evidence_id_rejected(observation):

    observation["evidence"][1]["evidence_id"] = (
        observation["evidence"][0]["evidence_id"]
    )

    errors = validate_observation(observation)

    assert any(
        "Duplicate evidence identifiers" in error
        for error in errors
    )


def test_duplicate_source_rejected(observation):

    duplicate = deepcopy(
        observation["evidence"][0]
    )

    duplicate["evidence_id"] = "DUPLICATE-SOURCE"

    observation["evidence"].append(duplicate)

    errors = validate_observation(observation)

    assert any(
        "Duplicate evidence source" in error
        for error in errors
    )


def test_participant_mismatch_rejected(observation):

    observation["evidence"][0]["participant_id"] = (
        "OTHER-PARTICIPANT"
    )

    assert validate_observation(observation)


def test_future_evidence_rejected(observation):

    observation["evidence"][0]["available_at"] = (
        "2026-02-02T00:00:00+05:30"
    )

    errors = validate_observation(observation)

    assert any(
        "after prediction cutoff" in error
        for error in errors
    )


def test_evidence_outside_window_rejected(observation):

    observation["evidence"][0]["event_start"] = (
        "2025-12-31T00:00:00+05:30"
    )

    assert validate_observation(observation)


def test_invalid_evidence_interval_rejected(observation):

    observation["evidence"][0]["event_end"] = (
        "2026-01-04T00:00:00+05:30"
    )

    assert validate_observation(observation)


def test_premature_availability_rejected(observation):

    observation["evidence"][0]["available_at"] = (
        "2026-01-04T00:00:00+05:30"
    )

    assert validate_observation(observation)


def test_modality_mismatch_rejected(observation):

    observation["evidence"][0]["modality"] = "image"

    assert validate_observation(observation)


def test_available_without_evidence_rejected(observation):

    observation["evidence"].pop(0)

    assert validate_observation(observation)


def test_unavailable_with_evidence_rejected(observation):

    observation["modality_status"]["text"] = (
        "unavailable"
    )

    assert validate_observation(observation)


def test_missing_modality_accepted(observation):

    observation["evidence"].pop(0)

    observation["modality_status"]["text"] = (
        "unavailable"
    )

    assert validate_observation(observation) == []


def test_empty_observation_accepted(observation):

    observation["evidence"] = []

    observation["modality_status"] = {
        "text": "unavailable",
        "image": "unknown",
        "behavior": "unavailable"
    }

    assert validate_observation(observation) == []


@pytest.mark.parametrize(
    "language",
    ["en", "si", "ta", "mixed", "und"]
)
def test_supported_text_languages(
    observation,
    language
):

    observation["evidence"][0]["language"] = (
        language
    )

    assert validate_observation(observation) == []


def test_invalid_language_rejected(observation):

    observation["evidence"][0]["language"] = (
        "invalid"
    )

    assert validate_observation(observation)


def test_text_null_language_rejected(observation):

    observation["evidence"][0]["language"] = None

    assert validate_observation(observation)


def test_behavior_language_rejected(observation):

    observation["evidence"][2]["language"] = "en"

    assert validate_observation(observation)


def test_visual_image_accepted(observation):

    observation["evidence"][1]["evidence_type"] = (
        "visual_image"
    )

    observation["evidence"][1]["language"] = None

    assert validate_observation(observation) == []


def test_missing_source_reference_rejected(observation):

    del observation["evidence"][0]["source_record_id"]

    assert validate_observation(observation)


def test_clinical_claim_rejected(observation):

    observation["is_clinical_assessment"] = True

    assert validate_observation(observation)


def test_origin_mismatch_rejected(observation):

    observation["data_origin"] = "external"

    assert validate_observation(observation)


def test_mixed_origin_accepted(observation):

    observation["evidence"][0]["data_origin"] = (
        "external"
    )

    observation["evidence"][0]["source_component"] = (
        "C1"
    )

    observation["data_origin"] = "mixed"

    assert validate_observation(observation) == []


def test_unknown_field_rejected(observation):

    observation["unsupported_field"] = True

    assert validate_observation(observation)
