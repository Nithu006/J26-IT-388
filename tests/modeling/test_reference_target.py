
import sys

from copy import deepcopy
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts" / "modeling"),
)


from reference_target import (
    load_config,
    validate_config,
    derive_binary_label,
    build_label_record,
    validate_label_record,
    get_target_definition,
    TargetConfigurationError,
    InvalidLabelSourceError,
)


@pytest.fixture
def config():

    return load_config()


@pytest.fixture
def label_inputs(config):

    return {
        "participant_id": "TEST-P001",
        "observation_id": "TEST-OBS001",
        "reference_state": 0.65,
        "source_record_id": "TEST-STATE001",
        "source_kind": "synthetic_reference_state",
        "data_origin": "synthetic",
        "config": config,
    }


def test_valid_configuration(config):

    assert validate_config(config) == []


@pytest.mark.parametrize(
    "state,expected",
    [
        (0.0, 0),
        (0.25, 0),
        (0.599999, 0),
        (0.60, 1),
        (0.75, 1),
        (1.0, 1),
        (None, None),
    ],
)
def test_label_boundaries(
    state,
    expected,
    config,
):

    assert derive_binary_label(
        state,
        config,
    ) == expected


@pytest.mark.parametrize(
    "state",
    [
        -0.01,
        1.01,
        True,
        False,
        "0.60",
        float("nan"),
        float("inf"),
        float("-inf"),
        [],
        {},
    ],
)
def test_invalid_reference_states(
    state,
    config,
):

    with pytest.raises(InvalidLabelSourceError):

        derive_binary_label(
            state,
            config,
        )


def test_threshold_change_requires_new_config(config):

    config["label_definition"][
        "positive_threshold"
    ] = 0.70

    with pytest.raises(TargetConfigurationError):

        derive_binary_label(0.65, config)


def test_simulated_label_policy(config):

    config["dataset_policy"][
        "allow_simulated_prediction_as_label"
    ] = True

    assert validate_config(config)


def test_clinical_claim_rejected(config):

    config["research_boundaries"][
        "clinical_validation"
    ] = True

    assert validate_config(config)


def test_missing_prohibited_category(config):

    config[
        "prohibited_feature_categories"
    ].remove("target_label")

    assert validate_config(config)


def test_valid_label_record(
    label_inputs,
    config,
):

    record = build_label_record(**label_inputs)

    assert record["label_value"] == 1

    assert record["label_status"] == "available"

    assert validate_label_record(
        record,
        config,
    ) == []


def test_missing_label_record(label_inputs):

    label_inputs["reference_state"] = None

    record = build_label_record(**label_inputs)

    assert record["label_value"] is None

    assert record["label_status"] == "missing"


@pytest.mark.parametrize(
    "source",
    [
        "simulated_prediction",
        "model_prediction",
        "unknown",
        "",
    ],
)
def test_unsupported_label_source(
    label_inputs,
    source,
):

    label_inputs["source_kind"] = source

    with pytest.raises(InvalidLabelSourceError):

        build_label_record(**label_inputs)


@pytest.mark.parametrize(
    "origin",
    ["external", "mixed", "unknown"],
)
def test_unsupported_data_origin(
    label_inputs,
    origin,
):

    label_inputs["data_origin"] = origin

    with pytest.raises(InvalidLabelSourceError):

        build_label_record(**label_inputs)


@pytest.mark.parametrize(
    "field",
    [
        "participant_id",
        "observation_id",
        "source_record_id",
    ],
)
def test_missing_identifiers(
    label_inputs,
    field,
):

    label_inputs[field] = ""

    with pytest.raises(InvalidLabelSourceError):

        build_label_record(**label_inputs)


@pytest.mark.parametrize(
    "field,value",
    [
        ("label_value", 0),
        ("label_value", True),
        ("label_status", "missing"),
        ("target_id", "UNKNOWN"),
        ("is_clinical_assessment", True),
    ],
)
def test_modified_label_rejected(
    label_inputs,
    config,
    field,
    value,
):

    record = build_label_record(**label_inputs)

    record[field] = value

    assert validate_label_record(
        record,
        config,
    )


def test_modified_reference_state(
    label_inputs,
    config,
):

    record = build_label_record(**label_inputs)

    record["label_provenance"][
        "reference_state"
    ] = 0.20

    assert validate_label_record(
        record,
        config,
    )


def test_deterministic_label_generation(label_inputs):

    assert build_label_record(
        **label_inputs
    ) == build_label_record(
        **label_inputs
    )


def test_input_preservation(label_inputs):

    original = deepcopy(label_inputs)

    build_label_record(**label_inputs)

    assert label_inputs == original


def test_defensive_configuration_copy(config):

    copied = get_target_definition(config)

    copied["target_id"] = "MODIFIED"

    assert config["target_id"] == "REF-TARGET001"
