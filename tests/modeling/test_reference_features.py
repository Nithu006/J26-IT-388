
import json
import sys

from copy import deepcopy
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts" / "modeling"),
)


from reference_features import (
    DS10_PATH,
    DS10_FIELD_INVENTORY,
    load_config,
    validate_config,
    get_feature_order,
    validate_feature_values,
    build_ordered_vector,
    inspect_ds10,
    make_example_feature_values,
    FeatureConfigurationError,
    InvalidFeatureInputError,
)


@pytest.fixture
def config():

    return load_config()


@pytest.fixture
def values(config):

    return make_example_feature_values(
        config
    )


def test_valid_configuration(config):

    assert validate_config(config) == []


def test_feature_count(config):

    assert len(
        get_feature_order(config)
    ) == 12


def test_modality_distribution(config):

    for modality in [
        "text",
        "image",
        "behavior",
    ]:

        assert sum(
            feature["modality"] == modality
            for feature in config["features"]
        ) == 4


def test_ds10_field_inventory_count(config):

    assert len(
        config["ds10_field_inventory"]
    ) == 20


def test_ds10_training_excluded(config):

    assert config[
        "ds10_training_eligible"
    ] is False

    assert config[
        "ds10_feature_allowlist"
    ] == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("allow_unknown_features", True),
        ("allow_missing_features", False),
        ("allow_boolean_values", True),
        ("ds10_training_eligible", True),
        ("is_clinical_assessment", True),
        ("source_dataset", "DS10"),
        ("data_origin", "external"),
    ],
)
def test_invalid_policy(
    config,
    field,
    value,
):

    config[field] = value

    assert validate_config(config)


def test_feature_order_change_rejected(config):

    config["features"].reverse()

    with pytest.raises(
        FeatureConfigurationError
    ):

        get_feature_order(config)


def test_complete_vector(values, config):

    vector = build_ordered_vector(
        values,
        config,
    )

    assert vector[
        "available_feature_count"
    ] == 12

    assert vector[
        "missing_feature_count"
    ] == 0

    assert vector[
        "availability_mask"
    ] == [1] * 12


def test_input_order_independence(
    values,
    config,
):

    reversed_values = dict(
        reversed(list(values.items()))
    )

    assert build_ordered_vector(
        values,
        config,
    ) == build_ordered_vector(
        reversed_values,
        config,
    )


@pytest.mark.parametrize(
    "modality",
    ["text", "image", "behavior"],
)
def test_missing_modality(
    values,
    config,
    modality,
):

    for definition in config["features"]:

        if definition["modality"] == modality:

            values[
                definition["name"]
            ] = None

    vector = build_ordered_vector(
        values,
        config,
    )

    assert vector[
        "available_feature_count"
    ] == 8

    assert vector[
        "missing_feature_count"
    ] == 4

    assert modality not in vector[
        "available_modalities"
    ]


def test_all_missing(values, config):

    values = {
        name: None
        for name in values
    }

    vector = build_ordered_vector(
        values,
        config,
    )

    assert vector[
        "input_status"
    ] == "insufficient_input"

    assert vector[
        "available_feature_count"
    ] == 0


def test_zero_is_available(values, config):

    values["text_sentiment_score"] = 0.0

    vector = build_ordered_vector(
        values,
        config,
    )

    assert vector["values"][0] == 0.0

    assert vector[
        "availability_mask"
    ][0] == 1


@pytest.mark.parametrize(
    "field",
    [
        "target_label",
        "label_value",
        "synthetic_reference_state",
        "reference_state",
        "simulated_score",
        "scenario_name",
        "participant_id",
        "split",
        "score_change",
        "future_score",
        "label_provenance",
    ],
)
def test_prohibited_fields(
    values,
    config,
    field,
):

    values[field] = 0.65

    with pytest.raises(
        InvalidFeatureInputError
    ):

        build_ordered_vector(
            values,
            config,
        )


@pytest.mark.parametrize(
    "invalid",
    [
        True,
        False,
        "0.5",
        float("nan"),
        float("inf"),
        float("-inf"),
        1.01,
        -1.01,
        [],
        {},
    ],
)
def test_invalid_numeric_values(
    values,
    config,
    invalid,
):

    values[
        "text_sentiment_score"
    ] = invalid

    assert validate_feature_values(
        values,
        config,
    )


@pytest.mark.parametrize(
    "boundary",
    [-1.0, 0.0, 1.0],
)
def test_sentiment_boundaries(
    values,
    config,
    boundary,
):

    values[
        "text_sentiment_score"
    ] = boundary

    assert validate_feature_values(
        values,
        config,
    ) == []


def test_missing_key_rejected(values, config):

    del values["text_sentiment_score"]

    with pytest.raises(
        InvalidFeatureInputError
    ):

        build_ordered_vector(
            values,
            config,
        )


def test_input_preservation(values, config):

    original = deepcopy(values)

    build_ordered_vector(
        values,
        config,
    )

    assert values == original


def test_ds10_actual_inventory():

    result = inspect_ds10()

    assert result["record_count"] == 3600

    assert result[
        "observed_field_count"
    ] == 20

    assert result[
        "inventory_matches"
    ] is True

    assert result[
        "supervised_training_eligible"
    ] is False


def test_ds10_file_preservation():

    before = DS10_PATH.read_bytes()

    inspect_ds10()

    assert DS10_PATH.read_bytes() == before


def make_ds10_fixture():

    record = {
        field: None
        for field in DS10_FIELD_INVENTORY
    }

    record.update({
        "record_type": "temporal_window",
        "data_origin": "synthetic",
        "actual_evidence_available": False,
        "is_trained_model": False,
        "is_clinical_assessment": False,
    })

    return record


@pytest.mark.parametrize(
    "change",
    [
        "extra_field",
        "missing_field",
        "external_origin",
        "clinical_claim",
        "actual_evidence",
    ],
)
def test_ds10_inventory_mismatch(
    tmp_path,
    change,
):

    record = make_ds10_fixture()

    if change == "extra_field":

        record["unexpected"] = 1

    elif change == "missing_field":

        del record["window_id"]

    elif change == "external_origin":

        record["data_origin"] = "external"

    elif change == "clinical_claim":

        record[
            "is_clinical_assessment"
        ] = True

    elif change == "actual_evidence":

        record[
            "actual_evidence_available"
        ] = True

    path = tmp_path / "windows.jsonl"

    path.write_text(
        json.dumps(record) + "\n",
        encoding="utf-8",
    )

    result = inspect_ds10(path)

    assert result[
        "inventory_matches"
    ] is False

    assert result[
        "supervised_training_eligible"
    ] is False

    assert result[
        "decision"
    ] == "REQUIRES_REASSESSMENT"


def test_empty_ds10_file(tmp_path):

    path = tmp_path / "empty.jsonl"

    path.write_text(
        "",
        encoding="utf-8",
    )

    assert inspect_ds10(path)[
        "inventory_matches"
    ] is False


def test_malformed_ds10_record(tmp_path):

    path = tmp_path / "invalid.jsonl"

    path.write_text(
        "invalid-json\n",
        encoding="utf-8",
    )

    result = inspect_ds10(path)

    assert result["invalid_records"] == 1

    assert result[
        "inventory_matches"
    ] is False
