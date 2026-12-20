
from __future__ import annotations

import json
import math

from copy import deepcopy
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    ROOT_DIR
    / "configs"
    / "modeling"
    / "reference_target_config.json"
)

CONFIG_VERSION = "reference-target-v1.0.0"

TARGET_ID = "REF-TARGET001"

TARGET_SCHEMA_ID = "c4-reference-targets"

TARGET_SCHEMA_VERSION = "1.0.0"

LABEL_SOURCE = "synthetic_reference_state"

EXPECTED_PROHIBITED_CATEGORIES = {
    "synthetic_reference_state",
    "target_label",
    "simulated_prediction",
    "scenario_identity",
    "participant_identity",
    "split_assignment",
    "future_information",
    "downstream_explanation",
}


class TargetConfigurationError(ValueError):
    pass


class InvalidLabelSourceError(ValueError):
    pass


def load_config(path=CONFIG_PATH):

    with Path(path).open(
        "r",
        encoding="utf-8-sig",
    ) as handle:

        return json.load(handle)


def is_finite_number(value):

    return (
        type(value) in (int, float)
        and math.isfinite(value)
    )


def exact_equal(first, second):

    return json.dumps(
        first,
        sort_keys=True,
        allow_nan=False,
    ) == json.dumps(
        second,
        sort_keys=True,
        allow_nan=False,
    )


def validate_config(config):

    if not isinstance(config, dict):

        return ["Configuration must be an object."]

    errors = []

    expected = {
        "config_version": CONFIG_VERSION,
        "target_schema_id": TARGET_SCHEMA_ID,
        "target_schema_version": TARGET_SCHEMA_VERSION,
        "target_id": TARGET_ID,
        "target_name": "synthetic_elevated_state",
        "learning_task": "binary_classification",
        "prediction_unit": "participant_observation_window",
        "prediction_horizon": "current_window",
        "label_definition": {
            "source": LABEL_SOURCE,
            "source_minimum": 0.0,
            "source_maximum": 1.0,
            "positive_threshold": 0.60,
            "positive_operator": "greater_than_or_equal",
            "negative_class": 0,
            "positive_class": 1,
            "missing_label_policy":
                "exclude_from_supervised_training",
        },
        "output_definition": {
            "score_semantics": "probability",
            "positive_class": 1,
            "calibration_status": "not_evaluated",
        },
        "dataset_policy": {
            "candidate_dataset": "DS10",
            "dataset_suitability": "pending",
            "allow_simulated_prediction_as_label": False,
            "allow_real_person_assessment": False,
            "allow_synthetic_as_clinical_ground_truth": False,
            "require_label_provenance": True,
            "require_participant_split": True,
            "require_train_only_preprocessing": True,
        },
        "candidate_models": [
            "logistic_regression",
            "random_forest",
        ],
        "research_boundaries": {
            "data_origin": "synthetic",
            "clinical_assessment": False,
            "clinical_validation": False,
            "empirical_label_validation": False,
        },
    }

    expected_fields = set(expected) | {
        "prohibited_feature_categories"
    }

    if set(config) != expected_fields:

        errors.append(
            "Unexpected configuration fields."
        )

    for key, value in expected.items():

        try:

            matches = exact_equal(
                config.get(key),
                value,
            )

        except (TypeError, ValueError):

            matches = False

        if not matches:

            errors.append(
                f"Invalid configuration field: {key}"
            )

    categories = config.get(
        "prohibited_feature_categories"
    )

    if (
        not isinstance(categories, list)
        or not all(
            isinstance(item, str)
            for item in categories
        )
    ):

        errors.append(
            "Invalid prohibited feature categories."
        )

    elif (
        len(categories) != len(set(categories))
        or set(categories)
        != EXPECTED_PROHIBITED_CATEGORIES
    ):

        errors.append(
            "Prohibited feature category mismatch."
        )

    return errors


def require_valid_config(config):

    errors = validate_config(config)

    if errors:

        raise TargetConfigurationError(
            "; ".join(errors)
        )


def derive_binary_label(
    reference_state,
    config=None,
):

    if config is None:

        config = load_config()

    require_valid_config(config)

    if reference_state is None:

        return None

    if not is_finite_number(reference_state):

        raise InvalidLabelSourceError(
            "Reference state must be finite numeric data."
        )

    definition = config["label_definition"]

    minimum = definition["source_minimum"]

    maximum = definition["source_maximum"]

    if not minimum <= reference_state <= maximum:

        raise InvalidLabelSourceError(
            "Reference state outside permitted range."
        )

    threshold = definition["positive_threshold"]

    return (
        definition["positive_class"]
        if reference_state >= threshold
        else definition["negative_class"]
    )


def build_label_record(
    participant_id,
    observation_id,
    reference_state,
    source_record_id,
    source_kind,
    data_origin,
    config=None,
):

    if config is None:

        config = load_config()

    require_valid_config(config)

    identifiers = {
        "participant_id": participant_id,
        "observation_id": observation_id,
        "source_record_id": source_record_id,
    }

    for name, value in identifiers.items():

        if (
            not isinstance(value, str)
            or not value.strip()
        ):

            raise InvalidLabelSourceError(
                f"Invalid identifier: {name}"
            )

    if source_kind != LABEL_SOURCE:

        raise InvalidLabelSourceError(
            "Unsupported label source."
        )

    if data_origin != "synthetic":

        raise InvalidLabelSourceError(
            "Only synthetic benchmark labels are supported."
        )

    label = derive_binary_label(
        reference_state,
        config,
    )

    return {
        "target_schema_id": config[
            "target_schema_id"
        ],
        "target_schema_version": config[
            "target_schema_version"
        ],
        "target_id": config["target_id"],
        "participant_id": participant_id,
        "observation_id": observation_id,
        "label_value": label,
        "label_status": (
            "available"
            if label is not None
            else "missing"
        ),
        "label_provenance": {
            "source_kind": source_kind,
            "source_record_id": source_record_id,
            "rule_version": CONFIG_VERSION,
            "reference_state": reference_state,
        },
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
    }


def validate_label_record(
    record,
    config=None,
):

    if config is None:

        config = load_config()

    require_valid_config(config)

    if not isinstance(record, dict):

        return ["Label record must be an object."]

    provenance = record.get("label_provenance")

    if not isinstance(provenance, dict):

        return ["Missing label provenance."]

    try:

        expected = build_label_record(
            participant_id=record.get(
                "participant_id"
            ),
            observation_id=record.get(
                "observation_id"
            ),
            reference_state=provenance.get(
                "reference_state"
            ),
            source_record_id=provenance.get(
                "source_record_id"
            ),
            source_kind=provenance.get(
                "source_kind"
            ),
            data_origin=record.get(
                "data_origin"
            ),
            config=config,
        )

        if not exact_equal(record, expected):

            return [
                "Label record does not match "
                "the configured label rule."
            ]

    except (
        InvalidLabelSourceError,
        TypeError,
        ValueError,
    ) as error:

        return [str(error)]

    return []


def get_target_definition(config=None):

    if config is None:

        config = load_config()

    require_valid_config(config)

    return deepcopy(config)
