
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
    / "reference_feature_config.json"
)

DS10_PATH = (
    ROOT_DIR
    / "data"
    / "synthetic"
    / "expanded"
    / "temporal_windows.jsonl"
)

CONFIG_VERSION = "reference-features-v1.0.0"

MODALITIES = ("text", "image", "behavior")

FEATURE_DEFINITIONS = (
    ("text_sentiment_score", "text", -1, 1, "normalized_score"),
    ("text_negative_affect_score", "text", 0, 1, "normalized_score"),
    ("text_positive_affect_score", "text", 0, 1, "normalized_score"),
    ("text_topic_variability", "text", 0, 1, "normalized_score"),
    ("image_ocr_sentiment_score", "image", -1, 1, "normalized_score"),
    ("image_visual_affect_score", "image", 0, 1, "normalized_score"),
    ("image_content_variability", "image", 0, 1, "normalized_score"),
    ("image_ocr_text_density", "image", 0, 1, "normalized_score"),
    ("behavior_posting_frequency", "behavior", 0, 100, "posts_per_week"),
    ("behavior_activity_variability", "behavior", 0, 1, "normalized_score"),
    ("behavior_interaction_frequency", "behavior", 0, 100, "interactions_per_week"),
    ("behavior_posting_regularity", "behavior", 0, 1, "normalized_score"),
)

DS10_FIELD_INVENTORY = {
    "record_type": "metadata",
    "window_id": "metadata",
    "participant_id": "metadata",
    "language": "evaluation_group",
    "scenario_name": "prohibited",
    "split": "partition_metadata",
    "sequence_index": "prohibited",
    "window_start": "temporal_metadata",
    "window_end": "temporal_metadata",
    "simulated_modality_mask": "availability_metadata",
    "available_modality_count": "availability_metadata",
    "availability_status": "availability_metadata",
    "simulation_status": "simulation_metadata",
    "simulated_score": "prohibited",
    "previous_valid_window_id": "temporal_metadata",
    "score_change": "prohibited",
    "actual_evidence_available": "provenance_metadata",
    "is_trained_model": "provenance_metadata",
    "data_origin": "provenance_metadata",
    "is_clinical_assessment": "provenance_metadata",
}


class FeatureConfigurationError(ValueError):
    pass


class InvalidFeatureInputError(ValueError):
    pass


def load_config(path=CONFIG_PATH):

    with Path(path).open(
        encoding="utf-8-sig"
    ) as handle:

        return json.load(handle)


def expected_configuration():

    features = [
        {
            "name": name,
            "modality": modality,
            "minimum": float(minimum),
            "maximum": float(maximum),
            "unit": unit,
        }
        for name, modality, minimum, maximum, unit
        in FEATURE_DEFINITIONS
    ]

    return {
        "config_version": CONFIG_VERSION,
        "feature_schema_id": "c4-reference-features",
        "feature_schema_version": "1.0.0",
        "source_dataset": "DS11",
        "dataset_status": "proposed",
        "target_id": "REF-TARGET001",
        "data_origin": "synthetic",
        "allow_unknown_features": False,
        "allow_missing_features": True,
        "allow_boolean_values": False,
        "missing_value": None,
        "is_clinical_assessment": False,
        "ds10_training_eligible": False,
        "ds10_feature_allowlist": [],
        "ds10_field_inventory": deepcopy(
            DS10_FIELD_INVENTORY
        ),
        "features": features,
    }


def validate_config(config):

    if not isinstance(config, dict):

        return ["Configuration must be an object."]

    expected = expected_configuration()

    errors = []

    if set(config) != set(expected):

        errors.append(
            "Unexpected configuration fields."
        )

    for key, expected_value in expected.items():

        try:

            actual = json.dumps(
                config.get(key),
                sort_keys=True,
                allow_nan=False,
            )

            required = json.dumps(
                expected_value,
                sort_keys=True,
                allow_nan=False,
            )

            matches = actual == required

        except (TypeError, ValueError):

            matches = False

        if not matches:

            errors.append(
                f"Invalid configuration field: {key}"
            )

    return errors


def require_valid_config(config):

    errors = validate_config(config)

    if errors:

        raise FeatureConfigurationError(
            "; ".join(errors)
        )


def resolve_config(config=None):

    if config is None:

        config = load_config()

    require_valid_config(config)

    return config


def get_feature_order(config=None):

    config = resolve_config(config)

    return [
        feature["name"]
        for feature in config["features"]
    ]


def validate_feature_values(
    values,
    config=None,
):

    config = resolve_config(config)

    if not isinstance(values, dict):

        return ["Feature values must be an object."]

    errors = []

    expected_names = set(
        get_feature_order(config)
    )

    actual_names = set(values)

    missing = expected_names - actual_names

    unknown = actual_names - expected_names

    if missing:

        errors.append(
            f"Missing feature keys: "
            f"{sorted(missing)}"
        )

    if unknown:

        errors.append(
            f"Unknown or prohibited feature keys: "
            f"{sorted(map(str, unknown))}"
        )

    for definition in config["features"]:

        name = definition["name"]

        if name not in values:

            continue

        value = values[name]

        if value is None:

            continue

        if type(value) not in (int, float):

            errors.append(
                f"Invalid numeric type: {name}"
            )

            continue

        if not (
            definition["minimum"]
            <= value
            <= definition["maximum"]
        ):

            errors.append(
                f"Value outside permitted range: {name}"
            )

            continue

        if not math.isfinite(value):

            errors.append(
                f"Non-finite value: {name}"
            )

    return errors


def build_ordered_vector(
    values,
    config=None,
):

    config = resolve_config(config)

    errors = validate_feature_values(
        values,
        config,
    )

    if errors:

        raise InvalidFeatureInputError(
            "; ".join(errors)
        )

    names = get_feature_order(config)

    vector = [
        float(values[name])
        if values[name] is not None
        else None
        for name in names
    ]

    mask = [
        int(value is not None)
        for value in vector
    ]

    modality_counts = {
        modality: 0
        for modality in MODALITIES
    }

    for definition, available in zip(
        config["features"],
        mask,
    ):

        modality_counts[
            definition["modality"]
        ] += available

    return {
        "feature_schema_id": config[
            "feature_schema_id"
        ],
        "feature_schema_version": config[
            "feature_schema_version"
        ],
        "feature_names": names,
        "values": vector,
        "availability_mask": mask,
        "available_feature_count": sum(mask),
        "missing_feature_count": (
            len(mask) - sum(mask)
        ),
        "available_modalities": [
            modality
            for modality in MODALITIES
            if modality_counts[modality] > 0
        ],
        "modality_feature_counts": modality_counts,
        "input_status": (
            "available"
            if any(mask)
            else "insufficient_input"
        ),
    }


def inspect_ds10(path=DS10_PATH, config=None):

    config = resolve_config(config)

    expected_fields = set(
        config["ds10_field_inventory"]
    )

    observed_fields = set()

    record_count = 0

    invalid_records = 0

    unexpected_fields = set()

    missing_fields = set()

    with Path(path).open(
        encoding="utf-8-sig"
    ) as handle:

        for line in handle:

            if not line.strip():

                continue

            record_count += 1

            try:

                record = json.loads(line)

            except json.JSONDecodeError:

                invalid_records += 1

                continue

            if not isinstance(record, dict):

                invalid_records += 1

                continue

            fields = set(record)

            observed_fields.update(fields)

            unexpected_fields.update(
                fields - expected_fields
            )

            missing_fields.update(
                expected_fields - fields
            )

            if (
                fields != expected_fields
                or record.get("record_type")
                != "temporal_window"
                or record.get("data_origin")
                != "synthetic"
                or record.get(
                    "actual_evidence_available"
                ) is not False
                or record.get(
                    "is_trained_model"
                ) is not False
                or record.get(
                    "is_clinical_assessment"
                ) is not False
            ):

                invalid_records += 1

    inventory_matches = (
        record_count > 0
        and invalid_records == 0
        and observed_fields == expected_fields
    )

    return {
        "dataset_id": "DS10",
        "record_count": record_count,
        "expected_field_count": len(
            expected_fields
        ),
        "observed_field_count": len(
            observed_fields
        ),
        "unexpected_fields": sorted(
            unexpected_fields
        ),
        "missing_fields": sorted(
            missing_fields
        ),
        "invalid_records": invalid_records,
        "inventory_matches": inventory_matches,
        "eligible_model_features": [],
        "supervised_training_eligible": False,
        "decision": (
            "NOT_SUITABLE_AS_IS"
            if inventory_matches
            else "REQUIRES_REASSESSMENT"
        ),
    }


def make_example_feature_values(config=None):

    config = resolve_config(config)

    return {
        feature["name"]: (
            feature["minimum"]
            + feature["maximum"]
        ) / 2
        for feature in config["features"]
    }
