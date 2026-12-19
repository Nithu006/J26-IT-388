
from __future__ import annotations

import hashlib
import json

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from validate_observation_contract import (
    validate_observation,
)

from validate_feature_contract import (
    validate_feature_set,
)

from validate_prediction_contract import (
    validate_prediction,
)

from validate_model_capability import (
    validate_model_capability,
)

from validate_explanation_contract import (
    validate_model_alignment,
)


ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    ROOT_DIR
    / "configs"
    / "architecture"
    / "external_adapter_config.json"
)

INTERFACE_VERSION = "external-adapter-v1.0.0"

CONFIG_VERSION = (
    "external-adapter-config-v1.0.0"
)

CANONICAL_VERSIONS = {
    "observation": "observation-v1.0.0",
    "feature_set": "feature-v1.0.0",
    "prediction": "prediction-v1.0.0",
    "model_capability": "model-capability-v1.0.0",
}

COMPONENT_POLICIES = {
    "C1": {
        "dependency_type": "indirect",
        "record_types": {
            "observation",
            "feature_set",
        },
        "modality": "text",
    },
    "C2": {
        "dependency_type": "indirect",
        "record_types": {
            "observation",
            "feature_set",
        },
        "modality": "behavior",
    },
    "C3": {
        "dependency_type": "direct",
        "record_types": {
            "prediction",
            "model_capability",
        },
        "modality": None,
    },
}


# ==================================================
# 1. Exception hierarchy
# ==================================================

class ExternalAdapterError(Exception):
    """Base exception for adapter failures."""


class AdapterConfigurationError(
    ExternalAdapterError
):
    """Invalid adapter configuration."""


class AdapterUnavailableError(
    ExternalAdapterError
):
    """Adapter is not available."""


class UnsupportedExternalInputError(
    ExternalAdapterError
):
    """Unsupported external input or version."""


class InvalidExternalInputError(
    ExternalAdapterError
):
    """Malformed external input."""


class AdapterMappingError(
    ExternalAdapterError
):
    """External-to-canonical mapping failed."""


class InvalidCanonicalOutputError(
    ExternalAdapterError
):
    """Mapped output violates canonical contracts."""


class AdapterExecutionError(
    ExternalAdapterError
):
    """Unexpected adapter execution failure."""


# ==================================================
# 2. Adapter data structures
# ==================================================

@dataclass(frozen=True)
class AdapterDescriptor:

    adapter_id: str
    adapter_version: str
    source_component: str
    source_schema_id: str
    supported_source_versions: tuple[str, ...]
    supported_record_types: tuple[str, ...]
    mapping_version: str


@dataclass(frozen=True)
class ExternalRecord:

    request_id: str
    source_component: str
    source_schema_id: str
    source_schema_version: str
    source_record_id: str
    record_type: str
    payload: dict
    data_origin: str


@dataclass(frozen=True)
class AdapterContext:

    observation: dict | None = None
    feature_set: dict | None = None
    prediction: dict | None = None


@dataclass(frozen=True)
class AdapterResult:

    request_id: str
    adapter_id: str
    adapter_version: str
    mapping_version: str
    source_component: str
    source_schema_id: str
    source_schema_version: str
    source_record_id: str
    record_type: str
    source_payload_digest: str
    canonical_payload_digest: str
    canonical_record: dict


# ==================================================
# 3. Abstract adapter interface
# ==================================================

class ExternalAdapter(ABC):

    @abstractmethod
    def describe(self) -> AdapterDescriptor:
        raise NotImplementedError

    @abstractmethod
    def is_available(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def adapt(
        self,
        record: ExternalRecord,
        context: AdapterContext,
    ) -> dict:
        raise NotImplementedError


# ==================================================
# 4. General utility functions
# ==================================================

def is_non_empty_string(value):

    return (
        isinstance(value, str)
        and bool(value.strip())
    )


def stable_digest(value):

    serialized = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def validate_json_value(value):

    if value is None:
        return

    if type(value) in (
        str,
        int,
        bool,
    ):
        return

    if type(value) is float:

        if not (
            float("-inf")
            < value
            < float("inf")
        ):
            raise ValueError(
                "Non-finite JSON number."
            )

        return

    if isinstance(value, list):

        for item in value:
            validate_json_value(item)

        return

    if isinstance(value, dict):

        for key, item in value.items():

            if not isinstance(key, str):
                raise ValueError(
                    "JSON keys must be strings."
                )

            validate_json_value(item)

        return

    raise ValueError(
        "Unsupported JSON value type."
    )


def load_config(path=CONFIG_PATH):

    with Path(path).open(
        "r",
        encoding="utf-8-sig",
    ) as file:

        return json.load(file)


# ==================================================
# 5. Configuration validation
# ==================================================

def validate_config(config):

    errors = []

    if not isinstance(config, dict):
        return [
            "Configuration must be a dictionary."
        ]

    required_fields = {
        "config_version",
        "interface_version",
        "strict_version_matching",
        "allow_silent_fallback",
        "allow_synthetic_as_external",
        "components",
        "canonical_contract_versions",
    }

    if set(config) != required_fields:
        return [
            "Invalid configuration fields."
        ]

    if config["config_version"] != CONFIG_VERSION:
        errors.append(
            "Unsupported configuration version."
        )

    if config["interface_version"] != INTERFACE_VERSION:
        errors.append(
            "Unsupported interface version."
        )

    if config["strict_version_matching"] is not True:
        errors.append(
            "Strict version matching is required."
        )

    if config["allow_silent_fallback"] is not False:
        errors.append(
            "Silent fallback is prohibited."
        )

    if config["allow_synthetic_as_external"] is not False:
        errors.append(
            "Synthetic-as-external mapping is prohibited."
        )

    if (
        config["canonical_contract_versions"]
        != CANONICAL_VERSIONS
    ):
        errors.append(
            "Canonical contract versions do not match."
        )

    components = config["components"]

    if not isinstance(components, dict):

        errors.append(
            "Components must be a dictionary."
        )

        return errors

    if set(components) != set(COMPONENT_POLICIES):

        errors.append(
            "Expected components C1, C2 and C3."
        )

        return errors

    for component, policy in COMPONENT_POLICIES.items():

        item = components[component]

        if not isinstance(item, dict):

            errors.append(
                f"{component}: invalid configuration."
            )

            continue

        if set(item) != {
            "name",
            "dependency_type",
            "supported_record_types",
            "integration_status",
        }:

            errors.append(
                f"{component}: invalid fields."
            )

            continue

        if not is_non_empty_string(item["name"]):

            errors.append(
                f"{component}: invalid name."
            )

        if (
            item["dependency_type"]
            != policy["dependency_type"]
        ):

            errors.append(
                f"{component}: dependency mismatch."
            )

        record_types = item[
            "supported_record_types"
        ]

        if (
            not isinstance(record_types, list)
            or not all(
                isinstance(value, str)
                for value in record_types
            )
            or len(record_types)
            != len(policy["record_types"])
            or set(record_types)
            != policy["record_types"]
        ):

            errors.append(
                f"{component}: unsupported record types."
            )

        if item["integration_status"] != "unverified":

            errors.append(
                f"{component}: integration is not "
                "independently verified."
            )

    return errors


# ==================================================
# 6. Descriptor validation
# ==================================================

def validate_descriptor(descriptor):

    errors = []

    if not isinstance(
        descriptor,
        AdapterDescriptor,
    ):

        return [
            "Invalid adapter descriptor."
        ]

    for field in (
        "adapter_id",
        "adapter_version",
        "source_component",
        "source_schema_id",
        "mapping_version",
    ):

        if not is_non_empty_string(
            getattr(descriptor, field)
        ):

            errors.append(
                f"{field} must be a non-empty string."
            )

    if errors:
        return errors

    component = descriptor.source_component

    if component not in COMPONENT_POLICIES:

        return [
            "Unsupported source component."
        ]

    for field in (
        "supported_source_versions",
        "supported_record_types",
    ):

        values = getattr(descriptor, field)

        if (
            not isinstance(values, tuple)
            or not values
            or not all(
                is_non_empty_string(value)
                for value in values
            )
        ):

            errors.append(
                f"{field} must be a non-empty "
                "tuple of strings."
            )

            continue

        if len(values) != len(set(values)):

            errors.append(
                f"{field} contains duplicates."
            )

    if errors:
        return errors

    if not set(
        descriptor.supported_record_types
    ).issubset(
        COMPONENT_POLICIES[
            component
        ]["record_types"]
    ):

        errors.append(
            "Record type is not permitted "
            "for this component."
        )

    return errors


# ==================================================
# 7. External input validation
# ==================================================

def validate_external_record(
    record,
    descriptor,
):

    if not isinstance(record, ExternalRecord):

        raise InvalidExternalInputError(
            "Invalid external record type."
        )

    for field in (
        "request_id",
        "source_component",
        "source_schema_id",
        "source_schema_version",
        "source_record_id",
        "record_type",
        "data_origin",
    ):

        if not is_non_empty_string(
            getattr(record, field)
        ):

            raise InvalidExternalInputError(
                f"Invalid field: {field}."
            )

    if record.data_origin != "external":

        raise InvalidExternalInputError(
            "Only externally sourced records "
            "are accepted by this boundary."
        )

    if not isinstance(record.payload, dict):

        raise InvalidExternalInputError(
            "Payload must be a dictionary."
        )

    if not record.payload:

        raise InvalidExternalInputError(
            "Payload must not be empty."
        )

    try:

        validate_json_value(record.payload)

    except (ValueError, RecursionError) as error:

        raise InvalidExternalInputError(
            "Payload is not valid JSON data."
        ) from error

    if (
        record.source_component
        != descriptor.source_component
    ):

        raise UnsupportedExternalInputError(
            "Source component mismatch."
        )

    if (
        record.source_schema_id
        != descriptor.source_schema_id
    ):

        raise UnsupportedExternalInputError(
            "Source schema mismatch."
        )

    if (
        record.source_schema_version
        not in descriptor.supported_source_versions
    ):

        raise UnsupportedExternalInputError(
            "Unsupported source schema version."
        )

    if (
        record.record_type
        not in descriptor.supported_record_types
    ):

        raise UnsupportedExternalInputError(
            "Unsupported external record type."
        )


# ==================================================
# 8. Context validation
# ==================================================

def require_valid_context(
    record_type,
    context,
):

    if not isinstance(context, AdapterContext):

        raise InvalidExternalInputError(
            "Invalid adapter context."
        )

    if record_type in (
        "feature_set",
        "prediction",
        "model_capability",
    ):

        if not isinstance(
            context.observation,
            dict,
        ):

            raise InvalidExternalInputError(
                "Canonical observation is required."
            )

        errors = validate_observation(
            context.observation
        )

        if errors:

            raise InvalidExternalInputError(
                "; ".join(errors)
            )

        if (
            context.observation["data_origin"]
            != "external"
        ):

            raise InvalidExternalInputError(
                "External adaptation requires "
                "an external observation."
            )

    if record_type in (
        "prediction",
        "model_capability",
    ):

        if not isinstance(
            context.feature_set,
            dict,
        ):

            raise InvalidExternalInputError(
                "Canonical feature set is required."
            )

        errors = validate_feature_set(
            context.feature_set,
            context.observation,
        )

        if errors:

            raise InvalidExternalInputError(
                "; ".join(errors)
            )

        if (
            context.feature_set["data_origin"]
            != "external"
        ):

            raise InvalidExternalInputError(
                "External adaptation requires "
                "an external feature set."
            )

        if any(
            feature["extraction_status"] == "simulated"
            for feature
            in context.feature_set["features"]
        ):

            raise InvalidExternalInputError(
                "Simulated features are prohibited."
            )

    if record_type == "model_capability":

        if not isinstance(
            context.prediction,
            dict,
        ):

            raise InvalidExternalInputError(
                "Canonical prediction is required."
            )

        errors = validate_prediction(
            context.prediction,
            context.feature_set,
            context.observation,
        )

        if errors:

            raise InvalidExternalInputError(
                "; ".join(errors)
            )

        if (
            context.prediction["prediction_origin"]
            != "external_model"
            or context.prediction["data_origin"]
            != "external"
        ):

            raise InvalidExternalInputError(
                "An external-model prediction "
                "is required."
            )


# ==================================================
# 9. Canonical output validation
# ==================================================

def validate_canonical_output(
    output,
    record,
    context,
):

    if not isinstance(output, dict):

        raise InvalidCanonicalOutputError(
            "Canonical output must be a dictionary."
        )

    try:

        validate_json_value(output)

    except (ValueError, RecursionError) as error:

        raise InvalidCanonicalOutputError(
            "Canonical output is not valid JSON."
        ) from error

    record_type = record.record_type

    expected_version = CANONICAL_VERSIONS[
        record_type
    ]

    if (
        output.get("contract_version")
        != expected_version
    ):

        raise InvalidCanonicalOutputError(
            "Canonical contract version mismatch."
        )

    if record_type == "observation":

        errors = validate_observation(output)

    elif record_type == "feature_set":

        errors = validate_feature_set(
            output,
            context.observation,
        )

    elif record_type == "prediction":

        errors = validate_prediction(
            output,
            context.feature_set,
            context.observation,
        )

    elif record_type == "model_capability":

        errors = validate_model_capability(
            output
        )

        if not errors:

            errors = validate_model_alignment(
                context.prediction,
                context.feature_set,
                output,
            )

    else:

        raise InvalidCanonicalOutputError(
            "Unsupported canonical record type."
        )

    if errors:

        raise InvalidCanonicalOutputError(
            "; ".join(errors)
        )

    if record_type != "model_capability":

        if output["data_origin"] != "external":

            raise InvalidCanonicalOutputError(
                "Canonical external provenance "
                "is required."
            )

    if output["is_clinical_assessment"] is not False:

        raise InvalidCanonicalOutputError(
            "Clinical assessment claims "
            "are prohibited."
        )

    if record_type == "observation":

        expected_modality = COMPONENT_POLICIES[
            record.source_component
        ]["modality"]

        for evidence in output["evidence"]:

            if (
                evidence["source_component"]
                != record.source_component
            ):

                raise InvalidCanonicalOutputError(
                    "Evidence source component mismatch."
                )

            if evidence["modality"] != expected_modality:

                raise InvalidCanonicalOutputError(
                    "Evidence modality mismatch."
                )

            if evidence["data_origin"] != "external":

                raise InvalidCanonicalOutputError(
                    "Synthetic evidence is prohibited."
                )

    elif record_type == "feature_set":

        expected_modality = COMPONENT_POLICIES[
            record.source_component
        ]["modality"]

        evidence_index = {
            evidence["evidence_id"]: evidence
            for evidence
            in context.observation["evidence"]
        }

        for feature in output["features"]:

            if feature["modality"] != expected_modality:

                raise InvalidCanonicalOutputError(
                    "Feature modality mismatch."
                )

            if feature["data_origin"] != "external":

                raise InvalidCanonicalOutputError(
                    "Synthetic features are prohibited."
                )

            if (
                feature["extraction_status"]
                == "simulated"
            ):

                raise InvalidCanonicalOutputError(
                    "Simulated extraction is prohibited."
                )

            for evidence_id in feature["evidence_ids"]:

                evidence = evidence_index[
                    evidence_id
                ]

                if (
                    evidence["source_component"]
                    != record.source_component
                ):

                    raise InvalidCanonicalOutputError(
                        "Feature evidence source mismatch."
                    )

    elif record_type == "prediction":

        if (
            output["prediction_origin"]
            != "external_model"
        ):

            raise InvalidCanonicalOutputError(
                "External-model prediction required."
            )

        if (
            output["model_information"][
                "source_component"
            ]
            != "C3"
        ):

            raise InvalidCanonicalOutputError(
                "Prediction model source mismatch."
            )

    elif record_type == "model_capability":

        model = output["model_information"]

        if (
            model["prediction_origin"]
            != "external_model"
            or model["source_component"] != "C3"
            or model["is_trained_model"] is not True
        ):

            raise InvalidCanonicalOutputError(
                "External trained-model metadata "
                "is required."
            )


# ==================================================
# 10. Explicit field mapping
# ==================================================

def get_path_value(
    payload,
    path,
):

    if not is_non_empty_string(path):

        raise AdapterMappingError(
            "Invalid source field path."
        )

    current = payload

    for part in path.split("."):

        if (
            not part
            or not isinstance(current, dict)
            or part not in current
        ):

            raise AdapterMappingError(
                f"Required source field missing: {path}"
            )

        current = current[part]

    return deepcopy(current)


def set_path_value(
    output,
    path,
    value,
):

    if not is_non_empty_string(path):

        raise AdapterMappingError(
            "Invalid destination field path."
        )

    parts = path.split(".")

    if any(not part for part in parts):

        raise AdapterMappingError(
            "Invalid destination field path."
        )

    current = output

    for part in parts[:-1]:

        if part not in current:
            current[part] = {}

        if not isinstance(current[part], dict):

            raise AdapterMappingError(
                f"Destination path conflict: {path}"
            )

        current = current[part]

    final_key = parts[-1]

    if final_key in current:

        raise AdapterMappingError(
            f"Duplicate destination field: {path}"
        )

    current[final_key] = deepcopy(value)


def apply_field_mapping(
    payload,
    field_mapping,
    constants=None,
):

    if not isinstance(payload, dict):

        raise AdapterMappingError(
            "Payload must be a dictionary."
        )

    if (
        not isinstance(field_mapping, dict)
        or not field_mapping
    ):

        raise AdapterMappingError(
            "Field mapping must be non-empty."
        )

    if constants is None:
        constants = {}

    if not isinstance(constants, dict):

        raise AdapterMappingError(
            "Constants must be a dictionary."
        )

    output = {}

    for destination, source in field_mapping.items():

        value = get_path_value(
            payload,
            source,
        )

        set_path_value(
            output,
            destination,
            value,
        )

    for destination, value in constants.items():

        set_path_value(
            output,
            destination,
            value,
        )

    return output


# ==================================================
# 11. Configurable concrete adapter
# ==================================================

class FieldMappingAdapter(ExternalAdapter):
    """
    Explicit external-to-canonical field mapper.

    Mapping definitions are supplied by the caller.

    No upstream API structure is assumed.
    """

    def __init__(
        self,
        descriptor,
        mappings,
        constants=None,
        available=True,
    ):

        errors = validate_descriptor(
            descriptor
        )

        if errors:

            raise AdapterConfigurationError(
                "; ".join(errors)
            )

        if type(available) is not bool:

            raise AdapterConfigurationError(
                "Availability must be boolean."
            )

        if not isinstance(mappings, dict):

            raise AdapterConfigurationError(
                "Mappings must be a dictionary."
            )

        if set(mappings) != set(
            descriptor.supported_record_types
        ):

            raise AdapterConfigurationError(
                "Mappings must match supported "
                "record types."
            )

        for record_type, mapping in mappings.items():

            if (
                not isinstance(mapping, dict)
                or not mapping
                or not all(
                    is_non_empty_string(destination)
                    and is_non_empty_string(source)
                    for destination, source
                    in mapping.items()
                )
            ):

                raise AdapterConfigurationError(
                    f"Invalid mapping: {record_type}"
                )

        if constants is None:
            constants = {}

        if not isinstance(constants, dict):

            raise AdapterConfigurationError(
                "Constants must be a dictionary."
            )

        if not set(constants).issubset(
            descriptor.supported_record_types
        ):

            raise AdapterConfigurationError(
                "Unsupported constants record type."
            )

        for record_type, values in constants.items():

            if not isinstance(values, dict):

                raise AdapterConfigurationError(
                    f"Invalid constants: {record_type}"
                )

            # Constants may describe the output
            # contract version, but may not invent
            # provenance, model identity or scores.

            if set(values) - {"contract_version"}:

                raise AdapterConfigurationError(
                    "Only contract_version may "
                    "be supplied as a constant."
                )

            if (
                "contract_version" in values
                and values["contract_version"]
                != CANONICAL_VERSIONS[record_type]
            ):

                raise AdapterConfigurationError(
                    "Invalid canonical version constant."
                )

        self._descriptor = descriptor
        self._mappings = deepcopy(mappings)
        self._constants = deepcopy(constants)
        self._available = available

        self.execution_count = 0

    def describe(self):

        return self._descriptor

    def is_available(self):

        return self._available

    def adapt(
        self,
        record,
        context,
    ):

        if not self.is_available():

            raise AdapterUnavailableError(
                "Adapter is unavailable."
            )

        validate_external_record(
            record,
            self._descriptor,
        )

        self.execution_count += 1

        return apply_field_mapping(
            record.payload,
            self._mappings[record.record_type],
            self._constants.get(
                record.record_type,
                {},
            ),
        )


# ==================================================
# 12. Controlled execution boundary
# ==================================================

def execute_adapter(
    adapter,
    record,
    context=None,
):

    if not isinstance(adapter, ExternalAdapter):

        raise AdapterConfigurationError(
            "Invalid external adapter."
        )

    if context is None:
        context = AdapterContext()

    try:

        config_errors = validate_config(
            load_config()
        )

        descriptor = adapter.describe()

    except Exception as error:

        raise AdapterConfigurationError(
            "Adapter configuration could "
            "not be loaded."
        ) from error

    if config_errors:

        raise AdapterConfigurationError(
            "; ".join(config_errors)
        )

    errors = validate_descriptor(
        descriptor
    )

    if errors:

        raise AdapterConfigurationError(
            "; ".join(errors)
        )

    validate_external_record(
        record,
        descriptor,
    )

    require_valid_context(
        record.record_type,
        context,
    )

    original_record = deepcopy(record)
    original_context = deepcopy(context)

    try:

        available = adapter.is_available()

    except Exception as error:

        raise AdapterUnavailableError(
            "Availability check failed."
        ) from error

    if type(available) is not bool:

        raise AdapterConfigurationError(
            "Availability must be boolean."
        )

    if not available:

        raise AdapterUnavailableError(
            "Adapter is unavailable."
        )

    working_record = deepcopy(record)
    working_context = deepcopy(context)

    try:

        output = adapter.adapt(
            working_record,
            working_context,
        )

    except ExternalAdapterError:

        raise

    except Exception as error:

        raise AdapterExecutionError(
            "Adapter execution failed."
        ) from error

    if (
        working_record != original_record
        or working_context != original_context
        or record != original_record
        or context != original_context
    ):

        raise InvalidCanonicalOutputError(
            "Adapter modified its input records."
        )

    validate_canonical_output(
        output,
        original_record,
        original_context,
    )

    return AdapterResult(
        request_id=record.request_id,
        adapter_id=descriptor.adapter_id,
        adapter_version=descriptor.adapter_version,
        mapping_version=descriptor.mapping_version,
        source_component=record.source_component,
        source_schema_id=record.source_schema_id,
        source_schema_version=record.source_schema_version,
        source_record_id=record.source_record_id,
        record_type=record.record_type,
        source_payload_digest=stable_digest(
            original_record.payload
        ),
        canonical_payload_digest=stable_digest(
            output
        ),
        canonical_record=deepcopy(output),
    )
