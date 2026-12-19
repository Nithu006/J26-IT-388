
import sys

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts" / "architecture"),
)


from external_adapter import (
    INTERFACE_VERSION,
    ExternalAdapter,
    AdapterContext,
    FieldMappingAdapter,
    AdapterConfigurationError,
    AdapterUnavailableError,
    UnsupportedExternalInputError,
    InvalidExternalInputError,
    AdapterMappingError,
    InvalidCanonicalOutputError,
    AdapterExecutionError,
    validate_config,
    validate_descriptor,
    apply_field_mapping,
    execute_adapter,
    stable_digest,
    load_config,
)

from validate_external_adapter import (
    make_test_adapter,
    make_test_cases,
)


@pytest.fixture
def config():

    return load_config()


@pytest.fixture
def cases():

    return make_test_cases()


@pytest.fixture
def observation_case(cases):

    component, kind, expected, context = cases[0]

    adapter, record = make_test_adapter(
        component,
        kind,
        expected,
    )

    return adapter, record, context, expected


@pytest.fixture
def prediction_case(cases):

    component, kind, expected, context = cases[4]

    adapter, record = make_test_adapter(
        component,
        kind,
        expected,
    )

    return adapter, record, context, expected


@pytest.fixture
def capability_case(cases):

    component, kind, expected, context = cases[5]

    adapter, record = make_test_adapter(
        component,
        kind,
        expected,
    )

    return adapter, record, context, expected


# ==================================================
# Configuration tests
# ==================================================

def test_interface_version():

    assert INTERFACE_VERSION == (
        "external-adapter-v1.0.0"
    )


def test_valid_configuration(config):

    assert validate_config(config) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("config_version", "unknown"),
        ("interface_version", "unknown"),
        ("strict_version_matching", False),
        ("strict_version_matching", 1),
        ("allow_silent_fallback", True),
        ("allow_synthetic_as_external", True),
        ("components", {}),
        ("components", None),
        ("canonical_contract_versions", {}),
    ],
)
def test_invalid_configuration(
    config,
    field,
    value,
):

    config[field] = value

    assert validate_config(config)


def test_missing_config_field(config):

    del config["components"]

    assert validate_config(config)


def test_unknown_config_field(config):

    config["unexpected"] = True

    assert validate_config(config)


@pytest.mark.parametrize(
    "component",
    ["C1", "C2", "C3"],
)
def test_unverified_integration_status(
    config,
    component,
):

    config["components"][component][
        "integration_status"
    ] = "verified"

    assert validate_config(config)


def test_dependency_type_mismatch(config):

    config["components"]["C3"][
        "dependency_type"
    ] = "indirect"

    assert validate_config(config)


def test_unsupported_component_policy(config):

    config["components"]["C1"][
        "supported_record_types"
    ] = ["prediction"]

    assert validate_config(config)


# ==================================================
# Interface and descriptor tests
# ==================================================

def test_abstract_interface():

    with pytest.raises(TypeError):

        ExternalAdapter()


def test_concrete_adapter(
    observation_case,
):

    adapter, _, _, _ = observation_case

    assert isinstance(
        adapter,
        ExternalAdapter,
    )


def test_valid_descriptor(
    observation_case,
):

    adapter, _, _, _ = observation_case

    assert validate_descriptor(
        adapter.describe()
    ) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("adapter_id", ""),
        ("adapter_version", ""),
        ("source_component", "C9"),
        ("source_schema_id", ""),
        ("mapping_version", ""),
        ("supported_source_versions", ()),
        ("supported_source_versions", ["1.0.0"]),
        ("supported_source_versions", ("1", "1")),
        ("supported_record_types", ()),
        ("supported_record_types", ("prediction",)),
        ("supported_record_types", ("unknown",)),
    ],
)
def test_invalid_descriptor(
    observation_case,
    field,
    value,
):

    adapter, _, _, _ = observation_case

    descriptor = replace(
        adapter.describe(),
        **{field: value},
    )

    assert validate_descriptor(descriptor)


def test_invalid_adapter_configuration(
    observation_case,
):

    adapter, _, _, _ = observation_case

    with pytest.raises(
        AdapterConfigurationError
    ):

        FieldMappingAdapter(
            adapter.describe(),
            mappings={},
        )


def test_invalid_availability(
    observation_case,
):

    adapter, _, _, _ = observation_case

    with pytest.raises(
        AdapterConfigurationError
    ):

        FieldMappingAdapter(
            adapter.describe(),
            mappings={
                "observation": {
                    "participant_id": "person"
                }
            },
            available=1,
        )


def test_provenance_constant_rejected(
    observation_case,
):

    adapter, _, _, _ = observation_case

    with pytest.raises(
        AdapterConfigurationError
    ):

        FieldMappingAdapter(
            adapter.describe(),
            mappings={
                "observation": {
                    "participant_id": "person"
                }
            },
            constants={
                "observation": {
                    "data_origin": "external"
                }
            },
        )


# ==================================================
# Field mapping tests
# ==================================================

def test_basic_mapping():

    result = apply_field_mapping(
        {
            "person_ref": "TEST-P001",
            "reading": 0.25,
        },
        {
            "participant_id": "person_ref",
            "value": "reading",
        },
    )

    assert result == {
        "participant_id": "TEST-P001",
        "value": 0.25,
    }


def test_nested_source_mapping():

    result = apply_field_mapping(
        {
            "source": {
                "identity": "TEST-P001"
            }
        },
        {
            "participant_id": "source.identity"
        },
    )

    assert result["participant_id"] == (
        "TEST-P001"
    )


def test_nested_destination_mapping():

    result = apply_field_mapping(
        {
            "model": "TEST-MODEL"
        },
        {
            "model_information.model_id": "model"
        },
    )

    assert result == {
        "model_information": {
            "model_id": "TEST-MODEL"
        }
    }


@pytest.mark.parametrize(
    "value",
    [
        None,
        0,
        0.0,
        False,
        "",
        [],
        {},
        "සිංහල",
        "தமிழ்",
    ],
)
def test_mapping_preserves_values(value):

    result = apply_field_mapping(
        {"source": value},
        {"destination": "source"},
    )

    assert result["destination"] == value

    assert type(result["destination"]) is type(value)


def test_missing_source_field():

    with pytest.raises(AdapterMappingError):

        apply_field_mapping(
            {"existing": 1},
            {"value": "missing"},
        )


def test_missing_nested_source_field():

    with pytest.raises(AdapterMappingError):

        apply_field_mapping(
            {"parent": {}},
            {"value": "parent.missing"},
        )


def test_invalid_source_path():

    with pytest.raises(AdapterMappingError):

        apply_field_mapping(
            {"source": 1},
            {"value": "source."},
        )


def test_invalid_destination_path():

    with pytest.raises(AdapterMappingError):

        apply_field_mapping(
            {"source": 1},
            {"value..nested": "source"},
        )


def test_destination_path_conflict():

    with pytest.raises(AdapterMappingError):

        apply_field_mapping(
            {"a": 1, "b": 2},
            {
                "output": "a",
                "output.nested": "b",
            },
        )


def test_constant_collision():

    with pytest.raises(AdapterMappingError):

        apply_field_mapping(
            {"version": "1.0.0"},
            {"contract_version": "version"},
            {"contract_version": "2.0.0"},
        )


def test_contract_constant():

    result = apply_field_mapping(
        {"person": "TEST-P001"},
        {"participant_id": "person"},
        {
            "contract_version":
                "observation-v1.0.0"
        },
    )

    assert result["contract_version"] == (
        "observation-v1.0.0"
    )


def test_mapping_defensive_copy():

    payload = {
        "source": {
            "values": [1, 2, 3]
        }
    }

    result = apply_field_mapping(
        payload,
        {"output": "source"},
    )

    result["output"]["values"].append(4)

    assert payload["source"]["values"] == [
        1, 2, 3
    ]


# ==================================================
# External request validation
# ==================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("request_id", ""),
        ("source_component", ""),
        ("source_schema_id", ""),
        ("source_schema_version", ""),
        ("source_record_id", ""),
        ("record_type", ""),
        ("data_origin", "synthetic"),
        ("data_origin", "mixed"),
        ("data_origin", "unknown"),
        ("payload", {}),
        ("payload", []),
        ("payload", None),
    ],
)
def test_invalid_external_record(
    observation_case,
    field,
    value,
):

    adapter, record, context, _ = observation_case

    invalid = replace(
        record,
        **{field: value},
    )

    with pytest.raises(
        InvalidExternalInputError
    ):

        execute_adapter(
            adapter,
            invalid,
            context,
        )

    assert adapter.execution_count == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_component", "C2"),
        ("source_schema_id", "unknown"),
        ("source_schema_version", "2.0.0"),
        ("record_type", "prediction"),
    ],
)
def test_unsupported_external_record(
    observation_case,
    field,
    value,
):

    adapter, record, context, _ = observation_case

    unsupported = replace(
        record,
        **{field: value},
    )

    with pytest.raises(
        UnsupportedExternalInputError
    ):

        execute_adapter(
            adapter,
            unsupported,
            context,
        )

    assert adapter.execution_count == 0


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        object(),
        (1, 2),
        {1: "invalid key"},
    ],
)
def test_invalid_json_payload(
    observation_case,
    invalid_value,
):

    adapter, record, context, _ = observation_case

    record.payload["invalid"] = invalid_value

    with pytest.raises(
        InvalidExternalInputError
    ):

        execute_adapter(
            adapter,
            record,
            context,
        )


# ==================================================
# Successful canonical integration cases
# ==================================================

@pytest.mark.parametrize(
    "case_index",
    range(6),
)
def test_canonical_mapping_cases(
    cases,
    case_index,
):

    component, kind, expected, context = (
        cases[case_index]
    )

    adapter, record = make_test_adapter(
        component,
        kind,
        expected,
    )

    result = execute_adapter(
        adapter,
        record,
        context,
    )

    assert result.canonical_record == expected

    assert result.source_component == component

    assert result.record_type == kind

    assert result.request_id == record.request_id

    assert result.source_record_id == (
        record.source_record_id
    )


def test_deterministic_mapping(
    observation_case,
):

    adapter, record, context, _ = observation_case

    first = execute_adapter(
        adapter,
        record,
        context,
    )

    second = execute_adapter(
        adapter,
        record,
        context,
    )

    assert first == second


def test_source_digest(
    observation_case,
):

    adapter, record, context, _ = observation_case

    result = execute_adapter(
        adapter,
        record,
        context,
    )

    assert result.source_payload_digest == (
        stable_digest(record.payload)
    )

    assert len(result.source_payload_digest) == 64


def test_canonical_digest(
    observation_case,
):

    adapter, record, context, _ = observation_case

    result = execute_adapter(
        adapter,
        record,
        context,
    )

    assert result.canonical_payload_digest == (
        stable_digest(result.canonical_record)
    )


def test_mapping_metadata(
    observation_case,
):

    adapter, record, context, _ = observation_case

    result = execute_adapter(
        adapter,
        record,
        context,
    )

    descriptor = adapter.describe()

    assert result.adapter_id == descriptor.adapter_id

    assert result.adapter_version == (
        descriptor.adapter_version
    )

    assert result.mapping_version == (
        descriptor.mapping_version
    )


# ==================================================
# Context and output rejection tests
# ==================================================

def test_missing_prediction_context(
    prediction_case,
):

    adapter, record, _, _ = prediction_case

    with pytest.raises(
        InvalidExternalInputError
    ):

        execute_adapter(
            adapter,
            record,
        )


def test_missing_feature_context(
    prediction_case,
):

    adapter, record, context, _ = prediction_case

    invalid_context = replace(
        context,
        feature_set=None,
    )

    with pytest.raises(
        InvalidExternalInputError
    ):

        execute_adapter(
            adapter,
            record,
            invalid_context,
        )


def test_missing_capability_prediction(
    capability_case,
):

    adapter, record, context, _ = capability_case

    invalid_context = replace(
        context,
        prediction=None,
    )

    with pytest.raises(
        InvalidExternalInputError
    ):

        execute_adapter(
            adapter,
            record,
            invalid_context,
        )


def test_synthetic_context_rejected(
    prediction_case,
):

    adapter, record, context, _ = prediction_case

    context.observation["data_origin"] = (
        "synthetic"
    )

    with pytest.raises(
        InvalidExternalInputError
    ):

        execute_adapter(
            adapter,
            record,
            context,
        )


def test_invalid_canonical_version(
    observation_case,
):

    adapter, record, context, _ = observation_case

    record.payload["test_record"][
        "contract_version"
    ] = "unknown"

    with pytest.raises(
        InvalidCanonicalOutputError
    ):

        execute_adapter(
            adapter,
            record,
            context,
        )


def test_clinical_claim_rejected(
    observation_case,
):

    adapter, record, context, _ = observation_case

    record.payload["test_record"][
        "is_clinical_assessment"
    ] = True

    with pytest.raises(
        InvalidCanonicalOutputError
    ):

        execute_adapter(
            adapter,
            record,
            context,
        )


def test_canonical_synthetic_origin(
    observation_case,
):

    adapter, record, context, _ = observation_case

    record.payload["test_record"][
        "data_origin"
    ] = "synthetic"

    with pytest.raises(
        InvalidCanonicalOutputError
    ):

        execute_adapter(
            adapter,
            record,
            context,
        )


def test_evidence_component_mismatch(
    observation_case,
):

    adapter, record, context, _ = observation_case

    record.payload["test_record"]["evidence"][0][
        "source_component"
    ] = "C2"

    with pytest.raises(
        InvalidCanonicalOutputError
    ):

        execute_adapter(
            adapter,
            record,
            context,
        )


def test_prediction_participant_mismatch(
    prediction_case,
):

    adapter, record, context, _ = prediction_case

    record.payload["test_record"][
        "participant_id"
    ] = "WRONG-PARTICIPANT"

    with pytest.raises(
        InvalidCanonicalOutputError
    ):

        execute_adapter(
            adapter,
            record,
            context,
        )


def test_prediction_score_out_of_range(
    prediction_case,
):

    adapter, record, context, _ = prediction_case

    record.payload["test_record"]["scores"][0][
        "value"
    ] = 2.0

    with pytest.raises(
        InvalidCanonicalOutputError
    ):

        execute_adapter(
            adapter,
            record,
            context,
        )


def test_model_identity_mismatch(
    capability_case,
):

    adapter, record, context, _ = capability_case

    record.payload["test_record"][
        "model_information"
    ]["model_id"] = "WRONG-MODEL"

    with pytest.raises(
        InvalidCanonicalOutputError
    ):

        execute_adapter(
            adapter,
            record,
            context,
        )


def test_feature_order_mismatch(
    capability_case,
):

    adapter, record, context, _ = capability_case

    record.payload["test_record"][
        "input_information"
    ]["feature_names"].reverse()

    with pytest.raises(
        InvalidCanonicalOutputError
    ):

        execute_adapter(
            adapter,
            record,
            context,
        )


# ==================================================
# Availability and execution boundary
# ==================================================

def test_unavailable_adapter(cases):

    component, kind, expected, context = cases[0]

    adapter, record = make_test_adapter(
        component,
        kind,
        expected,
        available=False,
    )

    with pytest.raises(
        AdapterUnavailableError
    ):

        execute_adapter(
            adapter,
            record,
            context,
        )

    assert adapter.execution_count == 0


def test_invalid_adapter_object(
    observation_case,
):

    _, record, context, _ = observation_case

    with pytest.raises(
        AdapterConfigurationError
    ):

        execute_adapter(
            object(),
            record,
            context,
        )


def test_input_preservation(
    observation_case,
):

    adapter, record, context, _ = observation_case

    original_record = deepcopy(record)

    original_context = deepcopy(context)

    execute_adapter(
        adapter,
        record,
        context,
    )

    assert record == original_record

    assert context == original_context


def test_response_isolation(
    observation_case,
):

    adapter, record, context, expected = (
        observation_case
    )

    result = execute_adapter(
        adapter,
        record,
        context,
    )

    result.canonical_record[
        "participant_id"
    ] = "MODIFIED"

    repeated = execute_adapter(
        adapter,
        record,
        context,
    )

    assert repeated.canonical_record == expected


def test_input_mutation_rejected(
    observation_case,
    monkeypatch,
):

    adapter, record, context, _ = observation_case

    original = deepcopy(record)

    def mutate(record, context):

        record.payload["changed"] = True

        return record.payload["test_record"]

    monkeypatch.setattr(
        adapter,
        "adapt",
        mutate,
    )

    with pytest.raises(
        InvalidCanonicalOutputError
    ):

        execute_adapter(
            adapter,
            record,
            context,
        )

    assert record == original


def test_execution_failure_no_retry(
    observation_case,
    monkeypatch,
):

    adapter, record, context, _ = observation_case

    calls = []

    def fail(record, context):

        calls.append(record.request_id)

        raise RuntimeError(
            "Test execution failure."
        )

    monkeypatch.setattr(
        adapter,
        "adapt",
        fail,
    )

    with pytest.raises(
        AdapterExecutionError
    ):

        execute_adapter(
            adapter,
            record,
            context,
        )

    assert len(calls) == 1


def test_availability_exception(
    observation_case,
    monkeypatch,
):

    adapter, record, context, _ = observation_case

    def fail():

        raise RuntimeError(
            "Availability failure."
        )

    monkeypatch.setattr(
        adapter,
        "is_available",
        fail,
    )

    with pytest.raises(
        AdapterUnavailableError
    ):

        execute_adapter(
            adapter,
            record,
            context,
        )


def test_non_boolean_availability(
    observation_case,
    monkeypatch,
):

    adapter, record, context, _ = observation_case

    monkeypatch.setattr(
        adapter,
        "is_available",
        lambda: "yes",
    )

    with pytest.raises(
        AdapterConfigurationError
    ):

        execute_adapter(
            adapter,
            record,
            context,
        )


def test_digest_key_order():

    assert stable_digest({
        "a": 1,
        "b": 2,
    }) == stable_digest({
        "b": 2,
        "a": 1,
    })


def test_digest_changes_with_payload():

    assert stable_digest({
        "value": 1
    }) != stable_digest({
        "value": 2
    })
