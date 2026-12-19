
from __future__ import annotations

import sys

from copy import deepcopy
from dataclasses import replace

from external_adapter import (
    INTERFACE_VERSION,
    AdapterDescriptor,
    AdapterContext,
    ExternalRecord,
    FieldMappingAdapter,
    UnsupportedExternalInputError,
    InvalidExternalInputError,
    execute_adapter,
    load_config,
    validate_config,
)

from validate_prediction_contract import (
    OBSERVATION_EXAMPLE_PATH,
    FEATURE_EXAMPLE_PATH,
    EXAMPLE_PATH as PREDICTION_EXAMPLE_PATH,
    load_json,
)

from validate_model_capability import (
    EXAMPLE_PATH as CAPABILITY_EXAMPLE_PATH,
)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def make_hypothetical_external_inputs():
    """
    Test-only contract fixtures.

    External metadata is hypothetical and must
    not be interpreted as verified upstream data.

    No dataset files are modified.
    """

    observation = load_json(
        OBSERVATION_EXAMPLE_PATH
    )

    feature_set = load_json(
        FEATURE_EXAMPLE_PATH
    )

    observation["data_origin"] = "external"

    for evidence in observation["evidence"]:

        evidence["data_origin"] = "external"

        if evidence["modality"] == "text":

            evidence["source_component"] = "C1"

        elif evidence["modality"] == "behavior":

            evidence["source_component"] = "C2"

        else:

            evidence["source_component"] = "C3"
    
    
    feature_set["data_origin"] = "external"

    for feature in feature_set["features"]:

        feature["data_origin"] = "external"

        if feature["value_status"] == "available":

            # Hypothetical external extraction metadata.
            # Used exclusively for contract testing.
            # No actual feature extraction is performed.

            feature["extraction_status"] = "computed"

            feature["extraction_method"] = (
                "test_external_extractor"
            )

            feature["extractor_version"] = (
                "test-external-v1.0.0"
            )


    prediction = load_json(
        PREDICTION_EXAMPLE_PATH
    )

    prediction["prediction_origin"] = (
        "external_model"
    )

    prediction["execution_mode"] = "integrated"

    prediction["data_origin"] = "external"

    prediction["model_information"].update({
        "provider_id": "test-external-provider",
        "source_component": "C3",
        "model_id": "test-external-model",
        "model_version": "1.0.0",
        "is_trained_model": True,
        "preprocessing_version": "1.0.0",
    })

    capability = load_json(
        CAPABILITY_EXAMPLE_PATH
    )

    capability["model_information"].update({
        "model_id": "test-external-model",
        "model_version": "1.0.0",
        "model_family": "unknown",
        "prediction_origin": "external_model",
        "source_component": "C3",
        "is_trained_model": True,
    })

    capability["input_information"].update({
        "feature_schema_id": feature_set[
            "feature_schema_id"
        ],
        "feature_schema_version": feature_set[
            "feature_schema_version"
        ],
        "feature_names": list(
            feature_set["feature_order"]
        ),
        "preprocessing_id": "test-preprocessor",
        "preprocessing_version": "1.0.0",
    })

    capability["capabilities"][
        "feature_metadata_available"
    ] = True

    capability["capabilities"][
        "preprocessing_available"
    ] = True

    return (
        observation,
        feature_set,
        prediction,
        capability,
    )


def make_component_observation(
    observation,
    component,
):

    modality = {
        "C1": "text",
        "C2": "behavior",
    }[component]

    result = deepcopy(observation)

    result["evidence"] = [
        evidence
        for evidence in result["evidence"]
        if evidence["modality"] == modality
    ]

    for name in result["modality_status"]:

        result["modality_status"][name] = (
            "available"
            if name == modality
            else "unavailable"
        )

    return result


def make_component_features(
    feature_set,
    component,
):

    modality = {
        "C1": "text",
        "C2": "behavior",
    }[component]

    result = deepcopy(feature_set)

    result["features"] = [
        feature
        for feature in result["features"]
        if feature["modality"] == modality
    ]

    result["feature_order"] = [
        feature["feature_name"]
        for feature in result["features"]
    ]

    result["feature_schema_id"] = (
        f"test-{component.lower()}-features"
    )

    result["feature_set_id"] = (
        f"TEST-{component}-FSET001"
    )

    return result


def make_test_adapter(
    component,
    record_type,
    canonical_record,
    available=True,
):
    """
    Construct a hypothetical source mapping.

    The test source format wraps fields in a
    test_record object. This is not an actual
    upstream component API specification.
    """

    descriptor = AdapterDescriptor(
        adapter_id=(
            f"test-{component.lower()}-adapter"
        ),
        adapter_version="1.0.0",
        source_component=component,
        source_schema_id=(
            f"test-{component.lower()}-schema"
        ),
        supported_source_versions=(
            "1.0.0",
        ),
        supported_record_types=(
            record_type,
        ),
        mapping_version="1.0.0",
    )

    payload = {
        "test_record": deepcopy(
            canonical_record
        )
    }

    mapping = {
        field: f"test_record.{field}"
        for field in canonical_record
    }

    adapter = FieldMappingAdapter(
        descriptor=descriptor,
        mappings={
            record_type: mapping,
        },
        available=available,
    )

    record = ExternalRecord(
        request_id=(
            f"TEST-{component}-REQ001"
        ),
        source_component=component,
        source_schema_id=(
            descriptor.source_schema_id
        ),
        source_schema_version="1.0.0",
        source_record_id=(
            f"TEST-{component}-SOURCE001"
        ),
        record_type=record_type,
        payload=payload,
        data_origin="external",
    )

    return adapter, record


def make_test_cases():

    (
        observation,
        feature_set,
        prediction,
        capability,
    ) = make_hypothetical_external_inputs()

    cases = []

    for component in ("C1", "C2"):

        component_observation = (
            make_component_observation(
                observation,
                component,
            )
        )

        component_features = (
            make_component_features(
                feature_set,
                component,
            )
        )

        cases.append((
            component,
            "observation",
            component_observation,
            AdapterContext(),
        ))

        cases.append((
            component,
            "feature_set",
            component_features,
            AdapterContext(
                observation=component_observation
            ),
        ))

    cases.append((
        "C3",
        "prediction",
        prediction,
        AdapterContext(
            observation=observation,
            feature_set=feature_set,
        ),
    ))

    cases.append((
        "C3",
        "model_capability",
        capability,
        AdapterContext(
            observation=observation,
            feature_set=feature_set,
            prediction=prediction,
        ),
    ))

    return cases


def main():

    print("=" * 60)
    print("C4 - EXTERNAL ADAPTER VALIDATION")
    print("=" * 60)

    print(
        "\nFixture mode: hypothetical external records"
    )

    print(
        "Actual upstream integration: NOT VERIFIED"
    )

    try:

        errors = validate_config(
            load_config()
        )

        require(
            not errors,
            "; ".join(errors),
        )

        validated = 0

        for (
            component,
            record_type,
            expected,
            context,
        ) in make_test_cases():

            adapter, record = make_test_adapter(
                component,
                record_type,
                expected,
            )

            original_record = deepcopy(record)
            original_context = deepcopy(context)

            result = execute_adapter(
                adapter,
                record,
                context,
            )

            repeated = execute_adapter(
                adapter,
                record,
                context,
            )

            require(
                result.canonical_record == expected,
                "Canonical mapping mismatch.",
            )

            require(
                result == repeated,
                "Deterministic mapping failed.",
            )

            require(
                record == original_record
                and context == original_context,
                "Input preservation failed.",
            )

            require(
                len(result.source_payload_digest) == 64,
                "Invalid source digest.",
            )

            require(
                len(result.canonical_payload_digest) == 64,
                "Invalid canonical digest.",
            )

            require(
                result.source_component == component,
                "Source component mismatch.",
            )

            try:

                execute_adapter(
                    adapter,
                    replace(
                        record,
                        source_schema_version="99.0.0",
                    ),
                    context,
                )

            except UnsupportedExternalInputError:

                pass

            else:

                raise ValueError(
                    "Unsupported version was accepted."
                )

            try:

                execute_adapter(
                    adapter,
                    replace(
                        record,
                        data_origin="synthetic",
                    ),
                    context,
                )

            except InvalidExternalInputError:

                pass

            else:

                raise ValueError(
                    "Synthetic source was accepted."
                )

            require(
                adapter.execution_count == 2,
                "Invalid requests reached the mapper.",
            )

            validated += 1

            print(
                f"{component} / {record_type}: PASSED"
            )

        print("\nVALIDATION PASSED")

        print(
            "Interface version:",
            INTERFACE_VERSION,
        )

        print("Components covered: 3")

        print(
            "Adapter cases validated:",
            validated,
        )

        print("Canonical validation: PASSED")
        print("Deterministic mapping: PASSED")
        print("Input preservation: PASSED")
        print("Version enforcement: PASSED")
        print("Synthetic source rejection: PASSED")
        print("Provenance metadata: PASSED")
        print("Silent fallback: disabled")
        print("Actual upstream compatibility: NOT VERIFIED")
        print("Actual trained model execution: false")
        print("Clinical assessment: false")

        return 0

    except Exception as error:

        print(
            f"\nVALIDATION FAILED: {error}"
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
