
import sys
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts" / "architecture"),
)


from validate_model_capability import (
    EXAMPLE_PATH,
    load_json,
    validate_model_capability,
    assess_explanation_methods,
)


@pytest.fixture
def capability():
    return load_json(EXAMPLE_PATH)


@pytest.fixture
def reference_model(capability):
    capability["model_information"].update({
        "model_id": "TEST-REFERENCE-MODEL",
        "model_version": "1.0.0",
        "model_family": "linear",
        "prediction_origin": "reference_model",
        "source_component": "C4",
        "is_trained_model": True,
    })

    capability["input_information"].update({
        "feature_schema_id": "TEST-FEATURES",
        "feature_schema_version": "1.0.0",
        "feature_names": [
            "text_feature",
            "behavior_feature",
        ],
        "preprocessing_id": "TEST-PREPROCESSOR",
        "preprocessing_version": "1.0.0",
    })

    capability["output_information"][
        "supported_score_semantics"
    ] = ["probability"]

    for name in capability["capabilities"]:
        capability["capabilities"][name] = True

    capability[
        "supported_explanation_methods"
    ] = [
        "shap_model_agnostic",
        "lime_tabular",
    ]

    return capability


def test_valid_simulated_capability(capability):
    assert validate_model_capability(
        capability
    ) == []


def test_contract_version_rejected(capability):
    capability["contract_version"] = "unknown"

    assert validate_model_capability(capability)


def test_missing_required_field(capability):
    del capability["capability_id"]

    assert validate_model_capability(capability)


def test_unknown_field_rejected(capability):
    capability["unexpected"] = True

    assert validate_model_capability(capability)


def test_empty_identifier_rejected(capability):
    capability["capability_id"] = " "

    assert validate_model_capability(capability)


def test_simulated_trained_claim_rejected(capability):
    capability["model_information"][
        "is_trained_model"
    ] = True

    assert validate_model_capability(capability)


def test_simulated_family_mismatch(capability):
    capability["model_information"][
        "model_family"
    ] = "tree"

    assert validate_model_capability(capability)


def test_simulated_model_object_rejected(capability):
    capability["capabilities"][
        "model_object_available"
    ] = True

    assert validate_model_capability(capability)


def test_simulated_probability_rejected(capability):
    capability["output_information"][
        "supported_score_semantics"
    ] = ["probability"]

    assert validate_model_capability(capability)


@pytest.mark.parametrize(
    "method",
    [
        "shap_model_agnostic",
        "shap_tree",
        "lime_tabular",
    ],
)
def test_simulated_method_claim_rejected(
    capability,
    method,
):
    capability[
        "supported_explanation_methods"
    ] = [method]

    assert validate_model_capability(capability)


def test_simulated_methods_not_eligible(capability):
    results = assess_explanation_methods(
        capability
    )

    assert len(results) == 3

    assert all(
        not result["eligible"]
        for result in results
    )


def test_valid_reference_metadata(reference_model):
    assert validate_model_capability(
        reference_model
    ) == []


def test_reference_model_requires_training(
    reference_model,
):
    reference_model["model_information"][
        "is_trained_model"
    ] = False

    assert validate_model_capability(
        reference_model
    )


def test_reference_model_source_mismatch(
    reference_model,
):
    reference_model["model_information"][
        "source_component"
    ] = "C3"

    assert validate_model_capability(
        reference_model
    )


def test_external_model_metadata_accepted(
    reference_model,
):
    reference_model["model_information"].update({
        "prediction_origin": "external_model",
        "source_component": "C3",
    })

    assert validate_model_capability(
        reference_model
    ) == []


def test_external_source_mismatch(reference_model):
    reference_model["model_information"][
        "prediction_origin"
    ] = "external_model"

    assert validate_model_capability(
        reference_model
    )


@pytest.mark.parametrize(
    "field",
    [
        "feature_schema_id",
        "feature_schema_version",
    ],
)
def test_missing_feature_metadata(
    reference_model,
    field,
):
    reference_model["input_information"][
        field
    ] = None

    assert validate_model_capability(
        reference_model
    )


def test_empty_feature_names(reference_model):
    reference_model["input_information"][
        "feature_names"
    ] = []

    assert validate_model_capability(
        reference_model
    )


def test_duplicate_feature_names(reference_model):
    reference_model["input_information"][
        "feature_names"
    ] = ["feature_a", "feature_a"]

    assert validate_model_capability(
        reference_model
    )


def test_unavailable_feature_metadata_conflict(
    reference_model,
):
    reference_model["capabilities"][
        "feature_metadata_available"
    ] = False

    assert validate_model_capability(
        reference_model
    )


@pytest.mark.parametrize(
    "field",
    [
        "preprocessing_id",
        "preprocessing_version",
    ],
)
def test_missing_preprocessing_metadata(
    reference_model,
    field,
):
    reference_model["input_information"][
        field
    ] = None

    assert validate_model_capability(
        reference_model
    )


def test_unavailable_preprocessing_conflict(
    reference_model,
):
    reference_model["capabilities"][
        "preprocessing_available"
    ] = False

    assert validate_model_capability(
        reference_model
    )


def test_shap_model_agnostic_requires_callable(
    reference_model,
):
    reference_model["capabilities"][
        "prediction_callable_available"
    ] = False

    assert validate_model_capability(
        reference_model
    )


def test_shap_requires_background_data(
    reference_model,
):
    reference_model["capabilities"][
        "background_data_available"
    ] = False

    assert validate_model_capability(
        reference_model
    )


def test_lime_requires_reference_data(
    reference_model,
):
    reference_model["capabilities"][
        "reference_data_available"
    ] = False

    assert validate_model_capability(
        reference_model
    )


def test_tree_method_rejects_linear_family(
    reference_model,
):
    reference_model[
        "supported_explanation_methods"
    ] = ["shap_tree"]

    assert validate_model_capability(
        reference_model
    )


def test_tree_method_requires_model_object(
    reference_model,
):
    reference_model["model_information"][
        "model_family"
    ] = "tree"

    reference_model[
        "supported_explanation_methods"
    ] = ["shap_tree"]

    reference_model["capabilities"][
        "model_object_available"
    ] = False

    assert validate_model_capability(
        reference_model
    )


def test_tree_method_metadata_accepted(
    reference_model,
):
    reference_model["model_information"][
        "model_family"
    ] = "tree"

    reference_model[
        "supported_explanation_methods"
    ] = ["shap_tree"]

    assert validate_model_capability(
        reference_model
    ) == []


def test_reference_method_eligibility(
    reference_model,
):
    results = {
        item["method"]: item
        for item in assess_explanation_methods(
            reference_model
        )
    }

    assert results[
        "shap_model_agnostic"
    ]["eligible"]

    assert results[
        "lime_tabular"
    ]["eligible"]

    assert not results[
        "shap_tree"
    ]["eligible"]


def test_eligible_but_not_declared(
    reference_model,
):
    reference_model[
        "supported_explanation_methods"
    ] = []

    results = assess_explanation_methods(
        reference_model
    )

    eligible = [
        item for item in results
        if item["eligible"]
    ]

    assert len(eligible) == 2

    assert all(
        not item["ready_for_runtime_verification"]
        for item in eligible
    )


def test_runtime_verification_not_claimed(
    reference_model,
):
    results = assess_explanation_methods(
        reference_model
    )

    assert all(
        item["runtime_verified"] is False
        for item in results
    )


def test_fabricated_verification_rejected(
    reference_model,
):
    reference_model[
        "verification_status"
    ] = "runtime_verified"

    assert validate_model_capability(
        reference_model
    )


def test_clinical_claim_rejected(capability):
    capability["is_clinical_assessment"] = True

    assert validate_model_capability(capability)


def test_unknown_method_rejected(reference_model):
    reference_model[
        "supported_explanation_methods"
    ] = ["unknown_method"]

    assert validate_model_capability(
        reference_model
    )


def test_duplicate_method_rejected(reference_model):
    reference_model[
        "supported_explanation_methods"
    ] = [
        "lime_tabular",
        "lime_tabular",
    ]

    assert validate_model_capability(
        reference_model
    )


def test_invalid_capability_assessment(capability):
    capability["contract_version"] = "invalid"

    with pytest.raises(ValueError):
        assess_explanation_methods(capability)


def test_missing_resource_reason(reference_model):
    reference_model[
        "supported_explanation_methods"
    ] = []

    reference_model["capabilities"][
        "background_data_available"
    ] = False

    results = {
        item["method"]: item
        for item in assess_explanation_methods(
            reference_model
        )
    }

    assert not results[
        "shap_model_agnostic"
    ]["eligible"]

    assert (
        "missing_background_data_available"
        in results["shap_model_agnostic"]["reasons"]
    )

    assert results[
        "lime_tabular"
    ]["eligible"]


def test_external_score_only_model_accepted(
    reference_model,
):
    reference_model["model_information"].update({
        "prediction_origin": "external_model",
        "source_component": "C3",
        "model_family": "unknown",
    })

    reference_model["input_information"].update({
        "feature_schema_id": None,
        "feature_schema_version": None,
        "feature_names": [],
        "preprocessing_id": None,
        "preprocessing_version": None,
    })

    for name in reference_model["capabilities"]:
        reference_model["capabilities"][name] = False

    reference_model[
        "supported_explanation_methods"
    ] = []

    assert validate_model_capability(
        reference_model
    ) == []

    results = assess_explanation_methods(
        reference_model
    )

    assert all(
        not item["eligible"]
        for item in results
    )
