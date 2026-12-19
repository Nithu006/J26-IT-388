
import sys
from copy import deepcopy
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts" / "architecture"),
)


from validate_explanation_contract import (
    EXAMPLE_PATH,
    PREDICTION_EXAMPLE_PATH,
    FEATURE_EXAMPLE_PATH,
    OBSERVATION_EXAMPLE_PATH,
    CAPABILITY_EXAMPLE_PATH,
    load_json,
    validate_explanation,
    attribution_direction,
    aggregate_modality_contributions,
    validate_attribution_references,
    validate_shap_additivity,
)


@pytest.fixture
def records():

    return (
        load_json(EXAMPLE_PATH),
        load_json(PREDICTION_EXAMPLE_PATH),
        load_json(FEATURE_EXAMPLE_PATH),
        load_json(OBSERVATION_EXAMPLE_PATH),
        load_json(CAPABILITY_EXAMPLE_PATH),
    )


def make_attribution(feature, value):

    return {
        "feature_id": feature["feature_id"],
        "feature_name": feature["feature_name"],
        "modality": feature["modality"],
        "feature_value": feature["value"],
        "attribution_value": value,
        "attribution_kind": "shap_value",
        "direction": attribution_direction(value),
        "evidence_ids": list(feature["evidence_ids"]),
    }


@pytest.fixture
def hypothetical_attributions(records):

    features = records[2]["features"]

    # Hypothetical arithmetic fixtures.
    # These are NOT actual SHAP results.

    return [
        make_attribution(features[0], 0.15),
        make_attribution(features[1], 0.05),
        make_attribution(features[2], 0.06),
        make_attribution(features[4], -0.06),
        make_attribution(features[5], 0.05),
    ]


def test_valid_unavailable_explanation(records):

    assert validate_explanation(*records) == []


def test_invalid_contract_version(records):

    records[0]["contract_version"] = "invalid"

    assert validate_explanation(*records)


def test_missing_required_field(records):

    del records[0]["explanation_id"]

    assert validate_explanation(*records)


def test_unknown_field(records):

    records[0]["unexpected"] = True

    assert validate_explanation(*records)


@pytest.mark.parametrize(
    "field",
    [
        "prediction_id",
        "observation_id",
        "participant_id",
        "feature_set_id",
        "capability_id",
        "target_id",
    ],
)
def test_reference_mismatch(records, field):

    records[0][field] = "UNKNOWN-ID"

    assert validate_explanation(*records)


def test_data_origin_mismatch(records):

    records[0]["data_origin"] = "external"

    assert validate_explanation(*records)


@pytest.mark.parametrize(
    "field",
    [
        "model_id",
        "model_version",
    ],
)
def test_model_identity_mismatch(records, field):

    records[4]["model_information"][field] = "wrong"

    assert validate_explanation(*records)


def test_invalid_prediction_contract(records):

    records[1]["scores"][0]["value"] = -1

    assert validate_explanation(*records)


def test_invalid_feature_contract(records):

    records[2]["participant_id"] = "WRONG"

    assert validate_explanation(*records)


def test_invalid_observation_contract(records):

    records[3]["participant_id"] = "WRONG"

    assert validate_explanation(*records)


def test_invalid_capability_contract(records):

    records[4]["verification_status"] = "verified"

    assert validate_explanation(*records)


def test_clinical_claim_rejected(records):

    records[0]["is_clinical_assessment"] = True

    assert validate_explanation(*records)


def test_actual_attribution_claim_rejected(records):

    records[0]["actual_model_attribution"] = True

    assert validate_explanation(*records)


def test_simulated_method_claim_rejected(records):

    records[0]["explanation_method"] = "shap_tree"

    assert validate_explanation(*records)


def test_missing_unavailability_reason(records):

    records[0]["failure_reason"] = None

    assert validate_explanation(*records)


def test_incorrect_unavailability_reason(records):

    records[0]["failure_reason"] = "prediction_unavailable"

    assert validate_explanation(*records)


@pytest.mark.parametrize(
    "field,value",
    [
        (
            "explanation_generated_at",
            "2026-02-01T00:05:00+05:30",
        ),
        ("explainer_version", "1.0.0"),
        ("reference_data_id", "REF001"),
        ("output_space", "normalized_score"),
        ("explained_output", 0.65),
        ("base_value", 0.40),
    ],
)
def test_unavailable_result_metadata_rejected(
    records,
    field,
    value,
):

    records[0][field] = value

    assert validate_explanation(*records)


def test_unavailable_attributions_rejected(
    records,
    hypothetical_attributions,
):

    records[0]["attributions"] = (
        hypothetical_attributions
    )

    assert validate_explanation(*records)


def test_unavailable_modality_results_rejected(
    records,
    hypothetical_attributions,
):

    records[0]["modality_contributions"] = (
        aggregate_modality_contributions(
            hypothetical_attributions
        )
    )

    assert validate_explanation(*records)


def test_unavailable_prediction_accepted(records):

    explanation, prediction, *_ = records

    prediction["prediction_status"] = "insufficient_input"
    prediction["prediction_generated_at"] = None
    prediction["failure_reason"] = "insufficient_features"

    for score in prediction["scores"]:
        score["value"] = None

    explanation["failure_reason"] = "prediction_unavailable"

    assert validate_explanation(*records) == []


def test_simulated_failure_claim_rejected(records):

    records[0]["explanation_status"] = "failed"
    records[0]["failure_reason"] = "explainer_execution_error"

    assert validate_explanation(*records)


def test_generated_simulated_explanation_rejected(
    records,
    hypothetical_attributions,
):

    explanation = records[0]

    explanation.update({
        "explanation_status": "generated",
        "explanation_method": "shap_model_agnostic",
        "explanation_generated_at":
            "2026-02-01T00:05:00+05:30",
        "explainer_version": "test-version",
        "reference_data_id": "TEST-REFERENCE",
        "output_space": "normalized_score",
        "explained_output": 0.65,
        "base_value": 0.40,
        "attributions": hypothetical_attributions,
        "modality_contributions":
            aggregate_modality_contributions(
                hypothetical_attributions
            ),
        "failure_reason": None,
        "actual_model_attribution": True,
    })

    assert validate_explanation(*records)


@pytest.mark.parametrize(
    "value,expected",
    [
        (0.15, "positive"),
        (-0.15, "negative"),
        (0.0, "neutral"),
    ],
)
def test_attribution_direction(value, expected):

    assert attribution_direction(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
    ],
)
def test_invalid_attribution_direction(value):

    with pytest.raises(ValueError):
        attribution_direction(value)


def test_valid_attribution_references(
    records,
    hypothetical_attributions,
):

    assert validate_attribution_references(
        hypothetical_attributions,
        records[2],
        "shap_model_agnostic",
    ) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("feature_id", "UNKNOWN-FEATURE"),
        ("feature_name", "wrong_name"),
        ("modality", "behavior"),
        ("feature_value", 999),
        ("evidence_ids", ["UNKNOWN-EVIDENCE"]),
        ("direction", "negative"),
        ("attribution_kind", "lime_coefficient"),
    ],
)
def test_attribution_reference_mismatch(
    records,
    hypothetical_attributions,
    field,
    value,
):

    hypothetical_attributions[0][field] = value

    assert validate_attribution_references(
        hypothetical_attributions,
        records[2],
        "shap_model_agnostic",
    )


def test_duplicate_attribution_rejected(
    records,
    hypothetical_attributions,
):

    hypothetical_attributions.append(
        deepcopy(hypothetical_attributions[0])
    )

    assert validate_attribution_references(
        hypothetical_attributions,
        records[2],
        "shap_model_agnostic",
    )


def test_missing_feature_attribution_rejected(records):

    feature = records[2]["features"][3]

    attribution = make_attribution(feature, 0.1)
    attribution["feature_value"] = 0.0

    assert validate_attribution_references(
        [attribution],
        records[2],
        "shap_model_agnostic",
    )


def test_zero_feature_value_is_available(
    records,
    hypothetical_attributions,
):

    attribution = hypothetical_attributions[-1]

    assert attribution["feature_value"] == 0.0

    assert validate_attribution_references(
        [attribution],
        records[2],
        "shap_model_agnostic",
    ) == []


def test_lime_reference_validation(
    records,
    hypothetical_attributions,
):

    attribution = hypothetical_attributions[0]

    attribution["attribution_kind"] = "lime_coefficient"

    assert validate_attribution_references(
        [attribution],
        records[2],
        "lime_tabular",
    ) == []


def test_modality_aggregation(
    hypothetical_attributions,
):

    results = {
        item["modality"]: item
        for item in aggregate_modality_contributions(
            hypothetical_attributions
        )
    }

    assert len(results) == 3

    assert results["text"]["feature_count"] == 2

    assert results["text"][
        "signed_contribution"
    ] == pytest.approx(0.20)

    assert results["image"][
        "signed_contribution"
    ] == pytest.approx(0.06)

    assert results["behavior"][
        "signed_contribution"
    ] == pytest.approx(-0.01)

    assert results["behavior"][
        "absolute_contribution"
    ] == pytest.approx(0.11)


def test_modality_shares_sum_to_one(
    hypothetical_attributions,
):

    results = aggregate_modality_contributions(
        hypothetical_attributions
    )

    assert sum(
        item["absolute_share"]
        for item in results
    ) == pytest.approx(1.0)


def test_empty_attribution_aggregation():

    assert aggregate_modality_contributions([]) == []


def test_zero_attribution_share(
    hypothetical_attributions,
):

    for item in hypothetical_attributions:
        item["attribution_value"] = 0.0

    results = aggregate_modality_contributions(
        hypothetical_attributions
    )

    assert all(
        item["absolute_share"] is None
        for item in results
    )


def test_lime_aggregation_rejected(
    hypothetical_attributions,
):

    hypothetical_attributions[0][
        "attribution_kind"
    ] = "lime_coefficient"

    with pytest.raises(ValueError):
        aggregate_modality_contributions(
            hypothetical_attributions
        )


def test_unknown_modality_rejected(
    hypothetical_attributions,
):

    hypothetical_attributions[0]["modality"] = "unknown"

    with pytest.raises(ValueError):
        aggregate_modality_contributions(
            hypothetical_attributions
        )


def test_duplicate_aggregation_rejected(
    hypothetical_attributions,
):

    hypothetical_attributions.append(
        deepcopy(hypothetical_attributions[0])
    )

    with pytest.raises(ValueError):
        aggregate_modality_contributions(
            hypothetical_attributions
        )


def test_nonfinite_aggregation_rejected(
    hypothetical_attributions,
):

    hypothetical_attributions[0][
        "attribution_value"
    ] = float("nan")

    with pytest.raises(ValueError):
        aggregate_modality_contributions(
            hypothetical_attributions
        )


def test_shap_additivity(
    hypothetical_attributions,
):

    assert validate_shap_additivity(
        0.40,
        hypothetical_attributions,
        0.65,
    ) == []


def test_invalid_shap_additivity(
    hypothetical_attributions,
):

    assert validate_shap_additivity(
        0.40,
        hypothetical_attributions,
        0.90,
    )


def test_nonfinite_shap_baseline(
    hypothetical_attributions,
):

    assert validate_shap_additivity(
        float("nan"),
        hypothetical_attributions,
        0.65,
    )


def test_lime_additivity_rejected(
    hypothetical_attributions,
):

    hypothetical_attributions[0][
        "attribution_kind"
    ] = "lime_coefficient"

    assert validate_shap_additivity(
        0.40,
        hypothetical_attributions,
        0.65,
    )


def make_reference_declaration(records):

    explanation, prediction, features, _, capability = records

    prediction["prediction_origin"] = "reference_model"

    prediction["model_information"].update({
        "is_trained_model": True,
        "preprocessing_version": "1.0.0",
    })

    capability["model_information"].update({
        "prediction_origin": "reference_model",
        "model_family": "linear",
        "is_trained_model": True,
    })

    capability["input_information"].update({
        "feature_schema_id": features["feature_schema_id"],
        "feature_schema_version":
            features["feature_schema_version"],
        "feature_names": list(features["feature_order"]),
        "preprocessing_id": "TEST-PREPROCESSOR",
        "preprocessing_version": "1.0.0",
    })

    for name in capability["capabilities"]:
        capability["capabilities"][name] = True

    capability["supported_explanation_methods"] = [
        "shap_model_agnostic",
        "lime_tabular",
    ]

    explanation["explanation_method"] = (
        "shap_model_agnostic"
    )

    explanation["failure_reason"] = "runtime_not_verified"

    return records


def test_reference_runtime_not_verified(records):

    make_reference_declaration(records)

    assert validate_explanation(*records) == []


def test_reference_feature_order_mismatch(records):

    make_reference_declaration(records)

    records[4]["input_information"][
        "feature_names"
    ].reverse()

    assert validate_explanation(*records)


def test_reference_preprocessing_mismatch(records):

    make_reference_declaration(records)

    records[4]["input_information"][
        "preprocessing_version"
    ] = "2.0.0"

    assert validate_explanation(*records)


def test_reference_ineligible_method(records):

    make_reference_declaration(records)

    records[0]["explanation_method"] = "shap_tree"
    records[0]["failure_reason"] = "method_not_eligible"

    assert validate_explanation(*records) == []


def test_reference_generated_blocked(
    records,
    hypothetical_attributions,
):

    make_reference_declaration(records)

    records[0].update({
        "explanation_status": "generated",
        "explanation_generated_at":
            "2026-02-01T00:05:00+05:30",
        "explainer_version": "test-version",
        "reference_data_id": "TEST-REFERENCE",
        "output_space": "normalized_score",
        "explained_output": 0.65,
        "base_value": 0.40,
        "attributions": hypothetical_attributions,
        "modality_contributions":
            aggregate_modality_contributions(
                hypothetical_attributions
            ),
        "failure_reason": None,
        "actual_model_attribution": True,
    })

    errors = validate_explanation(*records)

    assert any(
        "not runtime-verified" in error
        for error in errors
    )
