from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "scripts" / "explainability"))

from reference_modality_aggregation import (
    FEATURE_NAMES, MODEL_IDS, ModalityAggregationError, aggregate_features,
    aggregate_record, summarize_route, direction, digest, write_json_once,
    build_modality_aggregation,
)
from validate_reference_modality_aggregation import (
    validate_modality_record, assess_modality_aggregation,
)


def make_features(values, unavailable=()):
    unavailable = set(unavailable)
    return [
        {
            "feature_index": i, "feature_name": name,
            "raw_value": None if i in unavailable else float(i),
            "preprocessed_value": float(i),
            "source_value_available": i not in unavailable,
            "is_imputed": i in unavailable,
            "input_provenance": "training_median_imputed" if i in unavailable else "observed_synthetic_value",
            "attribution_value": value, "absolute_attribution_value": abs(value),
            "direction": direction(value), "real_world_evidence": False,
        }
        for i, (name, value) in enumerate(zip(FEATURE_NAMES, values, strict=True))
    ]


def make_record(values, unavailable=(), method="kernel_shap", fidelity=True):
    features = make_features(values, unavailable)
    total = sum(values)
    baseline = 0.5
    output = baseline+total
    row = {
        "observation_id": "FIXTURE-001", "participant_id": "FIXTURE-P001",
        "partition": "validation",
        "raw_values": [f["raw_value"] for f in features],
        "availability_mask": [int(f["source_value_available"]) for f in features],
    }
    source = {
        "observation_id": row["observation_id"], "participant_id": row["participant_id"],
        "partition": "validation", "model_id": MODEL_IDS[0],
        "method": method, "output_space": "probability",
        "data_origin": "synthetic", "is_clinical_assessment": False,
        "baseline_output": baseline, "model_output": output,
        "model_probability": output, "attribution_sum": total,
        "reconstructed_output": output, "additivity_absolute_error": 0.0,
        "additivity_passed": True, "feature_attributions": features,
    }
    if method == "lime":
        source.update(local_surrogate_output=output, local_prediction_absolute_error=0.0,
                      local_r2=0.9 if fidelity else 0.2, quality_reference_passed=fidelity)
    return source, row, [float(i) for i in range(12)]


def test_signed_and_absolute_aggregation():
    values = [0.20,-0.15,0.10,-0.05, 0.10,0.04,-0.02,0.04, 0.12,-0.08,0.06,-0.04]
    result = aggregate_features(make_features(values))
    text, image, behavior = result["modality_records"]
    assert text["signed_contribution"] == pytest.approx(0.10)
    assert text["absolute_attribution_mass"] == pytest.approx(0.50)
    assert image["normalized_attribution_share"] == pytest.approx(0.20)
    assert behavior["normalized_attribution_share"] == pytest.approx(0.30)
    assert result["total_signed_contribution"] == pytest.approx(0.32)
    assert result["total_absolute_attribution_mass"] == pytest.approx(1.0)
    assert result["dominant_modalities_by_absolute_share"] == ["text"]


def test_complete_cancellation():
    result = aggregate_features(make_features([0.1,-0.1,0.2,-0.2]+[0.0]*8))
    text = result["modality_records"][0]
    assert text["signed_contribution"] == pytest.approx(0.0)
    assert text["absolute_attribution_mass"] == pytest.approx(0.6)
    assert text["cancellation_fraction"] == pytest.approx(1.0)
    assert text["normalized_attribution_share"] == pytest.approx(1.0)


def test_zero_total_mass_has_no_defined_share():
    result = aggregate_features(make_features([0.0]*12))
    assert result["share_defined"] is False
    assert result["dominant_modalities_by_absolute_share"] == []
    for group in result["modality_records"]:
        assert group["normalized_attribution_share"] is None
        assert group["imputed_mass_fraction"] is None
        assert group["cancellation_fraction"] is None


def test_tied_dominance_is_preserved():
    result = aggregate_features(make_features([0.1]*12))
    assert result["dominant_modalities_by_absolute_share"] == ["text", "image", "behavior"]


def test_all_imputed_modality_can_have_nonzero_mass():
    result = aggregate_features(make_features([0.1,-0.05,0.02,0.03]+[0.0]*8, range(4)))
    text = result["modality_records"][0]
    assert text["availability_status"] == "all_imputed"
    assert text["feature_availability_fraction"] == 0.0
    assert text["absolute_attribution_mass"] == pytest.approx(0.2)
    assert text["imputed_mass_fraction"] == pytest.approx(1.0)
    assert text["observed_absolute_mass"] == 0
    assert text["real_world_evidence"] is False


def test_partial_imputation_conserves_both_components():
    result = aggregate_features(make_features([0.1,-0.1,0.1,-0.1]+[0.0]*8, (1,3)))
    text = result["modality_records"][0]
    assert text["availability_status"] == "partially_imputed"
    assert text["observed_signed_contribution"] == pytest.approx(0.2)
    assert text["imputed_signed_contribution"] == pytest.approx(-0.2)
    assert text["imputed_absolute_mass"] == pytest.approx(0.2)


def test_source_features_preserved():
    features = make_features([0.01]*12)
    before = deepcopy(features)
    aggregate_features(features)
    assert before == features


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "0.1", True])
def test_invalid_attribution_rejected(bad):
    features = make_features([0.0]*12)
    features[0]["attribution_value"] = bad
    with pytest.raises(ModalityAggregationError):
        aggregate_features(features)


def test_wrong_feature_order_rejected():
    features = make_features([0.01]*12)
    features[0], features[1] = features[1], features[0]
    with pytest.raises(ModalityAggregationError):
        aggregate_features(features)


def test_invalid_availability_rejected():
    features = make_features([0.01]*12)
    features[0]["is_imputed"] = True
    with pytest.raises(ModalityAggregationError):
        aggregate_features(features)


def test_probability_reconstruction_and_source_digest():
    source, row, x = make_record([0.01]*12, (3,6))
    route = (MODEL_IDS[0], "kernel_shap", "probability")
    record = aggregate_record(source, route, "fixture", row, x)
    assert record["source_record_digest"] == digest(source)
    assert record["modality_reconstructed_output"] == pytest.approx(0.62)
    assert validate_modality_record(record) <= 1e-9


def test_lime_fidelity_failure_retained():
    source, row, x = make_record([0.01]*12, method="lime", fidelity=False)
    record = aggregate_record(source, (MODEL_IDS[0], "lime", "probability"), "fixture", row, x)
    assert record["source_quality_reference_passed"] is False
    assert record["source_additivity_absolute_error"] is None
    assert record["baseline_semantics"] == "local_surrogate_intercept_not_model_baseline"
    validate_modality_record(record)
    summary = summarize_route([record])
    assert summary[0]["observation_count"] == 1
    assert summary[0]["share_defined_count"] == 1
    assert summary[0]["lime_fidelity_passed_share_count"] == 0
    assert summary[0]["lime_fidelity_passed_mean_share"] is None


def test_source_prediction_reconstruction_mismatch_rejected():
    source, row, x = make_record([0.01]*12)
    source["reconstructed_output"] += 0.1
    with pytest.raises(ModalityAggregationError):
        aggregate_record(source, (MODEL_IDS[0], "kernel_shap", "probability"), "fixture", row, x)


@pytest.mark.parametrize("field,value", [
    ("normalized_attribution_share", 0.8), ("observed_absolute_mass", 100.0),
    ("signed_contribution", 100.0), ("feature_availability_fraction", 0.0),
    ("cancellation_fraction", 0.9), ("availability_status", "all_imputed"),
])
def test_modality_tampering_rejected(field, value):
    source, row, x = make_record([0.01]*12)
    record = aggregate_record(source, (MODEL_IDS[0], "kernel_shap", "probability"), "fixture", row, x)
    record["modality_records"][0][field] = value
    with pytest.raises(ModalityAggregationError):
        validate_modality_record(record)


def test_exclusive_idempotent_write(tmp_path):
    path = tmp_path / "artifact.json"
    doc = {"fixture": True}
    assert write_json_once(doc, path) == "CREATED"
    before = path.read_bytes()
    assert write_json_once(doc, path) == "EXISTING_VERIFIED"
    with pytest.raises(ModalityAggregationError):
        write_json_once({"fixture": False}, path)
    assert path.read_bytes() == before


@pytest.fixture(scope="module")
def actual_artifact():
    # Real upstream explanation assets; no calls to the trained model.
    return build_modality_aggregation()


def test_actual_route_coverage(actual_artifact):
    assert actual_artifact["route_count"] == 12
    assert actual_artifact["total_explanations"] == 384
    assert actual_artifact["total_source_feature_attributions"] == 4608
    assert actual_artifact["total_modality_records"] == 1152


def test_actual_source_boundaries(actual_artifact):
    boundaries = actual_artifact["boundaries"]
    assert boundaries["new_trained_model_execution"] is False
    assert boundaries["new_feature_explanation_generation"] is False
    assert boundaries["test_predictive_evaluation"] is False
    assert boundaries["is_clinical_assessment"] is False


def test_actual_full_reproduction(actual_artifact, tmp_path):
    path = tmp_path / "aggregation.json"
    write_json_once(actual_artifact, path)
    before = path.read_bytes()
    report = assess_modality_aggregation(path)
    assert report["deterministic_aggregation_reproduction"] == "PASS"
    assert report["total_modality_records"] == 1152
    assert path.read_bytes() == before
