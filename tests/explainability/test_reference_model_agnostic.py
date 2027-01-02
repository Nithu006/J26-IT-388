from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "scripts" / "explainability"))

from reference_model_agnostic import (
    BACKGROUND_SIZE, FEATURE_COUNT, MODEL_IDS, KERNEL_TOLERANCE,
    LIME_R2_REFERENCE, LIME_ERROR_REFERENCE, RECONSTRUCTION_TOLERANCE,
    ModelAgnosticError, probability_callback, numpy_seed, kernel_explanation,
    lime_explanation, explain_record, numeric,
)
from validate_reference_model_agnostic import equivalent, validate_record


@pytest.fixture(scope="module")
def fixture():
    rng = np.random.default_rng(42)
    B = rng.normal(size=(BACKGROUND_SIZE, FEATURE_COUNT))
    x = rng.normal(size=FEATURE_COUNT)
    weights = np.linspace(-0.08, 0.08, FEATURE_COUNT)
    names = [f"fixture_{i}" for i in range(FEATURE_COUNT)]

    def probability(X):
        return 1.0 / (1.0 + np.exp(-(X @ weights)))

    row = {
        "observation_id": "FIXTURE-001",
        "participant_id": "FIXTURE-P001",
        "partition": "validation",
        "raw_values": x.tolist(),
        "availability_mask": [1]*FEATURE_COUNT,
        "imputed_feature_names": [],
    }
    # One synthetic feature is marked as imputed. The numerical x
    # remains the fixed fixture supplied to the prediction callback.
    row["raw_values"][3] = None
    row["availability_mask"][3] = 0
    row["imputed_feature_names"] = [names[3]]
    return B, x, names, row, probability_callback(probability)


@pytest.fixture(scope="module", params=["kernel_shap", "lime"])
def experiment(request, fixture):
    method = request.param
    B, x, names, row, predict = fixture
    record = explain_record(method, predict, B, x, row, names)
    record["model_id"] = MODEL_IDS[0]
    return method, record


def validated(experiment, fixture):
    method, record = experiment
    B, x, names, row, predict = fixture
    return validate_record(record, method, MODEL_IDS[0], names, row, x,
                           float(predict(x.reshape(1, -1))[0]),
                           float(np.mean(predict(B))))


def test_probability_batching():
    calls = []

    def predict(X):
        calls.append(len(X))
        return np.full(len(X), 0.4)

    probabilities = probability_callback(predict)(np.zeros((9000, FEATURE_COUNT)))
    assert calls == [4096, 4096, 808]
    assert probabilities.shape == (9000,)
    assert np.all(probabilities == 0.4)


def test_probability_input_preservation():
    X = np.ones((2, FEATURE_COUNT))

    def predict(block):
        block[:] = 0.0
        return np.full(len(block), 0.4)

    probability_callback(predict)(X)
    assert np.all(X == 1.0)


@pytest.mark.parametrize("invalid", [np.zeros(12), np.zeros((2, 11)), np.full((2, 12), np.nan)])
def test_invalid_prediction_input(invalid):
    with pytest.raises(ModelAgnosticError):
        probability_callback(lambda X: np.zeros(len(X)))(invalid)


@pytest.mark.parametrize("result", [np.array([1.2]), np.array([np.nan]), np.array([[0.1, 0.9]])])
def test_invalid_probability_output(result):
    with pytest.raises(ModelAgnosticError):
        probability_callback(lambda X: result)(np.zeros((1, FEATURE_COUNT)))


def test_numeric_shape_rejection():
    with pytest.raises(ModelAgnosticError):
        numeric(np.ones((1, 12)), (12,), "fixture")


def test_rng_restoration():
    original = np.random.get_state()
    try:
        np.random.seed(777)
        before = np.random.get_state()
        with numpy_seed(42):
            np.random.random(5)
        after = np.random.get_state()
        assert before[0] == after[0]
        np.testing.assert_array_equal(before[1], after[1])
        assert before[2:] == after[2:]
    finally:
        np.random.set_state(original)


def test_valid_explanation(experiment, fixture):
    metrics = validated(experiment, fixture)
    assert metrics["error"] >= 0.0


def test_all_features_and_provenance(experiment, fixture):
    _, record = experiment
    assert len(record["feature_attributions"]) == FEATURE_COUNT
    feature = record["feature_attributions"][3]
    assert feature["is_imputed"] is True
    assert feature["source_value_available"] is False
    assert feature["raw_value"] is None
    assert feature["input_provenance"] == "training_median_imputed"


def test_seeded_replay(experiment, fixture):
    method, record = experiment
    B, x, names, row, predict = fixture
    replay = explain_record(method, predict, B, x, row, names)
    replay["model_id"] = MODEL_IDS[0]
    assert equivalent(record, replay)


def test_record_tampering_rejected(experiment, fixture):
    method, record = experiment
    modified = deepcopy(record)
    modified["feature_attributions"][0]["attribution_value"] += 0.1
    with pytest.raises(ModelAgnosticError):
        validated((method, modified), fixture)


def test_partition_tampering_rejected(experiment, fixture):
    method, record = experiment
    modified = deepcopy(record)
    modified["partition"] = "test"
    with pytest.raises(ModelAgnosticError):
        validated((method, modified), fixture)


def test_probability_tampering_rejected(experiment, fixture):
    method, record = experiment
    modified = deepcopy(record)
    modified["model_probability"] = 1.0
    with pytest.raises(ModelAgnosticError):
        validated((method, modified), fixture)


def test_kernel_additivity(fixture):
    B, x, _, _, predict = fixture
    result = kernel_explanation(predict, B, x)
    assert result["additivity_absolute_error"] <= KERNEL_TOLERANCE
    assert result["baseline_output"] == pytest.approx(np.mean(predict(B)), abs=1e-9)
    assert result["attribution_semantics"] == "shapley_probability_contribution"


def test_lime_surrogate_reconstruction(fixture):
    B, x, names, _, predict = fixture
    result = lime_explanation(predict, B, x, names)
    assert result["surrogate_reconstruction_error"] <= RECONSTRUCTION_TOLERANCE
    assert result["baseline_semantics"] == "local_surrogate_intercept_not_model_baseline"
    assert result["quality_reference_passed"] is (
        result["local_r2"] >= LIME_R2_REFERENCE
        and result["local_prediction_absolute_error"] <= LIME_ERROR_REFERENCE
    )


def test_low_fidelity_lime_is_retained(fixture):
    B, x, names, row, predict = fixture
    record = explain_record("lime", predict, B, x, row, names)
    record["model_id"] = MODEL_IDS[0]
    # Deliberately constructed test record, not an experiment result.
    record["local_r2"] = 0.20
    record["r2_reference_passed"] = False
    record["quality_reference_passed"] = False
    result = validated(("lime", record), fixture)
    assert result["quality_reference_passed"] is False


def test_invalid_lime_quality_claim_rejected(fixture):
    B, x, names, row, predict = fixture
    record = explain_record("lime", predict, B, x, row, names)
    record["model_id"] = MODEL_IDS[0]
    record["quality_reference_passed"] = not record["quality_reference_passed"]
    with pytest.raises(ModelAgnosticError):
        validated(("lime", record), fixture)


def test_lime_coefficient_tampering_rejected(fixture):
    B, x, names, row, predict = fixture
    record = explain_record("lime", predict, B, x, row, names)
    record["model_id"] = MODEL_IDS[0]
    record["feature_attributions"][0]["local_coefficient"] += 10.0
    with pytest.raises(ModelAgnosticError):
        validated(("lime", record), fixture)
