from __future__ import annotations

import sys

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts" / "explainability"),
)

from reference_explanation_samples import (
    digest,
)

from reference_linear_attributions import (
    write_attribution_artifact,
)

from reference_integrated_gradients import (
    MODEL_ID,
    FEATURE_COUNT,
    BACKGROUND_SIZE,
    EVALUATION_SIZE,
    COMPLETENESS_TOLERANCE,
    IntegratedGradientsError,
    integrate_probability_path,
    build_integrated_gradients_artifact,
)

from validate_reference_integrated_gradients import (
    validate_attribution_numerics,
    assess_integrated_gradients,
)


def linear_probability(X):

    return (
        0.4
        + 0.2 * X[:, 0]
        - 0.1 * X[:, 1]
    )


def linear_gradient(X):

    gradients = np.zeros_like(
        X,
        dtype=np.float64,
    )

    gradients[:, 0] = 0.2

    gradients[:, 1] = -0.1

    return gradients


def make_fixture_observation():

    observation = np.zeros(
        FEATURE_COUNT,
        dtype=np.float64,
    )

    observation[0] = 0.5

    observation[1] = 0.7

    return observation


def refresh_digest(artifact):

    artifact.pop(
        "artifact_digest",
        None,
    )

    artifact["artifact_digest"] = digest(
        artifact
    )

    return artifact


# =================================================
# Mathematical correctness
# =================================================


def test_exact_linear_probability_attributions():

    observation = make_fixture_observation()

    baseline = np.zeros(
        FEATURE_COUNT
    )

    result = integrate_probability_path(
        observation,
        baseline,
        linear_probability,
        linear_gradient,
    )

    expected = np.zeros(
        FEATURE_COUNT
    )

    expected[0] = 0.1

    expected[1] = -0.07

    np.testing.assert_allclose(
        result["attribution_values"],
        expected,
        atol=1e-12,
        rtol=0.0,
    )

    assert result[
        "baseline_output"
    ] == pytest.approx(0.4)

    assert result[
        "model_output"
    ] == pytest.approx(0.43)

    assert result[
        "completeness_absolute_error"
    ] <= 1e-12

    assert result[
        "integration_intervals"
    ] == 256


def test_nonlinear_sigmoid_attributions():

    weights = np.linspace(
        -0.5,
        0.5,
        FEATURE_COUNT,
    )

    baseline = np.zeros(
        FEATURE_COUNT
    )

    observation = np.linspace(
        -0.4,
        0.7,
        FEATURE_COUNT,
    )

    def probability(X):

        logits = X @ weights + 0.1

        return 1.0 / (
            1.0 + np.exp(-logits)
        )

    def gradient(X):

        p = probability(X)

        return (
            p[:, None]
            * (1.0 - p[:, None])
            * weights[None, :]
        )

    result = integrate_probability_path(
        observation,
        baseline,
        probability,
        gradient,
    )

    delta = observation - baseline

    logit_difference = float(
        delta @ weights
    )

    probability_difference = float(
        probability(
            observation.reshape(1, -1)
        )[0]
        - probability(
            baseline.reshape(1, -1)
        )[0]
    )

    expected = (
        delta
        * weights
        * probability_difference
        / logit_difference
    )

    np.testing.assert_allclose(
        result["attribution_values"],
        expected,
        atol=1e-6,
        rtol=0.0,
    )

    assert result[
        "completeness_passed"
    ] is True


def test_zero_input_difference():

    observation = make_fixture_observation()

    result = integrate_probability_path(
        observation,
        observation.copy(),
        linear_probability,
        linear_gradient,
    )

    np.testing.assert_array_equal(
        result["attribution_values"],
        np.zeros(FEATURE_COUNT),
    )

    assert result[
        "completeness_absolute_error"
    ] == 0.0


def test_negative_attributions_preserved():

    result = integrate_probability_path(
        make_fixture_observation(),
        np.zeros(FEATURE_COUNT),
        linear_probability,
        linear_gradient,
    )

    assert result[
        "attribution_values"
    ][0] > 0

    assert result[
        "attribution_values"
    ][1] < 0


def test_input_preservation():

    observation = make_fixture_observation()

    baseline = np.zeros(
        FEATURE_COUNT
    )

    original_observation = observation.copy()

    original_baseline = baseline.copy()

    integrate_probability_path(
        observation,
        baseline,
        linear_probability,
        linear_gradient,
    )

    np.testing.assert_array_equal(
        observation,
        original_observation,
    )

    np.testing.assert_array_equal(
        baseline,
        original_baseline,
    )


# =================================================
# Adaptive numerical integration
# =================================================


def test_adaptive_resolution_refinement():

    observation = np.zeros(
        FEATURE_COUNT
    )

    observation[0] = 1.0

    baseline = np.zeros(
        FEATURE_COUNT
    )

    def probability(X):

        return X[:, 0] ** 100

    def gradient(X):

        gradients = np.zeros_like(
            X
        )

        gradients[:, 0] = (
            100 * X[:, 0] ** 99
        )

        return gradients

    result = integrate_probability_path(
        observation,
        baseline,
        probability,
        gradient,
    )

    assert result[
        "integration_intervals"
    ] == 1024

    assert [
        entry["integration_intervals"]
        for entry in result[
            "integration_history"
        ]
    ] == [
        256,
        512,
        1024,
    ]

    assert result[
        "integration_history"
    ][0][
        "completeness_absolute_error"
    ] > COMPLETENESS_TOLERANCE

    assert result[
        "completeness_absolute_error"
    ] <= COMPLETENESS_TOLERANCE


def test_maximum_resolution_failure():

    observation = np.zeros(
        FEATURE_COUNT
    )

    observation[0] = 1.0

    def probability(X):

        return X[:, 0]

    def incorrect_gradient(X):

        return np.zeros_like(
            X
        )

    with pytest.raises(
        IntegratedGradientsError,
        match="4096 intervals",
    ):

        integrate_probability_path(
            observation,
            np.zeros(FEATURE_COUNT),
            probability,
            incorrect_gradient,
        )


def test_gradient_point_count():

    result = integrate_probability_path(
        make_fixture_observation(),
        np.zeros(FEATURE_COUNT),
        linear_probability,
        linear_gradient,
    )

    assert result[
        "gradient_evaluation_points"
    ] == 257

    assert result[
        "total_gradient_evaluation_points"
    ] == 257


# =================================================
# Invalid input rejection
# =================================================


@pytest.mark.parametrize(
    "invalid_observation",
    [
        np.zeros(11),
        np.zeros(13),
        np.zeros((1, 12)),
        np.full(12, np.nan),
        np.full(12, np.inf),
        np.full(12, -np.inf),
        np.full(12, "invalid"),
        np.ones(12, dtype=bool),
        np.ones(12, dtype=complex),
    ],
)
def test_invalid_observation_rejected(
    invalid_observation,
):

    with pytest.raises(
        IntegratedGradientsError
    ):

        integrate_probability_path(
            invalid_observation,
            np.zeros(FEATURE_COUNT),
            linear_probability,
            linear_gradient,
        )


def test_invalid_baseline_rejected():

    with pytest.raises(
        IntegratedGradientsError
    ):

        integrate_probability_path(
            make_fixture_observation(),
            np.zeros(11),
            linear_probability,
            linear_gradient,
        )


def test_invalid_gradient_shape_rejected():

    def invalid_gradient(X):

        return np.zeros(
            (len(X), 11)
        )

    with pytest.raises(
        IntegratedGradientsError,
        match="Path gradients",
    ):

        integrate_probability_path(
            make_fixture_observation(),
            np.zeros(FEATURE_COUNT),
            linear_probability,
            invalid_gradient,
        )


def test_nonfinite_gradient_rejected():

    def invalid_gradient(X):

        return np.full_like(
            X,
            np.nan,
        )

    with pytest.raises(
        IntegratedGradientsError,
        match="non-finite",
    ):

        integrate_probability_path(
            make_fixture_observation(),
            np.zeros(FEATURE_COUNT),
            linear_probability,
            invalid_gradient,
        )


def test_invalid_probability_rejected():

    def invalid_probability(X):

        return np.full(
            len(X),
            1.5,
        )

    with pytest.raises(
        IntegratedGradientsError,
        match="probabilities",
    ):

        integrate_probability_path(
            make_fixture_observation(),
            np.zeros(FEATURE_COUNT),
            invalid_probability,
            linear_gradient,
        )


def test_invalid_probability_shape_rejected():

    def invalid_probability(X):

        return np.zeros(
            (len(X), 2)
        )

    with pytest.raises(
        IntegratedGradientsError,
        match="Endpoint probabilities",
    ):

        integrate_probability_path(
            make_fixture_observation(),
            np.zeros(FEATURE_COUNT),
            invalid_probability,
            linear_gradient,
        )


# =================================================
# Actual trained-model experiment
# =================================================


@pytest.fixture(scope="module")
def actual_artifact():

    return (
        build_integrated_gradients_artifact()
    )


def test_actual_model_identity(actual_artifact):

    assert actual_artifact[
        "model_id"
    ] == MODEL_ID

    assert actual_artifact[
        "method"
    ] == "integrated_gradients"

    assert actual_artifact[
        "output_space"
    ] == "probability"


def test_background_count(actual_artifact):

    assert actual_artifact[
        "background_count"
    ] == BACKGROUND_SIZE

    assert actual_artifact[
        "background_partition"
    ] == "train"


def test_evaluation_count(actual_artifact):

    assert actual_artifact[
        "evaluation_count"
    ] == EVALUATION_SIZE

    assert len(
        actual_artifact["explanations"]
    ) == EVALUATION_SIZE


def test_total_feature_attribution_count(
    actual_artifact,
):

    assert actual_artifact[
        "total_feature_attributions"
    ] == EVALUATION_SIZE * FEATURE_COUNT


def test_actual_completeness(actual_artifact):

    for explanation in actual_artifact[
        "explanations"
    ]:

        assert explanation[
            "completeness_passed"
        ] is True

        assert explanation[
            "completeness_absolute_error"
        ] <= COMPLETENESS_TOLERANCE


def test_feature_provenance(actual_artifact):

    for explanation in actual_artifact[
        "explanations"
    ]:

        for feature in explanation[
            "feature_attributions"
        ]:

            if feature["is_imputed"]:

                assert feature[
                    "source_value_available"
                ] is False

                assert feature[
                    "raw_value"
                ] is None

                assert feature[
                    "input_provenance"
                ] == "training_median_imputed"

            else:

                assert feature[
                    "source_value_available"
                ] is True

                assert feature[
                    "input_provenance"
                ] == "observed_synthetic_value"

            assert feature[
                "real_world_evidence"
            ] is False


def test_no_test_evaluation(actual_artifact):

    assert actual_artifact[
        "boundaries"
    ]["test_predictive_evaluation"] is False

    assert all(
        item["partition"] == "validation"
        for item in actual_artifact[
            "explanations"
        ]
    )


def test_no_model_training(actual_artifact):

    assert actual_artifact[
        "boundaries"
    ]["model_training_performed"] is False

    assert actual_artifact[
        "boundaries"
    ]["preprocessing_refitted"] is False


def test_no_clinical_claims(actual_artifact):

    assert actual_artifact[
        "boundaries"
    ]["is_clinical_assessment"] is False


def test_independent_numeric_validation(
    actual_artifact,
):

    summary = validate_attribution_numerics(
        actual_artifact
    )

    assert summary[
        "total_explanations"
    ] == 32

    assert summary[
        "total_feature_attributions"
    ] == 384

    assert summary[
        "maximum_completeness_error"
    ] <= COMPLETENESS_TOLERANCE


# =================================================
# Artifact integrity and tamper detection
# =================================================


def test_digest_tampering_rejected(
    actual_artifact,
):

    modified = deepcopy(
        actual_artifact
    )

    modified["model_id"] = "incorrect-model"

    with pytest.raises(
        IntegratedGradientsError,
        match="artifact_digest mismatch",
    ):

        validate_attribution_numerics(
            modified
        )


def test_attribution_tampering_rejected(
    actual_artifact,
):

    modified = deepcopy(
        actual_artifact
    )

    modified["explanations"][0][
        "feature_attributions"
    ][0]["attribution_value"] += 0.5

    refresh_digest(
        modified
    )

    with pytest.raises(
        IntegratedGradientsError
    ):

        validate_attribution_numerics(
            modified
        )


def test_tolerance_tampering_rejected(
    actual_artifact,
):

    modified = deepcopy(
        actual_artifact
    )

    modified[
        "completeness_absolute_tolerance"
    ] = 0.1

    refresh_digest(
        modified
    )

    with pytest.raises(
        IntegratedGradientsError,
        match="tolerance was changed",
    ):

        validate_attribution_numerics(
            modified
        )


def test_partition_tampering_rejected(
    actual_artifact,
):

    modified = deepcopy(
        actual_artifact
    )

    modified[
        "explanations"
    ][0]["partition"] = "test"

    refresh_digest(
        modified
    )

    with pytest.raises(
        IntegratedGradientsError,
        match="partition mismatch",
    ):

        validate_attribution_numerics(
            modified
        )


def test_integration_history_tampering_rejected(
    actual_artifact,
):

    modified = deepcopy(
        actual_artifact
    )

    modified["explanations"][0][
        "integration_history"
    ][0]["gradient_evaluation_points"] = 1

    refresh_digest(
        modified
    )

    with pytest.raises(
        IntegratedGradientsError,
        match="path point count",
    ):

        validate_attribution_numerics(
            modified
        )


def test_idempotent_artifact_write(
    actual_artifact,
    tmp_path,
):

    path = tmp_path / "attributions.json"

    write_attribution_artifact(
        actual_artifact,
        path,
    )

    original_bytes = path.read_bytes()

    write_attribution_artifact(
        actual_artifact,
        path,
    )

    assert path.read_bytes() == original_bytes


def test_deterministic_reproduction(
    actual_artifact,
    tmp_path,
):

    path = tmp_path / "attributions.json"

    write_attribution_artifact(
        actual_artifact,
        path,
    )

    original_bytes = path.read_bytes()

    report = assess_integrated_gradients(
        path
    )

    assert report[
        "deterministic_reproduction"
    ] == "PASS"

    assert report[
        "artifact_preservation"
    ] == "PASS"

    assert path.read_bytes() == original_bytes