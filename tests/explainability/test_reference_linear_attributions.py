from __future__ import annotations

import json
import sys

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from scipy.special import expit


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts/explainability"),
)


from reference_linear_attributions import (
    MODEL_ID,
    METHOD_ID,
    OUTPUT_SPACE,
    FEATURE_COUNT,
    ATTRIBUTION_TOLERANCE,
    LinearAttributionError,
    calculate_exact_attributions,
    attribution_direction,
    build_feature_record,
    build_attribution_artifact,
    write_attribution_artifact,
)

from validate_reference_linear_attributions import (
    validate_attribution_artifact,
    summarize_attributions,
    assess_linear_attributions,
    render_markdown,
    write_reports,
)

from reference_explanation_samples import digest


# ---------------------------------------------------------
# Independent numerical fixtures
# ---------------------------------------------------------


@pytest.fixture
def numerical_fixture():

    background = np.zeros((2, 12))

    background[0, :2] = [0.0, 2.0]

    background[1, :2] = [2.0, 4.0]

    evaluation = np.zeros((1, 12))

    evaluation[0, :2] = [4.0, 1.0]

    weights = np.zeros(12)

    weights[:2] = [0.5, -2.0]

    intercept = 0.25

    return (
        background,
        evaluation,
        weights,
        intercept,
    )


def test_reference_background_mean(
    numerical_fixture,
):

    result = calculate_exact_attributions(
        *numerical_fixture
    )

    expected = np.zeros(12)

    expected[:2] = [1.0, 3.0]

    np.testing.assert_array_equal(
        result["reference_mean"],
        expected,
    )


def test_known_baseline(
    numerical_fixture,
):

    result = calculate_exact_attributions(
        *numerical_fixture
    )

    assert result["baseline_output"] == (
        pytest.approx(-5.25)
    )


def test_known_feature_attributions(
    numerical_fixture,
):

    result = calculate_exact_attributions(
        *numerical_fixture
    )

    expected = np.zeros((1, 12))

    expected[0, :2] = [1.5, 4.0]

    np.testing.assert_allclose(
        result["contributions"],
        expected,
        rtol=0.0,
        atol=1e-12,
    )


def test_known_model_output(numerical_fixture):

    result = calculate_exact_attributions(
        *numerical_fixture
    )

    assert result["outputs"][0] == (
        pytest.approx(0.25)
    )


def test_known_output_reconstruction(
    numerical_fixture,
):

    result = calculate_exact_attributions(
        *numerical_fixture
    )

    assert result[
        "reconstructed_outputs"
    ][0] == pytest.approx(0.25)

    assert result["residuals"][0] == (
        pytest.approx(0.0)
    )


def test_zero_contribution_at_reference_mean(
    numerical_fixture,
):

    background, _, weights, intercept = (
        numerical_fixture
    )

    evaluation = background.mean(
        axis=0
    ).reshape(1, 12)

    result = calculate_exact_attributions(
        background,
        evaluation,
        weights,
        intercept,
    )

    np.testing.assert_array_equal(
        result["contributions"],
        np.zeros((1, 12)),
    )


def test_zero_coefficients():

    background = np.zeros((2, 12))

    evaluation = np.ones((3, 12))

    result = calculate_exact_attributions(
        background,
        evaluation,
        np.zeros(12),
        0.75,
    )

    np.testing.assert_array_equal(
        result["contributions"],
        np.zeros((3, 12)),
    )

    np.testing.assert_allclose(
        result["outputs"],
        np.full(3, 0.75),
    )


def test_negative_contribution():

    background = np.zeros((2, 12))

    evaluation = np.ones((1, 12))

    weights = np.zeros(12)

    weights[0] = -2.0

    result = calculate_exact_attributions(
        background,
        evaluation,
        weights,
        0.0,
    )

    assert result[
        "contributions"
    ][0, 0] == -2.0


@pytest.mark.parametrize(
    "value,expected",
    [
        (0.5, "increases_output"),
        (-0.5, "decreases_output"),
        (0.0, "no_change"),
        (-0.0, "no_change"),
    ],
)
def test_attribution_direction(value, expected):

    assert attribution_direction(value) == expected


def test_input_preservation(numerical_fixture):

    background, evaluation, weights, intercept = (
        numerical_fixture
    )

    original_background = background.copy()

    original_evaluation = evaluation.copy()

    original_weights = weights.copy()

    calculate_exact_attributions(
        background,
        evaluation,
        weights,
        intercept,
    )

    np.testing.assert_array_equal(
        background,
        original_background,
    )

    np.testing.assert_array_equal(
        evaluation,
        original_evaluation,
    )

    np.testing.assert_array_equal(
        weights,
        original_weights,
    )


@pytest.mark.parametrize(
    "invalid_weights",
    [
        np.ones(11),
        np.ones(13),
        np.full(12, np.nan),
        np.full(12, np.inf),
        np.ones(12, dtype=bool),
        np.full(12, "0.5"),
    ],
)
def test_invalid_coefficients_rejected(
    numerical_fixture,
    invalid_weights,
):

    background, evaluation, _, intercept = (
        numerical_fixture
    )

    with pytest.raises(LinearAttributionError):

        calculate_exact_attributions(
            background,
            evaluation,
            invalid_weights,
            intercept,
        )


@pytest.mark.parametrize(
    "intercept",
    [True, "1.0", np.nan, np.inf],
)
def test_invalid_intercept_rejected(
    numerical_fixture,
    intercept,
):

    background, evaluation, weights, _ = (
        numerical_fixture
    )

    with pytest.raises(LinearAttributionError):

        calculate_exact_attributions(
            background,
            evaluation,
            weights,
            intercept,
        )


@pytest.mark.parametrize(
    "bad_matrix",
    [
        np.zeros((0, 12)),
        np.zeros((1, 11)),
        np.zeros(12),
        np.full((1, 12), np.nan),
    ],
)
def test_invalid_background_rejected(
    numerical_fixture,
    bad_matrix,
):

    _, evaluation, weights, intercept = (
        numerical_fixture
    )

    with pytest.raises(ValueError):

        calculate_exact_attributions(
            bad_matrix,
            evaluation,
            weights,
            intercept,
        )


def test_background_order_invariance(
    numerical_fixture,
):

    background, evaluation, weights, intercept = (
        numerical_fixture
    )

    first = calculate_exact_attributions(
        background,
        evaluation,
        weights,
        intercept,
    )

    second = calculate_exact_attributions(
        background[::-1],
        evaluation,
        weights,
        intercept,
    )

    np.testing.assert_allclose(
        first["contributions"],
        second["contributions"],
        rtol=0.0,
        atol=1e-12,
    )


# ---------------------------------------------------------
# Missingness-aware feature attribution tests
# ---------------------------------------------------------


@pytest.fixture
def feature_row():

    return {
        "raw_values": [None],
        "availability_mask": [0],
        "imputed_feature_names": ["feature_a"],
        "transformed_values": {
            "logistic_regression": [0.5],
        },
    }


def test_imputed_feature_nonzero_attribution(
    feature_row,
):

    result = build_feature_record(
        name="feature_a",
        index=0,
        row=feature_row,
        reference_mean=0.2,
        coefficient=2.0,
        contribution=0.6,
    )

    assert result["attribution_value"] == (
        pytest.approx(0.6)
    )

    assert result["raw_value"] is None

    assert result["source_value_available"] is False

    assert result["is_imputed"] is True

    assert result["input_provenance"] == (
        "training_median_imputed"
    )

    assert result["real_world_evidence"] is False


def test_observed_synthetic_feature(feature_row):

    feature_row["raw_values"][0] = 0.7

    feature_row["availability_mask"][0] = 1

    feature_row["imputed_feature_names"] = []

    result = build_feature_record(
        "feature_a",
        0,
        feature_row,
        0.2,
        2.0,
        0.6,
    )

    assert result["source_value_available"] is True

    assert result["is_imputed"] is False

    assert result["input_provenance"] == (
        "observed_synthetic_value"
    )

    assert result["real_world_evidence"] is False


def test_inconsistent_missingness_rejected(
    feature_row,
):

    feature_row["availability_mask"][0] = 1

    with pytest.raises(LinearAttributionError):

        build_feature_record(
            "feature_a",
            0,
            feature_row,
            0.2,
            2.0,
            0.6,
        )


def test_inconsistent_imputation_rejected(
    feature_row,
):

    feature_row["imputed_feature_names"] = []

    with pytest.raises(LinearAttributionError):

        build_feature_record(
            "feature_a",
            0,
            feature_row,
            0.2,
            2.0,
            0.6,
        )


# ---------------------------------------------------------
# Integration with the actual frozen reference model
# ---------------------------------------------------------


@pytest.fixture(scope="module")
def artifact():

    return build_attribution_artifact()


def test_actual_model_identity(artifact):

    assert artifact["model_id"] == MODEL_ID

    assert artifact["model_version"] == "1.0.0"

    assert artifact["method"] == METHOD_ID

    assert artifact["output_space"] == OUTPUT_SPACE


def test_actual_explanation_count(artifact):

    assert len(
        artifact["explanations"]
    ) == 32


def test_actual_feature_attribution_count(artifact):

    assert sum(
        len(
            row["feature_attributions"]
        )
        for row in artifact["explanations"]
    ) == 384


def test_actual_background_count(artifact):

    assert artifact["background_count"] == 64

    assert artifact["background_partition"] == "train"


def test_actual_evaluation_partition(artifact):

    assert all(
        row["partition"] == "validation"
        for row in artifact["explanations"]
    )


def test_actual_participant_isolation(artifact):

    assert len({
        row["participant_id"]
        for row in artifact["explanations"]
    }) == 32


def test_actual_feature_order(artifact):

    names = artifact["feature_names"]

    for record in artifact["explanations"]:

        assert [
            feature["feature_name"]
            for feature in record[
                "feature_attributions"
            ]
        ] == names


def test_actual_additivity(artifact):

    for row in artifact["explanations"]:

        assert row["additivity_passed"] is True

        assert (
            row["additivity_absolute_error"]
            <= ATTRIBUTION_TOLERANCE
        )


def test_actual_probability_link(artifact):

    for row in artifact["explanations"]:

        assert row["model_probability"] == (
            pytest.approx(
                expit(row["model_output"]),
                abs=ATTRIBUTION_TOLERANCE,
            )
        )


def test_actual_imputed_provenance(artifact):

    for record in artifact["explanations"]:

        for feature in record[
            "feature_attributions"
        ]:

            assert feature["real_world_evidence"] is False

            if feature["is_imputed"]:

                assert feature["raw_value"] is None

                assert feature[
                    "source_value_available"
                ] is False


def test_actual_research_boundaries(artifact):

    boundaries = artifact["research_boundaries"]

    assert boundaries["actual_explanation_generation"] is True

    assert boundaries["trained_model_execution"] is True

    assert boundaries["test_predictive_evaluation"] is False

    assert boundaries["model_training_performed"] is False

    assert boundaries["shap_library_executed"] is False

    assert boundaries["clinical_assessment"] is False


def test_actual_artifact_digest(artifact):

    body = dict(artifact)

    recorded = body.pop("artifact_digest")

    assert digest(body) == recorded


def test_actual_deterministic_reconstruction(
    artifact,
):

    expected = build_attribution_artifact()

    assert artifact == expected


def test_actual_validation(artifact):

    validate_attribution_artifact(
        artifact,
        artifact,
    )


def test_modified_attribution_rejected(artifact):

    modified = deepcopy(artifact)

    modified["explanations"][0][
        "feature_attributions"
    ][0]["attribution_value"] += 1.0

    with pytest.raises(
        LinearAttributionError,
        match="integrity mismatch",
    ):

        validate_attribution_artifact(
            modified,
            artifact,
        )


def test_rehashed_artifact_rejected(artifact):

    modified = deepcopy(artifact)

    modified["explanations"][0][
        "feature_attributions"
    ][0]["attribution_value"] += 1.0

    modified.pop("artifact_digest")

    modified["artifact_digest"] = digest(
        modified
    )

    with pytest.raises(
        LinearAttributionError,
        match="reconstruction mismatch",
    ):

        validate_attribution_artifact(
            modified,
            artifact,
        )


def test_independent_formula_rejection(
    artifact,
):

    # Supply a deliberately altered artifact as both
    # arguments to isolate the independent scalar
    # formula validation from reconstruction checking.

    modified = deepcopy(artifact)

    modified["explanations"][0][
        "feature_attributions"
    ][0]["attribution_value"] += 1.0

    modified.pop("artifact_digest")

    modified["artifact_digest"] = digest(
        modified
    )

    with pytest.raises(
        LinearAttributionError,
        match="individual feature attribution",
    ):

        validate_attribution_artifact(
            modified,
            modified,
        )


def test_attribution_summary(artifact):

    summary = summarize_attributions(
        artifact
    )

    assert summary["explanation_count"] == 32

    assert summary["total_feature_attributions"] == 384

    assert summary["additivity_passed_count"] == 32

    assert (
        summary["observed_feature_attributions"]
        + summary["imputed_feature_attributions"]
    ) == 384

    assert (
        summary["positive_attributions"]
        + summary["negative_attributions"]
        + summary["zero_attributions"]
    ) == 384


def test_artifact_creation_and_idempotency(
    tmp_path,
    artifact,
):

    path = tmp_path / "attributions.json"

    assert write_attribution_artifact(
        artifact,
        path,
    ) == "CREATED"

    original = path.read_bytes()

    assert write_attribution_artifact(
        artifact,
        path,
    ) == "EXISTING_VERIFIED"

    assert path.read_bytes() == original


def test_existing_artifact_not_overwritten(
    tmp_path,
    artifact,
):

    path = tmp_path / "attributions.json"

    path.write_text(
        '{"invalid": true}',
        encoding="utf-8",
    )

    original = path.read_bytes()

    with pytest.raises(LinearAttributionError):

        write_attribution_artifact(
            artifact,
            path,
        )

    assert path.read_bytes() == original


# ---------------------------------------------------------
# Automated research report validation
# ---------------------------------------------------------


@pytest.fixture(scope="module")
def report(tmp_path_factory, artifact):

    directory = tmp_path_factory.mktemp(
        "linear_attribution_report"
    )

    path = directory / "attributions.json"

    write_attribution_artifact(
        artifact,
        path,
    )

    return assess_linear_attributions(
        path
    )


def test_report_status(report):

    assert report["overall_status"] == (
        "PASS_WITH_LIMITATIONS"
    )


def test_report_additivity(report):

    assert report["checks"]["additivity"] == "PASS"

    assert report["summary"][
        "additivity_passed_count"
    ] == 32


def test_report_digest(report):

    body = dict(report)

    recorded = body.pop("report_digest")

    assert digest(body) == recorded


def test_report_files(tmp_path, report):

    json_path, markdown_path = write_reports(
        report,
        tmp_path,
    )

    assert json_path.is_file()

    assert markdown_path.is_file()

    assert json.loads(
        json_path.read_text(
            encoding="utf-8"
        )
    ) == report


def test_report_research_disclosure(report):

    markdown = render_markdown(report)

    assert "log-odds" in markdown

    assert "not causal effects" in markdown

    assert "Imputed feature contributions" in markdown