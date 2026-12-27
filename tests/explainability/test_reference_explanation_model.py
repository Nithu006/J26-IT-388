from __future__ import annotations

import json
import sys

from pathlib import Path

import numpy as np
import pytest

from scipy.special import expit


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts/explainability"),
)


from reference_explanation_model import (
    MODEL_IDS,
    MODEL_SPECS,
    ExplanationModelError,
    ReferenceExplanationContext,
    validate_matrix,
    validate_probability_matrix,
    validate_output_vector,
    validate_mlp_parameters,
    mlp_forward,
    mlp_probability_gradient,
    verify_embedded_digest,
)

from validate_reference_explanation_model import (
    assess_reference_explanation_models,
    validate_mlp_gradient,
    render_markdown,
    write_reports,
)

from reference_explanation_samples import digest


# ---------------------------------------------------------
# Isolated numerical contract tests
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "row_count",
    [1, 8, 32, 64, 96],
)
def test_valid_matrix_dimensions(row_count):

    X = np.zeros((row_count, 12))

    result = validate_matrix(X)

    assert result.shape == (row_count, 12)

    assert result.dtype == np.float64


@pytest.mark.parametrize(
    "X",
    [
        np.zeros(12),
        np.zeros((1, 11)),
        np.zeros((1, 13)),
        np.zeros((0, 12)),
        np.zeros((1, 12, 1)),
        np.zeros((1, 12), dtype=bool),
        np.zeros((1, 12), dtype=complex),
        np.full((1, 12), "0.5"),
        np.full((1, 12), np.nan),
        np.full((1, 12), np.inf),
        [[0.5] * 12],
    ],
)
def test_invalid_matrix_rejected(X):

    with pytest.raises(ExplanationModelError):

        validate_matrix(X)


def test_matrix_defensive_copy():

    X = np.ones((2, 12))

    result = validate_matrix(X)

    result[0, 0] = 999.0

    assert X[0, 0] == 1.0


def test_probability_matrix():

    values = np.array([
        [0.25, 0.75],
        [0.75, 0.25],
    ])

    result = validate_probability_matrix(
        values,
        2,
    )

    np.testing.assert_array_equal(
        result,
        values,
    )


@pytest.mark.parametrize(
    "values",
    [
        [[0.4, 0.4]],
        [[-0.1, 1.1]],
        [[0.2, np.nan]],
        [[0.1, 0.2, 0.7]],
        [0.4, 0.6],
    ],
)
def test_invalid_probability_matrix(values):

    with pytest.raises(ExplanationModelError):

        validate_probability_matrix(
            values,
            1,
        )


@pytest.mark.parametrize(
    "values",
    [
        [[0.1]],
        [np.nan],
        [np.inf],
        [],
    ],
)
def test_invalid_output_vectors(values):

    with pytest.raises(ExplanationModelError):

        validate_output_vector(
            values,
            1,
        )


def test_document_digest():

    document = {"value": 10}

    document["sample_digest"] = digest(
        document
    )

    assert verify_embedded_digest(
        document,
        "sample_digest",
    ) == document["sample_digest"]


def test_tampered_document_digest():

    document = {"value": 10}

    document["sample_digest"] = digest(
        document
    )

    document["value"] = 11

    with pytest.raises(ExplanationModelError):

        verify_embedded_digest(
            document,
            "sample_digest",
        )


# ---------------------------------------------------------
# Independent neural numerical fixture
#
# These fixed arrays are not trained models.
# They isolate the chain-rule implementation.
# ---------------------------------------------------------


@pytest.fixture
def neural_fixture():

    w1 = np.zeros((12, 32))

    w2 = np.zeros((32, 16))

    w3 = np.zeros((16, 1))

    b1 = np.ones(32)

    b2 = np.ones(16)

    b3 = np.zeros(1)

    # A single active path:
    # x0 -> hidden unit 0 -> hidden unit 0 -> output.

    w1[0, 0] = 0.5

    w2[0, 0] = 0.8

    w3[0, 0] = 1.2

    weights = (w1, w2, w3)

    biases = (b1, b2, b3)

    return weights, biases


def test_mlp_parameter_shapes(neural_fixture):

    weights, biases = neural_fixture

    validate_mlp_parameters(
        weights,
        biases,
    )


def test_mlp_invalid_parameter_shape(neural_fixture):

    weights, biases = neural_fixture

    weights = (
        np.zeros((11, 32)),
        weights[1],
        weights[2],
    )

    with pytest.raises(ExplanationModelError):

        validate_mlp_parameters(
            weights,
            biases,
        )


def test_mlp_known_forward_output(neural_fixture):

    weights, biases = neural_fixture

    X = np.zeros((1, 12))

    probability, _, _ = mlp_forward(
        X,
        weights,
        biases,
    )

    expected = expit(
        1.2 * (0.8 * 1.0 + 1.0)
    )

    assert probability[0] == pytest.approx(
        expected
    )


def test_mlp_known_gradient(neural_fixture):

    weights, biases = neural_fixture

    X = np.zeros((1, 12))

    probability, _, _ = mlp_forward(
        X,
        weights,
        biases,
    )

    gradient = mlp_probability_gradient(
        X,
        weights,
        biases,
    )

    expected = (
        probability[0]
        * (1.0 - probability[0])
        * 1.2
        * 0.8
        * 0.5
    )

    assert gradient.shape == (1, 12)

    assert gradient[0, 0] == pytest.approx(
        expected
    )

    np.testing.assert_array_equal(
        gradient[0, 1:],
        np.zeros(11),
    )


def test_mlp_relu_inactive_gradient(neural_fixture):

    weights, biases = neural_fixture

    X = np.zeros((1, 12))

    X[0, 0] = -3.0

    gradient = mlp_probability_gradient(
        X,
        weights,
        biases,
    )

    np.testing.assert_array_equal(
        gradient,
        np.zeros((1, 12)),
    )


def test_mlp_input_preservation(neural_fixture):

    weights, biases = neural_fixture

    X = np.ones((2, 12))

    original = X.copy()

    mlp_probability_gradient(
        X,
        weights,
        biases,
    )

    np.testing.assert_array_equal(
        X,
        original,
    )


# ---------------------------------------------------------
# Integration with frozen DS11 reference models
# ---------------------------------------------------------


@pytest.fixture(scope="module")
def context():

    return ReferenceExplanationContext()


@pytest.fixture(scope="module")
def models(context):

    return {
        model_id: context.model(model_id)
        for model_id in MODEL_IDS
    }


def test_feature_inventory(context):

    assert len(context.feature_names) == 12


@pytest.mark.parametrize(
    "model_id",
    MODEL_IDS,
)
def test_model_identity(models, model_id):

    description = models[
        model_id
    ].describe()

    assert description["model_id"] == model_id

    assert description["model_version"] == "1.0.0"

    assert description["positive_class"] == 1


@pytest.mark.parametrize(
    "model_id",
    MODEL_IDS,
)
@pytest.mark.parametrize(
    "collection,expected_size",
    [
        ("background", 64),
        ("evaluation", 32),
        ("stability", 8),
    ],
)
def test_sample_matrix(
    context,
    model_id,
    collection,
    expected_size,
):

    matrix = context.matrix(
        model_id,
        collection,
    )

    assert matrix.shape == (
        expected_size,
        12,
    )

    assert np.isfinite(matrix).all()


@pytest.mark.parametrize(
    "model_id",
    MODEL_IDS,
)
def test_prediction_dimensions(
    context,
    models,
    model_id,
):

    matrix = context.matrix(
        model_id,
        "evaluation",
    )

    model = models[model_id]

    probabilities = model.predict_proba(
        matrix
    )

    positive = model.predict_positive(
        matrix
    )

    assert probabilities.shape == (32, 2)

    assert positive.shape == (32,)

    np.testing.assert_array_equal(
        positive,
        probabilities[:, 1],
    )


@pytest.mark.parametrize(
    "model_id",
    MODEL_IDS,
)
def test_model_probability_range(
    context,
    models,
    model_id,
):

    matrix = context.matrix(
        model_id,
        "evaluation",
    )

    probability = models[
        model_id
    ].predict_positive(matrix)

    assert np.isfinite(probability).all()

    assert np.all(probability >= 0)

    assert np.all(probability <= 1)


@pytest.mark.parametrize(
    "model_id",
    MODEL_IDS,
)
def test_model_determinism(
    context,
    models,
    model_id,
):

    matrix = context.matrix(
        model_id,
        "background",
    )

    model = models[model_id]

    np.testing.assert_array_equal(
        model.predict_positive(matrix),
        model.predict_positive(matrix),
    )


@pytest.mark.parametrize(
    "model_id",
    MODEL_IDS,
)
def test_model_input_preservation(
    context,
    models,
    model_id,
):

    X = context.matrix(
        model_id,
        "evaluation",
    )

    before = X.copy()

    models[model_id].predict_proba(X)

    np.testing.assert_array_equal(
        X,
        before,
    )


@pytest.mark.parametrize(
    "model_id",
    MODEL_IDS,
)
def test_unsupported_output_rejected(
    context,
    models,
    model_id,
):

    matrix = context.matrix(
        model_id,
        "evaluation",
    )

    with pytest.raises(ExplanationModelError):

        models[model_id].predict_output(
            matrix,
            "unsupported",
        )


def test_unknown_model_rejected(context):

    with pytest.raises(ExplanationModelError):

        context.model("unknown-model")


@pytest.mark.parametrize(
    "collection",
    ["test", "train", "unknown"],
)
def test_unsupported_collection_rejected(
    context,
    collection,
):

    with pytest.raises(ExplanationModelError):

        context.rows(collection)


def test_shared_standardized_profile(context):

    standard = context.matrix(
        "c4-reference-logistic",
        "evaluation",
    )

    mlp = context.matrix(
        "c4-reference-mlp",
        "evaluation",
    )

    np.testing.assert_array_equal(
        standard,
        mlp,
    )


def test_shared_unscaled_profile(context):

    forest = context.matrix(
        "c4-reference-random-forest",
        "evaluation",
    )

    xgboost = context.matrix(
        "c4-reference-xgboost",
        "evaluation",
    )

    np.testing.assert_array_equal(
        forest,
        xgboost,
    )


def test_sample_copy_preservation(context):

    first = context.rows("evaluation")

    first[0]["observation_id"] = "MODIFIED"

    second = context.rows("evaluation")

    assert second[0]["observation_id"] != "MODIFIED"


def test_logistic_output_link(context, models):

    model_id = "c4-reference-logistic"

    model = models[model_id]

    X = context.matrix(
        model_id,
        "evaluation",
    )

    logits = model.predict_output(
        X,
        "log_odds",
    )

    probability = model.predict_positive(X)

    np.testing.assert_allclose(
        expit(logits),
        probability,
        rtol=1e-10,
        atol=1e-12,
    )


def test_linear_parameter_defensive_copy(models):

    model = models[
        "c4-reference-logistic"
    ]

    coefficients, _ = model.linear_parameters()

    original = coefficients.copy()

    coefficients[0] = 999.0

    actual, _ = model.linear_parameters()

    np.testing.assert_array_equal(
        actual,
        original,
    )


def test_xgboost_margin_link(context, models):

    model_id = "c4-reference-xgboost"

    model = models[model_id]

    X = context.matrix(
        model_id,
        "evaluation",
    )

    margin = model.predict_output(
        X,
        "raw_margin",
    )

    np.testing.assert_allclose(
        expit(margin),
        model.predict_positive(X),
        rtol=1e-6,
        atol=1e-7,
    )


@pytest.mark.parametrize(
    "model_id",
    [
        "c4-reference-random-forest",
        "c4-reference-xgboost",
    ],
)
def test_detached_tree_equivalence(
    context,
    models,
    model_id,
):

    model = models[model_id]

    X = context.matrix(
        model_id,
        "evaluation",
    )

    first = model.copy_tree_estimator()

    second = model.copy_tree_estimator()

    assert first is not second

    np.testing.assert_allclose(
        first.predict_proba(X),
        model.predict_proba(X),
        rtol=1e-6,
        atol=1e-7,
    )


@pytest.mark.parametrize(
    "model_id",
    [
        "c4-reference-logistic",
        "c4-reference-mlp",
    ],
)
def test_unsupported_tree_access(
    models,
    model_id,
):

    with pytest.raises(ExplanationModelError):

        models[model_id].copy_tree_estimator()


@pytest.mark.parametrize(
    "model_id",
    [
        "c4-reference-logistic",
        "c4-reference-random-forest",
        "c4-reference-xgboost",
    ],
)
def test_unsupported_gradient_access(
    context,
    models,
    model_id,
):

    with pytest.raises(ExplanationModelError):

        models[model_id].probability_gradient(
            context.matrix(
                model_id,
                "stability",
            )
        )


def test_actual_mlp_forward_equivalence(
    context,
    models,
):

    model_id = "c4-reference-mlp"

    model = models[model_id]

    X = context.matrix(
        model_id,
        "evaluation",
    )

    weights, biases = model.mlp_parameters()

    probability, _, _ = mlp_forward(
        X,
        weights,
        biases,
    )

    np.testing.assert_allclose(
        probability,
        model.predict_positive(X),
        rtol=1e-10,
        atol=1e-12,
    )


def test_actual_mlp_gradient_dimensions(
    context,
    models,
):

    model = models["c4-reference-mlp"]

    X = context.matrix(
        "c4-reference-mlp",
        "stability",
    )

    gradient = model.probability_gradient(X)

    assert gradient.shape == (8, 12)

    assert np.isfinite(gradient).all()


def test_actual_mlp_gradient_numerical_equivalence(
    context,
    models,
):

    result = validate_mlp_gradient(
        models["c4-reference-mlp"],
        context.matrix(
            "c4-reference-mlp",
            "stability",
        ),
    )

    assert result["gradient_validation"] == "PASS"

    assert result["compared_gradient_components"] > 0

    assert (
        result["compared_gradient_components"]
        + result["skipped_relu_boundary_components"]
    ) == 96


def test_mlp_parameter_copy(models):

    model = models["c4-reference-mlp"]

    weights, biases = model.mlp_parameters()

    original_weight = weights[0].copy()

    weights[0][0, 0] = 999.0

    biases[0][0] = 999.0

    actual_weights, _ = model.mlp_parameters()

    np.testing.assert_array_equal(
        actual_weights[0],
        original_weight,
    )


def test_source_preservation(context):

    context.assert_sources_preserved()


# ---------------------------------------------------------
# Report validation
# ---------------------------------------------------------


@pytest.fixture(scope="module")
def report():

    return assess_reference_explanation_models()


def test_report_model_count(report):

    assert report["model_count"] == 4


def test_report_status(report):

    assert report["overall_status"] == (
        "PASS_WITH_LIMITATIONS"
    )


def test_report_research_boundaries(report):

    boundaries = report["research_boundaries"]

    assert boundaries["trained_model_execution"] is True

    assert boundaries["original_ds11_feature_file_loaded"] is False

    assert boundaries["target_labels_loaded"] is False

    assert boundaries["test_predictive_evaluation"] is False

    assert boundaries["input_gradient_validation"] is True

    assert boundaries["actual_explanation_generation"] is False

    assert boundaries["clinical_assessment"] is False


def test_report_digest(report):

    body = dict(report)

    recorded = body.pop("report_digest")

    assert recorded == digest(body)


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


def test_markdown_report(report):

    markdown = render_markdown(report)

    assert "c4-reference-logistic" in markdown

    assert "c4-reference-random-forest" in markdown

    assert "c4-reference-xgboost" in markdown

    assert "c4-reference-mlp" in markdown

    assert "clinical validity" in markdown