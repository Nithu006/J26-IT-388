
import sys

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts/modeling"),
)

import reference_features as rf

from reference_logistic import (
    load_config,
    validate_config,
    load_development_data,
    train_logistic,
    validate_model_parameters,
    validate_development_matrix,
    predict_probability,
    classify_probabilities,
    calculate_metrics,
    evaluate_development_partition,
    matrix_digest,
    snapshot_model_sources,
    write_model,
    stable_digest,
)

from validate_reference_logistic import (
    assess_logistic,
    verify_model_reconstruction,
    verify_probability_equivalence,
    verify_validation_isolation,
    build_coefficient_summary,
    majority_baseline,
    render_markdown,
)


@pytest.fixture(scope="module")
def loaded():

    return load_development_data()


@pytest.fixture(scope="module")
def development(loaded):

    return loaded[0]


@pytest.fixture(scope="module")
def preprocessing(loaded):

    return loaded[1]


@pytest.fixture(scope="module")
def fitted(development, preprocessing):

    return train_logistic(
        development["train"],
        preprocessing,
    )


@pytest.fixture(scope="module")
def parameters(fitted):

    return fitted[0]


@pytest.fixture(scope="module")
def persisted(tmp_path_factory):

    output = (
        tmp_path_factory.mktemp("logistic")
        / "artifacts"
    )

    write_model(output)

    return output


@pytest.fixture(scope="module")
def report(persisted):

    return assess_logistic(persisted)


def test_valid_configuration():

    assert validate_config(
        load_config()
    ) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("training_partition", "test"),
        ("evaluation_partition", "test"),
        ("allow_test_evaluation", True),
        ("classification_threshold", 0.6),
        ("positive_class", 0),
        ("preprocessing_profile", "random_forest"),
        ("prediction_origin", "simulated"),
        ("is_clinical_assessment", True),
        ("calibration_status", "calibrated"),
    ],
)
def test_invalid_configuration(field, value):

    config = load_config()

    config[field] = value

    assert validate_config(config)


def test_development_partition_inventory(
    development,
):

    assert set(development) == {
        "train",
        "validation",
    }


@pytest.mark.parametrize(
    "partition,count",
    [
        ("train", 2453),
        ("validation", 522),
    ],
)
def test_development_matrix_shape(
    development,
    partition,
    count,
):

    data = development[partition]

    assert data["X"].shape == (count, 12)

    assert data["y"].shape == (count,)


def test_training_class_counts(development):

    counts = np.bincount(
        development["train"]["y"]
    )

    assert counts.tolist() == [1439, 1014]


def test_validation_class_counts(development):

    counts = np.bincount(
        development["validation"]["y"]
    )

    assert counts.tolist() == [336, 186]


def test_model_parameters_valid(parameters):

    validate_model_parameters(parameters)


def test_model_feature_order(parameters):

    assert parameters["feature_names"] == (
        rf.get_feature_order()
    )


def test_model_dimensions(parameters):

    assert len(parameters["coefficients"]) == 12

    assert np.isfinite(
        parameters["intercept"]
    )


def test_model_training_source(parameters):

    assert parameters["training_partition"] == "train"

    assert parameters[
        "training_observation_count"
    ] == 2453

    assert parameters[
        "training_participant_count"
    ] == 210


def test_trained_model_metadata(parameters):

    assert parameters["is_trained_model"] is True

    assert parameters["prediction_origin"] == (
        "reference_model"
    )

    assert parameters["data_origin"] == "synthetic"

    assert parameters[
        "is_clinical_assessment"
    ] is False


def test_training_matrix_digest(
    development,
    parameters,
):

    assert parameters[
        "training_matrix_digest"
    ] == matrix_digest(
        development["train"]
    )


def test_preprocessing_alignment(
    preprocessing,
    parameters,
):

    assert parameters[
        "preprocessing_parameters_digest"
    ] == preprocessing["parameters_digest"]


def test_validation_cannot_train(
    development,
    preprocessing,
):

    with pytest.raises(ValueError):

        train_logistic(
            development["validation"],
            preprocessing,
        )


def test_relabelled_validation_rejected(
    development,
    preprocessing,
):

    data = deepcopy(
        development["validation"]
    )

    data["partition"] = "train"

    with pytest.raises(ValueError):

        train_logistic(
            data,
            preprocessing,
        )


def test_invalid_training_membership(
    development,
    preprocessing,
):

    data = deepcopy(
        development["train"]
    )

    data["observation_ids"][0] = (
        development["validation"][
            "observation_ids"
        ][0]
    )

    with pytest.raises(ValueError):

        train_logistic(
            data,
            preprocessing,
        )


def test_invalid_participant_membership(
    development,
):

    data = deepcopy(
        development["train"]
    )

    data["participant_ids"][0] = "INVALID"

    with pytest.raises(ValueError):

        validate_development_matrix(
            data,
            "train",
        )


def test_nonfinite_training_rejected(
    development,
    preprocessing,
):

    data = deepcopy(
        development["train"]
    )

    data["X"][0, 0] = np.nan

    with pytest.raises(ValueError):

        train_logistic(
            data,
            preprocessing,
        )


@pytest.mark.parametrize(
    "partition",
    ["train", "validation"],
)
def test_probability_range(
    development,
    parameters,
    partition,
):

    probabilities = predict_probability(
        development[partition]["X"],
        parameters,
    )

    assert np.isfinite(probabilities).all()

    assert np.all(probabilities >= 0)

    assert np.all(probabilities <= 1)


def test_sklearn_probability_equivalence(
    development,
    fitted,
):

    parameters, classifier = fitted

    results = verify_probability_equivalence(
        development,
        parameters,
        classifier,
    )

    assert results["train"]["status"] == "PASS"

    assert results["validation"]["status"] == "PASS"


def test_classification_threshold():

    predictions = classify_probabilities(
        [0.0, 0.49, 0.5, 0.51, 1.0]
    )

    assert predictions.tolist() == [
        0, 0, 1, 1, 1
    ]


@pytest.mark.parametrize(
    "values",
    [
        [-0.1],
        [1.1],
        [np.nan],
        [np.inf],
        [],
    ],
)
def test_invalid_probabilities(values):

    with pytest.raises(ValueError):

        classify_probabilities(values)


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, np.nan, True],
)
def test_invalid_threshold(threshold):

    with pytest.raises(ValueError):

        classify_probabilities(
            [0.5],
            threshold,
        )


def test_invalid_prediction_dimensions(
    parameters,
):

    with pytest.raises(ValueError):

        predict_probability(
            np.zeros((2, 11)),
            parameters,
        )


def test_nonfinite_prediction_rejected(
    parameters,
):

    X = np.zeros((1, 12))

    X[0, 0] = np.inf

    with pytest.raises(ValueError):

        predict_probability(
            X,
            parameters,
        )


def test_model_mutation_rejected(parameters):

    invalid = deepcopy(parameters)

    invalid["coefficients"][0] += 0.1

    with pytest.raises(ValueError):

        validate_model_parameters(invalid)


def test_invalid_feature_order(parameters):

    invalid = deepcopy(parameters)

    invalid["feature_names"].reverse()

    invalid.pop("model_digest")

    invalid["model_digest"] = stable_digest(
        invalid
    )

    with pytest.raises(ValueError):

        validate_model_parameters(invalid)


def test_perfect_classification_metrics():

    metrics = calculate_metrics(
        np.asarray([0, 0, 1, 1]),
        np.asarray([0.1, 0.2, 0.8, 0.9]),
    )

    assert metrics["accuracy"] == 1.0

    assert metrics["precision"] == 1.0

    assert metrics["recall"] == 1.0

    assert metrics["f1"] == 1.0

    assert metrics["roc_auc"] == 1.0


def test_confusion_matrix_accounting(
    development,
    parameters,
):

    metrics = evaluate_development_partition(
        development["validation"],
        parameters,
    )

    assert sum(
        metrics["confusion_matrix"].values()
    ) == 522


def test_validation_metric_ranges(
    development,
    parameters,
):

    metrics = evaluate_development_partition(
        development["validation"],
        parameters,
    )

    for name in (
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "roc_auc",
        "average_precision",
        "brier_score",
    ):

        assert 0 <= metrics[name] <= 1

    assert metrics["log_loss"] >= 0


def test_test_evaluation_rejected(
    development,
    parameters,
):

    data = deepcopy(
        development["validation"]
    )

    data["partition"] = "test"

    with pytest.raises(
        ValueError,
        match="reserved",
    ):

        evaluate_development_partition(
            data,
            parameters,
        )


def test_majority_baseline(development):

    result = majority_baseline(
        development["train"],
        development["validation"],
    )

    assert result["majority_class"] == 0

    assert result[
        "validation_accuracy"
    ] == pytest.approx(336 / 522)


def test_model_reconstruction(
    development,
    preprocessing,
    parameters,
):

    repeated, _ = train_logistic(
        development["train"],
        preprocessing,
    )

    assert verify_model_reconstruction(
        parameters,
        repeated,
    ) == "PASS"


def test_validation_isolation(
    development,
    preprocessing,
    parameters,
):

    result = verify_validation_isolation(
        development,
        preprocessing,
        parameters,
    )

    assert result["status"] == "PASS"

    assert result[
        "validation_labels_modified"
    ] == 522


def test_coefficient_summary(parameters):

    rows = build_coefficient_summary(
        parameters
    )

    assert len(rows) == 12

    magnitudes = [
        row["absolute_coefficient"]
        for row in rows
    ]

    assert magnitudes == sorted(
        magnitudes,
        reverse=True,
    )


def test_source_preservation(
    development,
    preprocessing,
):

    before = snapshot_model_sources()

    train_logistic(
        development["train"],
        preprocessing,
    )

    assert snapshot_model_sources() == before


def test_manifest_integrity(report):

    assert report["manifest_integrity"] == "PASS"


def test_report_reconstruction(report):

    assert report["model_reconstruction"] == "PASS"


def test_report_digest(report):

    body = deepcopy(report)

    digest = body.pop("report_digest")

    assert stable_digest(body) == digest


def test_report_research_boundaries(report):

    boundaries = report[
        "verification_boundaries"
    ]

    assert boundaries[
        "model_training_performed"
    ] is True

    assert boundaries[
        "test_predictive_evaluation_performed"
    ] is False

    assert boundaries[
        "actual_shap_generated"
    ] is False

    assert boundaries[
        "clinical_assessment"
    ] is False


def test_report_partition_inventory(report):

    assert set(report["metrics"]) == {
        "train",
        "validation",
    }


def test_markdown_report(report):

    markdown = render_markdown(report)

    assert "Performance Metrics" in markdown

    assert "Coefficient Summary" in markdown

    assert "Majority-Class Baseline" in markdown


def test_existing_model_not_overwritten(
    persisted,
):

    with pytest.raises(FileExistsError):

        write_model(persisted)


def test_logistic_constructor_api_compatibility():

    import inspect

    from sklearn.linear_model import LogisticRegression

    config = load_config()

    hyperparameters = config["hyperparameters"]

    signature = inspect.signature(
        LogisticRegression
    )

    unsupported = (
        set(hyperparameters)
        - set(signature.parameters)
    )

    assert not unsupported, (
        f"Unsupported logistic parameters: "
        f"{sorted(unsupported)}"
    )


def test_current_l2_regularization_configuration():

    config = load_config()

    hyperparameters = config["hyperparameters"]

    assert hyperparameters["alpha"] == 1.0

    assert hyperparameters["l1_ratio"] == 0.0

    assert hyperparameters["solver"] == "lbfgs"

    assert "penalty" not in hyperparameters

    assert "C" not in hyperparameters


@pytest.mark.parametrize(
    "field,value",
    [
        ("alpha", 0.0),
        ("alpha", 2.0),
        ("l1_ratio", 0.5),
        ("l1_ratio", 1.0),
        ("penalty", "l2"),
        ("C", 1.0),
    ],
)
def test_unapproved_regularization_rejected(
    field,
    value,
):

    config = load_config()

    config["hyperparameters"][field] = value

    assert validate_config(config)


def test_logistic_api_minimal_fit():

    from sklearn.linear_model import LogisticRegression

    config = load_config()

    classifier = LogisticRegression(
        **config["hyperparameters"]
    )

    X = np.asarray([
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ])

    y = np.asarray([0, 0, 1, 1])

    classifier.fit(X, y)

    probabilities = classifier.predict_proba(X)

    assert probabilities.shape == (4, 2)

    assert np.isfinite(probabilities).all()

    assert np.all(probabilities >= 0.0)

    assert np.all(probabilities <= 1.0)

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(4),
    )

    assert classifier.classes_.tolist() == [0, 1]
