
import sys
import shutil

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from scipy.special import expit


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts/modeling"),
)

import reference_features as rf

from reference_xgboost import (
    load_config,
    validate_config,
    load_development_data,
    train_xgboost,
    validate_classifier,
    validate_model_metadata,
    model_structure_digest,
    native_model_digest,
    predict_probability,
    predict_margin,
    evaluate_development_partition,
    snapshot_model_sources,
    matrix_digest,
    stable_digest,
    write_model,
)

from validate_reference_xgboost import (
    assess_xgboost,
    verify_model_reconstruction,
    verify_probability_equivalence,
    verify_validation_isolation,
    build_importance_summary,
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

    return train_xgboost(
        development["train"],
        preprocessing,
    )


@pytest.fixture(scope="module")
def metadata(fitted):

    return fitted[0]


@pytest.fixture(scope="module")
def classifier(fitted):

    return fitted[1]


@pytest.fixture(scope="module")
def persisted(tmp_path_factory):

    output = (
        tmp_path_factory.mktemp("xgboost")
        / "artifacts"
    )

    write_model(output)

    return output


@pytest.fixture(scope="module")
def report(persisted):

    return assess_xgboost(persisted)


def test_valid_configuration():

    assert validate_config(load_config()) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("training_partition", "test"),
        ("evaluation_partition", "test"),
        ("allow_test_evaluation", True),
        ("preprocessing_profile", "logistic_regression"),
        ("positive_class", 0),
        ("classification_threshold", 0.6),
        ("data_origin", "external"),
        ("is_clinical_assessment", True),
        ("calibration_status", "calibrated"),
    ],
)
def test_invalid_configuration(field, value):

    config = load_config()

    config[field] = value

    assert validate_config(config)


@pytest.mark.parametrize(
    "field,value",
    [
        ("objective", "reg:squarederror"),
        ("n_estimators", 100),
        ("max_depth", 10),
        ("learning_rate", 0.3),
        ("random_state", None),
        ("n_jobs", -1),
        ("subsample", 1.0),
        ("reg_lambda", 0.0),
        ("early_stopping_rounds", 10),
        ("unknown_parameter", True),
    ],
)
def test_unapproved_hyperparameters(field, value):

    config = load_config()

    config["hyperparameters"][field] = value

    assert validate_config(config)


def test_development_partitions(development):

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
def test_matrix_dimensions(
    development,
    partition,
    count,
):

    data = development[partition]

    assert data["X"].shape == (count, 12)
    assert data["y"].shape == (count,)
    assert data["profile"] == "random_forest"
    assert np.isfinite(data["X"]).all()


def test_training_class_counts(development):

    assert np.bincount(
        development["train"]["y"]
    ).tolist() == [1439, 1014]


def test_validation_class_counts(development):

    assert np.bincount(
        development["validation"]["y"]
    ).tolist() == [336, 186]


def test_classifier_valid(classifier):

    validate_classifier(classifier)


def test_metadata_valid(metadata):

    validate_model_metadata(metadata)


def test_feature_order(metadata):

    assert metadata["feature_names"] == (
        rf.get_feature_order()
    )


def test_boosting_rounds(classifier):

    assert (
        classifier.get_booster()
        .num_boosted_rounds()
        == 200
    )


def test_tree_count(classifier):

    assert len(
        classifier.get_booster().get_dump()
    ) == 200


def test_class_order(classifier):

    assert classifier.classes_.tolist() == [0, 1]


def test_training_metadata(metadata):

    assert metadata["training_partition"] == "train"
    assert metadata["training_observation_count"] == 2453
    assert metadata["training_participant_count"] == 210
    assert metadata["early_stopping_used"] is False


def test_training_digest(metadata, development):

    assert metadata["training_matrix_digest"] == (
        matrix_digest(development["train"])
    )


def test_preprocessing_identity(
    metadata,
    preprocessing,
):

    assert metadata["preprocessing_parameters_digest"] == (
        preprocessing["parameters_digest"]
    )


def test_structure_digest(metadata, classifier):

    assert metadata["model_structure_digest"] == (
        model_structure_digest(classifier)
    )


def test_native_digest(metadata, classifier):

    assert metadata["native_model_digest"] == (
        native_model_digest(classifier)
    )


def test_validation_cannot_train(
    development,
    preprocessing,
):

    with pytest.raises(ValueError):

        train_xgboost(
            development["validation"],
            preprocessing,
        )


def test_relabelled_validation_rejected(
    development,
    preprocessing,
):

    data = deepcopy(development["validation"])

    data["partition"] = "train"

    with pytest.raises(ValueError):

        train_xgboost(data, preprocessing)


def test_invalid_training_membership(
    development,
    preprocessing,
):

    data = deepcopy(development["train"])

    data["observation_ids"][0] = (
        development["validation"]["observation_ids"][0]
    )

    with pytest.raises(ValueError):

        train_xgboost(data, preprocessing)


def test_invalid_feature_order(
    development,
    preprocessing,
):

    data = deepcopy(development["train"])

    data["feature_names"].reverse()

    with pytest.raises(ValueError):

        train_xgboost(data, preprocessing)


def test_wrong_preprocessing_digest(
    development,
    preprocessing,
):

    data = deepcopy(development["train"])

    data["parameters_digest"] = "INVALID"

    with pytest.raises(ValueError):

        train_xgboost(data, preprocessing)


def test_nonfinite_training(
    development,
    preprocessing,
):

    data = deepcopy(development["train"])

    data["X"][0, 0] = np.nan

    with pytest.raises(ValueError):

        train_xgboost(data, preprocessing)


@pytest.mark.parametrize(
    "partition",
    ["train", "validation"],
)
def test_probability_range(
    development,
    classifier,
    partition,
):

    values = predict_probability(
        development[partition]["X"],
        classifier,
    )

    assert np.isfinite(values).all()
    assert np.all(values >= 0)
    assert np.all(values <= 1)


@pytest.mark.parametrize(
    "partition",
    ["train", "validation"],
)
def test_margin_probability_equivalence(
    development,
    classifier,
    partition,
):

    X = development[partition]["X"]

    probabilities = predict_probability(
        X,
        classifier,
    )

    margins = predict_margin(
        X,
        classifier,
    )

    np.testing.assert_allclose(
        probabilities,
        expit(margins),
        rtol=1e-6,
        atol=1e-7,
    )


@pytest.mark.parametrize(
    "shape",
    [(2, 11), (2, 13), (0, 12), (12,)],
)
def test_invalid_prediction_dimensions(
    classifier,
    shape,
):

    with pytest.raises(ValueError):

        predict_probability(
            np.zeros(shape),
            classifier,
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_prediction(
    classifier,
    value,
):

    X = np.zeros((1, 12))

    X[0, 0] = value

    with pytest.raises(ValueError):

        predict_probability(X, classifier)


def test_gain_dimensions(metadata):

    gain = metadata["gain_importance"]

    assert len(gain["raw_values"]) == 12
    assert len(gain["normalized_values"]) == 12

    assert np.isfinite(
        gain["raw_values"]
    ).all()

    assert np.isclose(
        sum(gain["normalized_values"]),
        1.0,
    )


def test_modality_gain_summary(metadata):

    summary = build_importance_summary(
        metadata
    )

    assert len(summary["features"]) == 12

    totals = summary[
        "modality_normalized_gain"
    ]

    assert set(totals) == {
        "text",
        "image",
        "behavior",
    }

    assert np.isclose(
        sum(totals.values()),
        1.0,
    )

    assert summary["is_local_attribution"] is False


def test_metadata_mutation_rejected(metadata):

    invalid = deepcopy(metadata)

    invalid["boosting_rounds"] = 100

    with pytest.raises(ValueError):

        validate_model_metadata(invalid)


def test_rehashed_clinical_metadata_rejected(
    metadata,
):

    invalid = deepcopy(metadata)

    invalid["is_clinical_assessment"] = True

    invalid.pop("model_digest")

    invalid["model_digest"] = stable_digest(
        invalid
    )

    with pytest.raises(ValueError):

        validate_model_metadata(invalid)


def test_validation_metrics(
    development,
    metadata,
    classifier,
):

    metrics = evaluate_development_partition(
        development["validation"],
        metadata,
        classifier,
    )

    assert sum(
        metrics["confusion_matrix"].values()
    ) == 522

    for field in (
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "roc_auc",
        "average_precision",
        "brier_score",
    ):

        assert 0 <= metrics[field] <= 1

    assert metrics["log_loss"] >= 0


def test_test_evaluation_rejected(
    development,
    metadata,
    classifier,
):

    data = deepcopy(development["validation"])

    data["partition"] = "test"

    with pytest.raises(
        ValueError,
        match="reserved",
    ):

        evaluate_development_partition(
            data,
            metadata,
            classifier,
        )


def test_model_reconstruction(
    development,
    preprocessing,
    metadata,
):

    reconstructed, _ = train_xgboost(
        development["train"],
        preprocessing,
    )

    assert verify_model_reconstruction(
        metadata,
        reconstructed,
    ) == "PASS"


def test_probability_equivalence(
    development,
    classifier,
):

    results = verify_probability_equivalence(
        development,
        classifier,
        classifier,
    )

    assert results["train"]["status"] == "PASS"

    assert (
        results["validation"]["status"]
        == "PASS"
    )


def test_validation_isolation(
    development,
    preprocessing,
    metadata,
):

    result = verify_validation_isolation(
        development,
        preprocessing,
        metadata,
    )

    assert result["status"] == "PASS"
    assert result["validation_labels_modified"] == 522


def test_source_preservation(
    development,
    preprocessing,
):

    before = snapshot_model_sources()

    train_xgboost(
        development["train"],
        preprocessing,
    )

    assert snapshot_model_sources() == before


def test_artifact_inventory(persisted):

    assert {
        path.name
        for path in persisted.iterdir()
    } == {
        "model.ubj",
        "model_metadata.json",
        "model_manifest.json",
    }


def test_manifest_integrity(report):

    assert report["manifest_integrity"] == "PASS"


def test_artifact_preservation(report):

    assert report["artifact_preservation"] == "PASS"


def test_report_reconstruction(report):

    assert report["model_reconstruction"] == "PASS"


def test_report_digest(report):

    body = deepcopy(report)

    digest = body.pop("report_digest")

    assert stable_digest(body) == digest


def test_report_partitions(report):

    assert set(report["metrics"]) == {
        "train",
        "validation",
    }


def test_report_research_boundaries(report):

    boundaries = report[
        "verification_boundaries"
    ]

    assert boundaries["model_training_performed"] is True

    assert boundaries[
        "test_predictive_evaluation_performed"
    ] is False

    assert boundaries["actual_shap_generated"] is False
    assert boundaries["actual_lime_generated"] is False
    assert boundaries["early_stopping_used"] is False
    assert boundaries["clinical_assessment"] is False


def test_markdown_report(report):

    markdown = render_markdown(report)

    assert "Performance Metrics" in markdown
    assert "Global Gain Importance" in markdown
    assert "Modality-Level Global Gain" in markdown
    assert "Research Boundaries" in markdown


def test_existing_artifacts_not_overwritten(
    persisted,
):

    with pytest.raises(FileExistsError):

        write_model(persisted)


def test_corrupted_native_model_rejected(
    persisted,
    tmp_path,
):

    output = tmp_path / "corrupted"

    shutil.copytree(persisted, output)

    with (output / "model.ubj").open("ab") as handle:

        handle.write(b"CORRUPTED")

    with pytest.raises(
        ValueError,
        match="manifest",
    ):

        assess_xgboost(output)
