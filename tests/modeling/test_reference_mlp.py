import shutil
import sys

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
import reference_mlp as mlp

from validate_reference_mlp import (
    assess_mlp,
    load_verified_model,
    snapshot_artifacts,
    render_markdown,
    write_reports,
)


@pytest.fixture(scope="module")
def loaded():

    return mlp.load_development_data()


@pytest.fixture(scope="module")
def development(loaded):

    return loaded[0]


@pytest.fixture(scope="module")
def preprocessing(loaded):

    return loaded[1]


@pytest.fixture(scope="module")
def persisted(tmp_path_factory):

    output = (
        tmp_path_factory.mktemp("mlp_artifacts")
        / "model"
    )

    mlp.write_model(output)

    return output


@pytest.fixture(scope="module")
def fitted(
    persisted,
    development,
    preprocessing,
):

    return load_verified_model(
        persisted,
        development,
        preprocessing,
        mlp.snapshot_model_sources(),
    )


@pytest.fixture(scope="module")
def metadata(fitted):

    return fitted[0]


@pytest.fixture(scope="module")
def classifier(fitted):

    return fitted[1]


@pytest.fixture(scope="module")
def report(persisted):

    return assess_mlp(persisted)


def test_configuration_valid():

    assert mlp.validate_config(
        mlp.load_config()
    ) == []


def test_expected_configuration():

    assert (
        mlp.load_config()
        == mlp.expected_configuration()
    )


def test_constructor_compatibility():

    assert mlp.verify_constructor_compatibility(
        mlp.load_config()
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_id", "invalid"),
        ("dataset_id", "DS10"),
        ("target_id", "INVALID"),
        ("training_partition", "validation"),
        ("evaluation_partition", "test"),
        ("allow_test_evaluation", True),
        ("preprocessing_profile", "random_forest"),
        ("classification_threshold", 0.7),
        ("is_clinical_assessment", True),
        ("data_origin", "real"),
    ],
)
def test_invalid_configuration(field, value):

    config = mlp.load_config()

    config[field] = value

    assert mlp.validate_config(config)


@pytest.mark.parametrize(
    "field,value",
    [
        ("hidden_layer_sizes", [64, 32]),
        ("activation", "tanh"),
        ("solver", "sgd"),
        ("alpha", 0.0),
        ("max_iter", 1000),
        ("random_state", 7),
        ("early_stopping", True),
        ("warm_start", True),
        ("batch_size", 128),
    ],
)
def test_unapproved_hyperparameters(field, value):

    config = mlp.load_config()

    config["hyperparameters"][field] = value

    assert mlp.validate_config(config)


def test_development_partition_inventory(
    development,
):

    assert set(development) == {
        "train",
        "validation",
    }


@pytest.mark.parametrize(
    "partition,count,participants",
    [
        ("train", 2453, 210),
        ("validation", 522, 45),
    ],
)
def test_partition_dimensions(
    development,
    partition,
    count,
    participants,
):

    data = development[partition]

    assert data["X"].shape == (count, 12)

    assert data["y"].shape == (count,)

    assert (
        len(set(data["participant_ids"]))
        == participants
    )

    assert data["profile"] == "logistic_regression"


def test_participant_isolation(development):

    assert not (
        set(development["train"]["participant_ids"])
        & set(
            development["validation"]["participant_ids"]
        )
    )


def test_feature_order(metadata):

    assert (
        metadata["feature_names"]
        == rf.get_feature_order()
    )


def test_network_architecture(metadata):

    assert metadata["layer_sizes"] == [
        12, 32, 16, 1
    ]


def test_weight_shapes(classifier):

    assert [
        array.shape
        for array in classifier.coefs_
    ] == [
        (12, 32),
        (32, 16),
        (16, 1),
    ]


def test_bias_shapes(classifier):

    assert [
        array.shape
        for array in classifier.intercepts_
    ] == [
        (32,),
        (16,),
        (1,),
    ]


def test_trainable_parameter_count(classifier):

    count = sum(
        array.size
        for array in (
            classifier.coefs_
            + classifier.intercepts_
        )
    )

    assert count == 961


def test_class_order(classifier):

    assert classifier.classes_.tolist() == [0, 1]


def test_output_activation(classifier):

    assert classifier.out_activation_ == "logistic"


def test_classifier_valid(classifier):

    assert mlp.validate_classifier(
        classifier,
        mlp.load_config(),
    )


def test_model_metadata_valid(metadata):

    assert mlp.validate_model_metadata(metadata)


def test_training_iterations(metadata):

    assert (
        1 <= metadata["training_iterations"] <= 300
    )


def test_training_loss(metadata):

    curve = np.asarray(
        metadata["training_loss_curve"]
    )

    assert len(curve) == metadata[
        "training_iterations"
    ]

    assert np.isfinite(curve).all()

    assert (curve >= 0).all()


@pytest.mark.parametrize(
    "iterations,messages,expected",
    [
        (288, [], "STOPPED_BEFORE_LIMIT"),
        (300, [], "ITERATION_LIMIT_REACHED"),
        (
            300,
            ["maximum iterations"],
            "ITERATION_LIMIT_REACHED",
        ),
        (
            100,
            ["test warning"],
            "CONVERGENCE_WARNING",
        ),
    ],
)
def test_training_stop_status(
    iterations,
    messages,
    expected,
):

    assert mlp.training_stop_status(
        iterations,
        messages,
    ) == expected


def test_training_metadata(metadata):

    assert metadata["training_partition"] == "train"

    assert metadata[
        "training_observation_count"
    ] == 2453

    assert metadata[
        "training_participant_count"
    ] == 210


def test_research_metadata(metadata):

    assert metadata["is_trained_model"] is True

    assert metadata["data_origin"] == "synthetic"

    assert metadata[
        "is_clinical_assessment"
    ] is False

    assert metadata[
        "calibration_status"
    ] == "not_evaluated"


def test_training_matrix_digest(
    metadata,
    development,
):

    assert metadata[
        "training_matrix_digest"
    ] == mlp.matrix_digest(development["train"])


def test_preprocessing_identity(
    metadata,
    preprocessing,
):

    assert metadata[
        "preprocessing_parameters_digest"
    ] == preprocessing["parameters_digest"]


def test_validation_cannot_train(
    development,
    preprocessing,
):

    with pytest.raises(ValueError):

        mlp.train_mlp(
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

        mlp.train_mlp(data, preprocessing)


def test_reserved_partition_rejected(
    development,
    preprocessing,
):

    data = deepcopy(development["train"])

    data["partition"] = "test"

    with pytest.raises(ValueError):

        mlp.train_mlp(data, preprocessing)


@pytest.mark.parametrize(
    "mutation",
    [
        "feature_order",
        "wrong_profile",
        "nan",
        "infinite",
        "wrong_participant",
        "wrong_observation",
        "all_missing",
        "invalid_mask",
        "invalid_shape",
    ],
)
def test_invalid_training_matrix(
    development,
    mutation,
):

    data = deepcopy(development["train"])

    if mutation == "feature_order":

        data["feature_names"].reverse()

    elif mutation == "wrong_profile":

        data["profile"] = "random_forest"

    elif mutation == "nan":

        data["X"][0, 0] = np.nan

    elif mutation == "infinite":

        data["X"][0, 0] = np.inf

    elif mutation == "wrong_participant":

        data["participant_ids"][0] = "INVALID"

    elif mutation == "wrong_observation":

        data["observation_ids"][0] = (
            development["validation"]["observation_ids"][0]
        )

    elif mutation == "all_missing":

        data["availability_mask"][0] = 0

    elif mutation == "invalid_mask":

        data["availability_mask"][0, 0] = 2

    elif mutation == "invalid_shape":

        data["X"] = data["X"][:, :11]

    with pytest.raises(ValueError):

        mlp.validate_development_matrix(
            data,
            "train",
        )


def test_wrong_preprocessing_digest(
    development,
    preprocessing,
):

    data = deepcopy(development["train"])

    data["parameters_digest"] = "INVALID"

    with pytest.raises(ValueError):

        mlp.train_mlp(data, preprocessing)


@pytest.mark.parametrize(
    "partition",
    ["train", "validation"],
)
def test_probability_range(
    development,
    metadata,
    partition,
):

    X = development[partition]["X"]

    probabilities = mlp.predict_probability(
        X,
        metadata,
    )

    assert probabilities.shape == (len(X),)

    assert np.isfinite(probabilities).all()

    assert (probabilities >= 0).all()

    assert (probabilities <= 1).all()


@pytest.mark.parametrize(
    "shape",
    [
        (12,),
        (5, 11),
        (5, 13),
        (0, 12),
        (2, 3, 4),
    ],
)
def test_invalid_prediction_dimensions(
    metadata,
    shape,
):

    X = np.zeros(shape)

    with pytest.raises(ValueError):

        mlp.predict_probability(
            X,
            metadata,
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_prediction_rejected(
    metadata,
    value,
):

    X = np.zeros((1, 12))

    X[0, 0] = value

    with pytest.raises(ValueError):

        mlp.predict_probability(X, metadata)


@pytest.mark.parametrize(
    "partition",
    ["train", "validation"],
)
def test_forward_pass_equivalence(
    development,
    metadata,
    classifier,
    partition,
):

    X = development[partition]["X"]

    np.testing.assert_allclose(
        mlp.predict_probability(X, metadata),
        mlp.classifier_probability(X, classifier),
        rtol=mlp.RTOL,
        atol=mlp.ATOL,
    )


def test_margin_transformation(
    development,
    metadata,
):

    X = development["validation"]["X"]

    np.testing.assert_allclose(
        expit(mlp.predict_margin(X, metadata)),
        mlp.predict_probability(X, metadata),
        rtol=mlp.RTOL,
        atol=mlp.ATOL,
    )


def test_network_digest(metadata):

    assert mlp.stable_digest(
        metadata["network_parameters"]
    ) == metadata[
        "network_parameters_digest"
    ]


def test_metadata_mutation_rejected(metadata):

    changed = deepcopy(metadata)

    changed["training_partition"] = "validation"

    with pytest.raises(ValueError):

        mlp.validate_model_metadata(changed)


@pytest.mark.parametrize(
    "field,value",
    [
        ("is_clinical_assessment", True),
        ("trainable_parameter_count", 960),
        ("training_partition", "validation"),
        ("output_activation", "relu"),
    ],
)
def test_rehashed_invalid_metadata(
    metadata,
    field,
    value,
):

    changed = deepcopy(metadata)

    changed[field] = value

    changed.pop("model_digest")

    changed["model_digest"] = mlp.stable_digest(
        changed
    )

    with pytest.raises(ValueError):

        mlp.validate_model_metadata(changed)


def test_invalid_network_dimensions(metadata):

    changed = deepcopy(
        metadata["network_parameters"]
    )

    changed["weights"][0].pop()

    with pytest.raises(ValueError):

        mlp.validate_network_parameters(changed)


def test_nonfinite_network_rejected(metadata):

    changed = deepcopy(
        metadata["network_parameters"]
    )

    changed["weights"][0][0][0] = float("nan")

    with pytest.raises(ValueError):

        mlp.validate_network_parameters(changed)


def test_test_evaluation_rejected(
    development,
    metadata,
    classifier,
):

    data = deepcopy(development["validation"])

    data["partition"] = "test"

    with pytest.raises(ValueError):

        mlp.evaluate_development_partition(
            data,
            metadata,
            classifier,
        )


@pytest.mark.parametrize(
    "partition,count",
    [
        ("train", 2453),
        ("validation", 522),
    ],
)
def test_development_metrics(
    report,
    partition,
    count,
):

    metrics = report["metrics"][partition]

    assert metrics["observation_count"] == count

    for key in (
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "roc_auc",
        "average_precision",
        "brier_score",
    ):

        assert 0 <= metrics[key] <= 1

    assert np.isfinite(metrics["log_loss"])

    assert metrics["log_loss"] >= 0

    assert sum(
        metrics["confusion_matrix"].values()
    ) == count


def test_reconstruction(report):

    reconstruction = report[
        "model_reconstruction"
    ]

    assert reconstruction["status"] == "PASS"

    assert reconstruction[
        "loss_history_equivalence"
    ] is True


def test_validation_isolation(report):

    isolation = report["validation_isolation"]

    assert isolation["status"] == "PASS"

    assert isolation[
        "validation_labels_modified"
    ] == 522

    assert isolation[
        "training_matrix_unchanged"
    ] is True


def test_probability_equivalence_report(report):

    assert report[
        "probability_equivalence"
    ]["status"] == "PASS"


def test_source_preservation(report):

    assert report["source_preservation"] == "PASS"


def test_artifact_preservation(report):

    assert report["artifact_preservation"] == "PASS"


def test_input_preservation(report):

    assert report["input_preservation"] == "PASS"


def test_artifact_inventory(persisted):

    assert {
        path.name
        for path in persisted.iterdir()
    } == set(mlp.ARTIFACT_FILES)

    assert len(snapshot_artifacts(persisted)) == 3


def test_manifest_integrity(report):

    assert report["manifest_integrity"] == "PASS"


def test_report_partition_inventory(report):

    assert set(report["metrics"]) == {
        "train",
        "validation",
    }


def test_report_integrity(report):

    body = dict(report)

    digest = body.pop("report_digest")

    assert mlp.stable_digest(body) == digest


def test_report_boundaries(report):

    boundaries = report[
        "verification_boundaries"
    ]

    assert boundaries[
        "model_training_performed"
    ] is True

    for key in (
        "test_predictive_evaluation_performed",
        "hyperparameter_tuning_performed",
        "actual_shap_generated",
        "actual_lime_generated",
        "integrated_gradients_generated",
        "clinical_assessment",
    ):

        assert boundaries[key] is False


def test_markdown_report(report):

    markdown = render_markdown(report)

    assert "961" in markdown

    assert "PASS_WITH_LIMITATIONS" in markdown

    assert "Validation" in markdown

    assert (
        "Test predictive evaluation not performed"
        in markdown
    )


def test_report_writing(report, tmp_path):

    json_path, markdown_path = write_reports(
        report,
        tmp_path,
    )

    assert json_path.is_file()

    assert markdown_path.is_file()

    assert mlp.read_json(json_path) == report


def test_existing_directory_not_overwritten(
    persisted,
):

    before = snapshot_artifacts(persisted)

    with pytest.raises(FileExistsError):

        mlp.write_model(persisted)

    assert snapshot_artifacts(persisted) == before


def test_corrupted_model_rejected(
    persisted,
    development,
    preprocessing,
    tmp_path,
):

    output = tmp_path / "corrupted_model"

    shutil.copytree(persisted, output)

    with (output / "model.joblib").open("ab") as handle:

        handle.write(b"CORRUPTED")

    with pytest.raises(
        ValueError,
        match="manifest",
    ):

        load_verified_model(
            output,
            development,
            preprocessing,
            mlp.snapshot_model_sources(),
        )


@pytest.mark.parametrize(
    "filename",
    mlp.ARTIFACT_FILES,
)
def test_empty_artifact_rejected(
    persisted,
    filename,
    tmp_path,
):

    output = tmp_path / "empty_artifact"

    shutil.copytree(persisted, output)

    (output / filename).write_bytes(b"")

    with pytest.raises(
        ValueError,
        match="empty artifact",
    ):

        snapshot_artifacts(output)


def test_corrupted_manifest_rejected(
    persisted,
    development,
    preprocessing,
    tmp_path,
):

    output = tmp_path / "corrupted_manifest"

    shutil.copytree(persisted, output)

    manifest_path = (
        output / "model_manifest.json"
    )

    manifest = mlp.read_json(manifest_path)

    manifest[
        "test_predictive_evaluation_performed"
    ] = True

    mlp.write_json(manifest_path, manifest)

    with pytest.raises(
        ValueError,
        match="Manifest digest mismatch",
    ):

        load_verified_model(
            output,
            development,
            preprocessing,
            mlp.snapshot_model_sources(),
        )


def test_failed_publication_no_partial_directory(
    tmp_path,
    monkeypatch,
):

    output = tmp_path / "failed_publication"

    def fail_dump(*args, **kwargs):

        Path(args[1]).write_bytes(b"")

        raise OSError("Simulated serialization failure")

    monkeypatch.setattr(
        mlp.joblib,
        "dump",
        fail_dump,
    )

    with pytest.raises(
        OSError,
        match="Simulated serialization failure",
    ):

        mlp.write_model(output)

    assert not output.exists()

    assert not list(
        tmp_path.glob(".reference_mlp_*")
    )