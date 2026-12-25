
from __future__ import annotations

import inspect
import json
import sys

from pathlib import Path

import joblib
import numpy as np
import sklearn

from sklearn.ensemble import RandomForestClassifier

import reference_features as rf
import reference_logistic as logistic

from reference_preprocessing import (
    ROOT_DIR,
    OUTPUT_DIR as PREPROCESSING_DIR,
    SPLIT_DIR,
    EXPECTED_COUNTS,
    load_verified_partitions,
    fit_from_partitions,
    transform_rows,
    validate_parameters,
    snapshot_sources,
    stable_digest,
    canonical_json,
    file_digest,
    read_json,
    read_jsonl,
    write_json,
    require,
)


CONFIG_PATH = (
    ROOT_DIR
    / "configs/modeling/reference_random_forest_config.json"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "artifacts/modeling/reference_random_forest"
)

CONFIG_VERSION = "reference-random-forest-v1.0.0"
MODEL_ID = "c4-reference-random-forest"
MODEL_VERSION = "1.0.0"
PROFILE = "random_forest"

DEVELOPMENT_PARTITIONS = ("train", "validation")


def load_config(path=CONFIG_PATH):

    with Path(path).open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def expected_configuration():

    config = logistic.expected_configuration()

    config.update({
        "config_version": CONFIG_VERSION,
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "model_family": "tree",
        "algorithm": PROFILE,
        "preprocessing_profile": PROFILE,
        "hyperparameters": {
            "n_estimators": 200,
            "criterion": "gini",
            "max_depth": 8,
            "min_samples_split": 10,
            "min_samples_leaf": 5,
            "max_features": "sqrt",
            "bootstrap": True,
            "random_state": 42,
            "n_jobs": 1,
            "class_weight": None,
        },
    })

    return config


def validate_config(config):

    try:

        if canonical_json(config) != canonical_json(
            expected_configuration()
        ):
            return ["Unexpected Random Forest configuration."]

    except (TypeError, ValueError):

        return ["Invalid Random Forest configuration."]

    return []


def require_valid_config(config):

    errors = validate_config(config)

    if errors:
        raise ValueError("; ".join(errors))


def verify_constructor_compatibility(config):

    require_valid_config(config)

    supported = set(
        inspect.signature(
            RandomForestClassifier
        ).parameters
    )

    unsupported = (
        set(config["hyperparameters"]) - supported
    )

    require(
        not unsupported,
        f"Unsupported Random Forest parameters: "
        f"{sorted(unsupported)}",
    )


def snapshot_model_sources():

    return {
        "dataset_sources": snapshot_sources(),
        "preprocessing_artifacts": {
            name: file_digest(
                PREPROCESSING_DIR / name
            )
            for name in (
                "preprocessing_parameters.json",
                "preprocessing_manifest.json",
            )
        },
        "model_configuration": file_digest(CONFIG_PATH),
    }


def load_development_data():

    before = snapshot_model_sources()

    preprocessing = (
        logistic.load_preprocessing_parameters()
    )

    partitions, _ = load_verified_partitions()

    reconstructed = fit_from_partitions(partitions)

    require(
        reconstructed == preprocessing,
        "Preprocessing reconstruction mismatch.",
    )

    development = {}

    for partition in DEVELOPMENT_PARTITIONS:

        transformed = transform_rows(
            partitions[partition],
            preprocessing,
            PROFILE,
        )

        transformed["partition"] = partition

        development[partition] = transformed

    require(
        before == snapshot_model_sources(),
        "Source files changed during loading.",
    )

    return development, preprocessing


def validate_development_matrix(
    data,
    expected_partition,
):

    require(
        expected_partition in DEVELOPMENT_PARTITIONS,
        "Test predictive evaluation is reserved.",
    )

    require(
        data["partition"] == expected_partition,
        "Unexpected development partition.",
    )

    require(
        data["profile"] == PROFILE,
        "Incorrect preprocessing profile.",
    )

    require(
        data["feature_names"] == rf.get_feature_order(),
        "Feature order mismatch.",
    )

    X = data["X"]
    y = data["y"]

    count = EXPECTED_COUNTS[expected_partition]

    require(
        isinstance(X, np.ndarray)
        and X.shape == (count, 12)
        and np.isfinite(X).all(),
        "Invalid feature matrix.",
    )

    require(
        isinstance(y, np.ndarray)
        and y.shape == (count,)
        and np.issubdtype(y.dtype, np.integer)
        and set(y.tolist()) == {0, 1},
        "Invalid binary targets.",
    )

    ids = data["observation_ids"]
    participants = data["participant_ids"]

    require(
        len(ids) == count
        and len(set(ids)) == count
        and len(participants) == count,
        "Invalid observation metadata.",
    )

    assignments = {
        row["observation_id"]: row
        for row in read_jsonl(
            SPLIT_DIR / "observation_assignments.jsonl"
        )
        if row["partition"] == expected_partition
        and row["supervised_eligible"]
    }

    require(
        set(ids) == set(assignments),
        "Development observation membership mismatch.",
    )

    for observation_id, participant_id in zip(
        ids,
        participants,
        strict=True,
    ):

        require(
            assignments[observation_id]["participant_id"]
            == participant_id,
            "Development participant mismatch.",
        )

    masks = data["availability_mask"]

    require(
        isinstance(masks, np.ndarray)
        and masks.shape == (count, 12)
        and np.isin(masks, [0, 1]).all()
        and np.all(masks.sum(axis=1) > 0),
        "Invalid availability masks.",
    )


def matrix_digest(data):

    return stable_digest({
        "base_matrix_digest": logistic.matrix_digest(data),
        "profile": data["profile"],
        "availability_mask": (
            data["availability_mask"].tolist()
        ),
        "languages": data["languages"],
    })


def validate_classifier(classifier, config):

    require(
        isinstance(classifier, RandomForestClassifier),
        "Unexpected classifier type.",
    )

    actual = classifier.get_params(deep=False)

    for name, value in config["hyperparameters"].items():

        require(
            actual[name] == value,
            f"Unexpected classifier parameter: {name}",
        )

    require(
        classifier.classes_.tolist() == [0, 1],
        "Unexpected class ordering.",
    )

    require(
        classifier.n_features_in_ == 12,
        "Unexpected model feature count.",
    )

    require(
        len(classifier.estimators_)
        == config["hyperparameters"]["n_estimators"],
        "Unexpected tree count.",
    )

    for estimator in classifier.estimators_:

        require(
            estimator.tree_.max_depth
            <= config["hyperparameters"]["max_depth"],
            "Tree depth exceeds configuration.",
        )

    importance = classifier.feature_importances_

    require(
        importance.shape == (12,)
        and np.isfinite(importance).all()
        and np.all(importance >= 0),
        "Invalid impurity importance values.",
    )

    require(
        np.isclose(importance.sum(), 1.0)
        or np.isclose(importance.sum(), 0.0),
        "Invalid importance normalization.",
    )


def forest_structure_digest(classifier):

    trees = []

    for estimator in classifier.estimators_:

        tree = estimator.tree_

        trees.append({
            "children_left": tree.children_left.tolist(),
            "children_right": tree.children_right.tolist(),
            "feature": tree.feature.tolist(),
            "threshold": tree.threshold.tolist(),
            "value": tree.value.tolist(),
            "impurity": tree.impurity.tolist(),
            "n_node_samples": (
                tree.n_node_samples.tolist()
            ),
            "weighted_n_node_samples": (
                tree.weighted_n_node_samples.tolist()
            ),
            "missing_go_to_left": (
                tree.missing_go_to_left.tolist()
            ),
        })

    return stable_digest(trees)


def build_model_metadata(
    classifier,
    training_data,
    preprocessing,
    config,
):

    metadata = {
        "configuration": config,
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "model_family": "tree",
        "algorithm": PROFILE,
        "feature_names": list(
            training_data["feature_names"]
        ),
        "feature_count": 12,
        "classes": [0, 1],
        "positive_class": 1,
        "tree_count": len(classifier.estimators_),
        "tree_depths": [
            int(tree.tree_.max_depth)
            for tree in classifier.estimators_
        ],
        "tree_node_counts": [
            int(tree.tree_.node_count)
            for tree in classifier.estimators_
        ],
        "impurity_feature_importances": (
            classifier.feature_importances_.tolist()
        ),
        "importance_method": "mean_decrease_in_impurity",
        "forest_structure_digest": (
            forest_structure_digest(classifier)
        ),
        "training_partition": "train",
        "training_observation_count": len(
            training_data["y"]
        ),
        "training_participant_count": len(
            set(training_data["participant_ids"])
        ),
        "training_matrix_digest": matrix_digest(
            training_data
        ),
        "preprocessing_parameters_digest": (
            preprocessing["parameters_digest"]
        ),
        "classification_threshold": 0.5,
        "score_semantics": "probability",
        "calibration_status": "not_evaluated",
        "prediction_origin": "reference_model",
        "is_trained_model": True,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
        "library_versions": {
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }

    metadata["model_digest"] = stable_digest(metadata)

    return metadata


def validate_model_metadata(metadata):

    body = dict(metadata)

    digest = body.pop("model_digest", None)

    require(
        stable_digest(body) == digest,
        "Model metadata digest mismatch.",
    )

    require_valid_config(metadata["configuration"])

    expected = {
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "model_family": "tree",
        "algorithm": PROFILE,
        "feature_names": rf.get_feature_order(),
        "feature_count": 12,
        "classes": [0, 1],
        "positive_class": 1,
        "tree_count": 200,
        "training_partition": "train",
        "training_observation_count": 2453,
        "training_participant_count": 210,
        "classification_threshold": 0.5,
        "score_semantics": "probability",
        "calibration_status": "not_evaluated",
        "prediction_origin": "reference_model",
        "is_trained_model": True,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
        "importance_method": "mean_decrease_in_impurity",
    }

    for field, value in expected.items():

        require(
            canonical_json(metadata[field])
            == canonical_json(value),
            f"Unexpected model metadata: {field}",
        )

    require(
        len(metadata["tree_depths"]) == 200
        and all(
            type(depth) is int and 0 <= depth <= 8
            for depth in metadata["tree_depths"]
        ),
        "Invalid tree depth metadata.",
    )

    require(
        len(metadata["tree_node_counts"]) == 200
        and all(
            type(count) is int and count > 0
            for count in metadata["tree_node_counts"]
        ),
        "Invalid tree node metadata.",
    )

    importance = np.asarray(
        metadata["impurity_feature_importances"],
        dtype=np.float64,
    )

    require(
        importance.shape == (12,)
        and np.isfinite(importance).all()
        and np.all(importance >= 0),
        "Invalid importance metadata.",
    )

    require(
        np.isclose(importance.sum(), 1.0)
        or np.isclose(importance.sum(), 0.0),
        "Invalid importance normalization.",
    )


def train_random_forest(
    training_data,
    preprocessing,
    config=None,
):

    if config is None:
        config = load_config()

    require_valid_config(config)

    verify_constructor_compatibility(config)

    validate_parameters(preprocessing)

    validate_development_matrix(
        training_data,
        "train",
    )

    require(
        training_data["parameters_digest"]
        == preprocessing["parameters_digest"],
        "Training preprocessing identity mismatch.",
    )

    before = matrix_digest(training_data)

    classifier = RandomForestClassifier(
        **config["hyperparameters"]
    )

    classifier.fit(
        training_data["X"],
        training_data["y"],
    )

    require(
        matrix_digest(training_data) == before,
        "Training data mutated during fitting.",
    )

    validate_classifier(classifier, config)

    metadata = build_model_metadata(
        classifier,
        training_data,
        preprocessing,
        config,
    )

    validate_model_metadata(metadata)

    return metadata, classifier


def predict_probability(X, classifier):

    X = np.asarray(X, dtype=np.float64)

    require(
        X.ndim == 2
        and X.shape[1] == 12
        and X.shape[0] > 0
        and np.isfinite(X).all(),
        "Invalid prediction matrix.",
    )

    require(
        classifier.classes_.tolist() == [0, 1],
        "Unexpected classifier class ordering.",
    )

    probabilities = classifier.predict_proba(X)

    require(
        probabilities.shape == (len(X), 2)
        and np.isfinite(probabilities).all()
        and np.all(probabilities >= 0)
        and np.all(probabilities <= 1),
        "Invalid probability output.",
    )

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(len(X)),
        rtol=1e-10,
        atol=1e-12,
    )

    return probabilities[:, 1]


def evaluate_development_partition(
    data,
    metadata,
    classifier,
):

    partition = data["partition"]

    require(
        partition in DEVELOPMENT_PARTITIONS,
        "Test predictive evaluation is reserved.",
    )

    validate_development_matrix(data, partition)

    validate_model_metadata(metadata)

    require(
        data["parameters_digest"]
        == metadata["preprocessing_parameters_digest"],
        "Evaluation preprocessing mismatch.",
    )

    require(
        forest_structure_digest(classifier)
        == metadata["forest_structure_digest"],
        "Classifier structure mismatch.",
    )

    probabilities = predict_probability(
        data["X"],
        classifier,
    )

    return logistic.calculate_metrics(
        data["y"],
        probabilities,
        metadata["classification_threshold"],
    )


def build_manifest(
    output_dir,
    config,
    metadata,
    development,
    preprocessing,
    source_digests,
):

    manifest = {
        "dataset_id": "DS11",
        "dataset_version": "1.0.0",
        "split_version": "1.0.0",
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "configuration_digest": stable_digest(config),
        "source_digests": source_digests,
        "model_digest": metadata["model_digest"],
        "artifact_file_digests": {
            name: file_digest(output_dir / name)
            for name in (
                "model.joblib",
                "model_metadata.json",
            )
        },
        "preprocessing_parameters_digest": (
            preprocessing["parameters_digest"]
        ),
        "training_matrix_digest": matrix_digest(
            development["train"]
        ),
        "validation_matrix_digest": matrix_digest(
            development["validation"]
        ),
        "training_partition": "train",
        "evaluation_partition": "validation",
        "training_observation_count": 2453,
        "validation_observation_count": 522,
        "test_predictive_evaluation_performed": False,
        "model_training_performed": True,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
    }

    manifest["manifest_digest"] = stable_digest(manifest)

    return manifest


def write_model(output_dir=OUTPUT_DIR):

    output_dir = Path(output_dir)

    if output_dir.exists():

        raise FileExistsError(
            f"Model directory already exists: {output_dir}"
        )

    config = load_config()

    before = snapshot_model_sources()

    development, preprocessing = load_development_data()

    metadata, classifier = train_random_forest(
        development["train"],
        preprocessing,
        config,
    )

    require(
        before == snapshot_model_sources(),
        "Source files changed during training.",
    )

    output_dir.mkdir(parents=True, exist_ok=False)

    model_path = output_dir / "model.joblib"

    joblib.dump(
        classifier,
        model_path,
        compress=3,
    )

    write_json(
        output_dir / "model_metadata.json",
        metadata,
    )

    # Only reload the trusted model generated above.
    reloaded = joblib.load(model_path)

    validate_classifier(reloaded, config)

    require(
        forest_structure_digest(reloaded)
        == metadata["forest_structure_digest"],
        "Persisted model structure mismatch.",
    )

    for partition in DEVELOPMENT_PARTITIONS:

        X = development[partition]["X"]

        np.testing.assert_allclose(
            predict_probability(X, classifier),
            predict_probability(X, reloaded),
            rtol=1e-10,
            atol=1e-12,
        )

    require(
        before == snapshot_model_sources(),
        "Source files changed during persistence.",
    )

    manifest = build_manifest(
        output_dir,
        config,
        metadata,
        development,
        preprocessing,
        before,
    )

    write_json(
        output_dir / "model_manifest.json",
        manifest,
    )

    return manifest


def main():

    print("=" * 65)
    print("C4 - RANDOM FOREST REFERENCE MODEL")
    print("=" * 65)

    try:

        manifest = write_model()

        print("Model training: PASSED")
        print("Training observations:", 2453)
        print("Training partition: train")
        print("Decision trees: 200")
        print("Numerical features: 12")
        print("Preprocessing profile: random_forest")
        print("Test predictive evaluation: false")
        print("Clinical assessment: false")
        print("Model digest:", manifest["model_digest"])
        print("Output:", OUTPUT_DIR)

        return 0

    except Exception as error:

        print(
            f"MODEL TRAINING FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())
