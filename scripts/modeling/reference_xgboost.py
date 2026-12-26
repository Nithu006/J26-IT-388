
from __future__ import annotations

import json
import sys

from pathlib import Path

import numpy as np
import sklearn
import xgboost as xgb

import reference_features as rf
import reference_logistic as logistic
import reference_random_forest as forest

from reference_preprocessing import (
    ROOT_DIR,
    validate_parameters,
    stable_digest,
    canonical_json,
    file_digest,
    write_json,
    require,
)


CONFIG_PATH = (
    ROOT_DIR
    / "configs/modeling/reference_xgboost_config.json"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "artifacts/modeling/reference_xgboost"
)

MODEL_ID = "c4-reference-xgboost"
MODEL_VERSION = "1.0.0"
CONFIG_VERSION = "reference-xgboost-v1.0.0"

DEVELOPMENT_PARTITIONS = ("train", "validation")

ARTIFACT_FILES = (
    "model.ubj",
    "model_metadata.json",
)


def load_config(path=CONFIG_PATH):

    with Path(path).open(
        encoding="utf-8-sig"
    ) as handle:

        return json.load(handle)


def expected_configuration():

    config = forest.expected_configuration()

    config.update({
        "config_version": CONFIG_VERSION,
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "model_family": "tree",
        "algorithm": "xgboost",
        "hyperparameters": {
            "objective": "binary:logistic",
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 4,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "gamma": 0.1,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "tree_method": "hist",
            "eval_metric": "logloss",
            "random_state": 42,
            "n_jobs": 1,
        },
    })

    return config


def validate_config(config):

    try:

        if canonical_json(config) != canonical_json(
            expected_configuration()
        ):

            return [
                "Unexpected XGBoost configuration."
            ]

    except (TypeError, ValueError):

        return ["Invalid XGBoost configuration."]

    return []


def require_valid_config(config):

    errors = validate_config(config)

    require(
        not errors,
        "; ".join(errors),
    )


def runtime_versions():

    return {
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgb.__version__,
    }


def snapshot_model_sources():

    return {
        "existing_modeling_sources": (
            forest.snapshot_model_sources()
        ),
        "xgboost_configuration": file_digest(
            CONFIG_PATH
        ),
    }


def load_development_data():

    before = snapshot_model_sources()

    development, preprocessing = (
        forest.load_development_data()
    )

    require(
        set(development)
        == set(DEVELOPMENT_PARTITIONS),
        "Unexpected development partitions.",
    )

    for partition in DEVELOPMENT_PARTITIONS:

        forest.validate_development_matrix(
            development[partition],
            partition,
        )

    require(
        before == snapshot_model_sources(),
        "Source files changed during loading.",
    )

    return development, preprocessing


def matrix_digest(data):

    return forest.matrix_digest(data)


def model_structure_digest(classifier):

    booster = classifier.get_booster()

    trees = booster.get_dump(
        dump_format="json",
        with_stats=True,
    )

    return stable_digest({
        "trees": [
            json.loads(tree)
            for tree in trees
        ],
        "feature_count": booster.num_features(),
        "boosting_rounds": (
            booster.num_boosted_rounds()
        ),
    })


def native_model_digest(classifier):

    booster = classifier.get_booster()

    return stable_digest({
        "native_model": bytes(
            booster.save_raw(raw_format="ubj")
        ).hex(),
    })


def validate_classifier(classifier):

    require(
        isinstance(
            classifier,
            xgb.XGBClassifier,
        ),
        "Unexpected classifier type.",
    )

    require(
        classifier.classes_.tolist() == [0, 1],
        "Unexpected class ordering.",
    )

    booster = classifier.get_booster()

    require(
        booster.num_features() == 12,
        "Unexpected feature count.",
    )

    require(
        booster.num_boosted_rounds() == 200,
        "Unexpected boosting round count.",
    )

    require(
        len(booster.get_dump()) == 200,
        "Unexpected tree count.",
    )

    booster_config = json.loads(
        booster.save_config()
    )

    objective = booster_config[
        "learner"
    ]["objective"]["name"]

    require(
        objective == "binary:logistic",
        "Unexpected model objective.",
    )


def extract_gain_importance(classifier):

    booster = classifier.get_booster()

    gain = booster.get_score(
        importance_type="gain"
    )

    expected_keys = {
        f"f{index}"
        for index in range(12)
    }

    require(
        set(gain).issubset(expected_keys),
        "Unexpected feature importance keys.",
    )

    raw_values = np.asarray([
        gain.get(f"f{index}", 0.0)
        for index in range(12)
    ], dtype=np.float64)

    require(
        np.isfinite(raw_values).all()
        and np.all(raw_values >= 0),
        "Invalid gain importance.",
    )

    total = raw_values.sum()

    normalized = (
        raw_values / total
        if total > 0
        else np.zeros(12)
    )

    return {
        "method": "average_split_gain",
        "raw_values": raw_values.tolist(),
        "normalized_values": normalized.tolist(),
    }


def predict_probability(X, classifier):

    X = np.asarray(X, dtype=np.float64)

    require(
        X.ndim == 2
        and X.shape[0] > 0
        and X.shape[1] == 12
        and np.isfinite(X).all(),
        "Invalid prediction matrix.",
    )

    require(
        classifier.classes_.tolist() == [0, 1],
        "Unexpected class ordering.",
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
        rtol=1e-6,
        atol=1e-7,
    )

    return probabilities[:, 1].astype(
        np.float64
    )


def predict_margin(X, classifier):

    X = np.asarray(X, dtype=np.float64)

    require(
        X.ndim == 2
        and X.shape[0] > 0
        and X.shape[1] == 12
        and np.isfinite(X).all(),
        "Invalid margin input matrix.",
    )

    margins = np.asarray(
        classifier.predict(
            X,
            output_margin=True,
        ),
        dtype=np.float64,
    )

    require(
        margins.shape == (len(X),)
        and np.isfinite(margins).all(),
        "Invalid prediction margins.",
    )

    return margins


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
        "algorithm": "xgboost",
        "feature_names": list(
            training_data["feature_names"]
        ),
        "feature_count": 12,
        "classes": [0, 1],
        "positive_class": 1,
        "boosting_rounds": 200,
        "tree_count": 200,
        "model_structure_digest": (
            model_structure_digest(classifier)
        ),
        "native_model_digest": (
            native_model_digest(classifier)
        ),
        "gain_importance": (
            extract_gain_importance(classifier)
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
        "raw_output_semantics": "log_odds_margin",
        "calibration_status": "not_evaluated",
        "early_stopping_used": False,
        "prediction_origin": "reference_model",
        "is_trained_model": True,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
        "library_versions": runtime_versions(),
    }

    metadata["model_digest"] = stable_digest(
        metadata
    )

    return metadata


def validate_model_metadata(metadata):

    body = dict(metadata)

    digest = body.pop("model_digest", None)

    require(
        stable_digest(body) == digest,
        "Model metadata digest mismatch.",
    )

    require_valid_config(
        metadata["configuration"]
    )

    expected = {
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "model_family": "tree",
        "algorithm": "xgboost",
        "feature_names": rf.get_feature_order(),
        "feature_count": 12,
        "classes": [0, 1],
        "positive_class": 1,
        "boosting_rounds": 200,
        "tree_count": 200,
        "training_partition": "train",
        "training_observation_count": 2453,
        "training_participant_count": 210,
        "classification_threshold": 0.5,
        "score_semantics": "probability",
        "raw_output_semantics": "log_odds_margin",
        "calibration_status": "not_evaluated",
        "early_stopping_used": False,
        "prediction_origin": "reference_model",
        "is_trained_model": True,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
    }

    for field, value in expected.items():

        require(
            canonical_json(metadata[field])
            == canonical_json(value),
            f"Unexpected model metadata: {field}",
        )

    gain = metadata["gain_importance"]

    require(
        gain["method"] == "average_split_gain",
        "Unexpected importance method.",
    )

    raw = np.asarray(
        gain["raw_values"],
        dtype=np.float64,
    )

    normalized = np.asarray(
        gain["normalized_values"],
        dtype=np.float64,
    )

    require(
        raw.shape == (12,)
        and normalized.shape == (12,)
        and np.isfinite(raw).all()
        and np.isfinite(normalized).all()
        and np.all(raw >= 0)
        and np.all(normalized >= 0),
        "Invalid gain metadata.",
    )

    expected_normalized = (
        raw / raw.sum()
        if raw.sum() > 0
        else np.zeros(12)
    )

    np.testing.assert_allclose(
        normalized,
        expected_normalized,
        rtol=1e-10,
        atol=1e-12,
    )


def train_xgboost(
    training_data,
    preprocessing,
    config=None,
):

    if config is None:

        config = load_config()

    require_valid_config(config)

    validate_parameters(preprocessing)

    forest.validate_development_matrix(
        training_data,
        "train",
    )

    require(
        training_data["parameters_digest"]
        == preprocessing["parameters_digest"],
        "Training preprocessing identity mismatch.",
    )

    before = matrix_digest(training_data)

    classifier = xgb.XGBClassifier(
        **config["hyperparameters"]
    )

    # No validation data or eval_set is supplied.
    classifier.fit(
        training_data["X"],
        training_data["y"],
    )

    require(
        matrix_digest(training_data) == before,
        "Training data mutated during fitting.",
    )

    validate_classifier(classifier)

    metadata = build_model_metadata(
        classifier,
        training_data,
        preprocessing,
        config,
    )

    validate_model_metadata(metadata)

    return metadata, classifier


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

    forest.validate_development_matrix(
        data,
        partition,
    )

    validate_model_metadata(metadata)

    require(
        data["parameters_digest"]
        == metadata["preprocessing_parameters_digest"],
        "Evaluation preprocessing mismatch.",
    )

    require(
        model_structure_digest(classifier)
        == metadata["model_structure_digest"],
        "Model structure mismatch.",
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

    output_dir = Path(output_dir)

    manifest = {
        "dataset_id": "DS11",
        "dataset_version": "1.0.0",
        "split_version": "1.0.0",
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "configuration_digest": stable_digest(
            config
        ),
        "source_digests": source_digests,
        "model_digest": metadata["model_digest"],
        "artifact_file_digests": {
            name: file_digest(output_dir / name)
            for name in ARTIFACT_FILES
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

    manifest["manifest_digest"] = stable_digest(
        manifest
    )

    return manifest


def write_model(output_dir=OUTPUT_DIR):

    output_dir = Path(output_dir)

    if output_dir.exists():

        raise FileExistsError(
            f"Model directory already exists: "
            f"{output_dir}"
        )

    config = load_config()

    before = snapshot_model_sources()

    development, preprocessing = (
        load_development_data()
    )

    metadata, classifier = train_xgboost(
        development["train"],
        preprocessing,
        config,
    )

    require(
        before == snapshot_model_sources(),
        "Source files changed during training.",
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    model_path = output_dir / "model.ubj"

    classifier.save_model(model_path)

    write_json(
        output_dir / "model_metadata.json",
        metadata,
    )

    restored = xgb.XGBClassifier(n_jobs=1)

    restored.load_model(model_path)

    validate_classifier(restored)

    require(
        model_structure_digest(restored)
        == metadata["model_structure_digest"],
        "Persisted model structure mismatch.",
    )

    require(
        native_model_digest(restored)
        == metadata["native_model_digest"],
        "Persisted native model mismatch.",
    )

    for partition in DEVELOPMENT_PARTITIONS:

        X = development[partition]["X"]

        np.testing.assert_allclose(
            predict_probability(X, classifier),
            predict_probability(X, restored),
            rtol=1e-6,
            atol=1e-7,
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
    print("C4 - XGBOOST REFERENCE MODEL")
    print("=" * 65)

    try:

        manifest = write_model()

        print("Model training: PASSED")
        print("Training observations: 2453")
        print("Training partition: train")
        print("Boosting rounds: 200")
        print("Feature count: 12")
        print("Early stopping: false")
        print("Native serialization: PASSED")
        print("Reloaded equivalence: PASSED")
        print("Test predictive evaluation: false")
        print("Clinical assessment: false")

        print(
            "Model digest:",
            manifest["model_digest"],
        )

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
