
from __future__ import annotations

import json
import sys
import warnings

from pathlib import Path

import numpy as np
import sklearn

from scipy.special import expit

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    confusion_matrix,
)

import reference_features as rf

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
    / "configs/modeling/reference_logistic_config.json"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "artifacts/modeling/reference_logistic"
)

CONFIG_VERSION = "reference-logistic-v1.0.0"

MODEL_ID = "c4-reference-logistic"

MODEL_VERSION = "1.0.0"

PROFILE = "logistic_regression"

DEVELOPMENT_PARTITIONS = (
    "train",
    "validation",
)


def load_config(path=CONFIG_PATH):

    with Path(path).open(
        encoding="utf-8-sig"
    ) as handle:

        return json.load(handle)


def expected_configuration():

    return {
        "config_version": CONFIG_VERSION,
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "model_family": "linear",
        "algorithm": "logistic_regression",
        "dataset_id": "DS11",
        "dataset_version": "1.0.0",
        "split_version": "1.0.0",
        "feature_schema_id": "c4-reference-features",
        "feature_schema_version": "1.0.0",
        "target_schema_id": "c4-reference-targets",
        "target_schema_version": "1.0.0",
        "target_id": "REF-TARGET001",
        "preprocessing_id": "c4-reference-preprocessor",
        "preprocessing_version": "1.0.0",
        "preprocessing_profile": PROFILE,
        "training_partition": "train",
        "evaluation_partition": "validation",
        "allow_test_evaluation": False,
        "hyperparameters": {
            "solver": "lbfgs",
            "alpha": 1.0,
            "l1_ratio": 0.0,
            "max_iter": 1000,
            "tol": 0.0001,
            "random_state": 42,
            "class_weight": None,
            "fit_intercept": True,
        },
        "classification_threshold": 0.5,
        "positive_class": 1,
        "score_semantics": "probability",
        "calibration_status": "not_evaluated",
        "prediction_origin": "reference_model",
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
    }


def validate_config(config):

    try:

        if canonical_json(config) != canonical_json(
            expected_configuration()
        ):

            return [
                "Unexpected logistic configuration."
            ]

    except (TypeError, ValueError):

        return ["Invalid logistic configuration."]

    return []


def require_valid_config(config):

    errors = validate_config(config)

    if errors:

        raise ValueError("; ".join(errors))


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
        "model_configuration": file_digest(
            CONFIG_PATH
        ),
    }


def load_preprocessing_parameters():

    parameters_path = (
        PREPROCESSING_DIR
        / "preprocessing_parameters.json"
    )

    parameters = read_json(parameters_path)

    manifest = read_json(
        PREPROCESSING_DIR
        / "preprocessing_manifest.json"
    )

    body = dict(manifest)

    digest = body.pop("manifest_digest", None)

    require(
        stable_digest(body) == digest,
        "Invalid preprocessing manifest.",
    )

    validate_parameters(parameters)

    require(
        manifest["parameters_file_digest"]
        == file_digest(parameters_path),
        "Preprocessing file digest mismatch.",
    )

    require(
        manifest["parameters_digest"]
        == parameters["parameters_digest"],
        "Preprocessing identity mismatch.",
    )

    require(
        manifest["source_digests"]
        == snapshot_sources(),
        "Preprocessing source mismatch.",
    )

    require(
        manifest["fit_partition"] == "train"
        and manifest["preprocessing_fitted"] is True
        and manifest["model_training_performed"] is False,
        "Invalid preprocessing metadata.",
    )

    return parameters


def load_development_data():

    before = snapshot_model_sources()

    parameters = load_preprocessing_parameters()

    partitions, _ = load_verified_partitions()

    reconstructed = fit_from_partitions(
        partitions
    )

    require(
        reconstructed == parameters,
        "Preprocessing reconstruction mismatch.",
    )

    development = {}

    for partition in DEVELOPMENT_PARTITIONS:

        transformed = transform_rows(
            partitions[partition],
            parameters,
            PROFILE,
        )

        transformed["partition"] = partition

        development[partition] = transformed

    require(
        before == snapshot_model_sources(),
        "Model source files changed during loading.",
    )

    return development, parameters


def validate_development_matrix(
    data,
    expected_partition,
):

    require(
        expected_partition
        in DEVELOPMENT_PARTITIONS,
        "Unsupported development partition.",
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
        data["feature_names"]
        == rf.get_feature_order(),
        "Feature order mismatch.",
    )

    X = data["X"]

    y = data["y"]

    expected_count = EXPECTED_COUNTS[
        expected_partition
    ]

    require(
        isinstance(X, np.ndarray)
        and X.shape == (expected_count, 12),
        "Invalid feature matrix dimensions.",
    )

    require(
        np.isfinite(X).all(),
        "Nonfinite feature matrix.",
    )

    require(
        isinstance(y, np.ndarray)
        and y.shape == (expected_count,),
        "Invalid target dimensions.",
    )

    require(
        np.issubdtype(y.dtype, np.integer)
        and set(y.tolist()) == {0, 1},
        "Invalid binary target values.",
    )

    ids = data["observation_ids"]

    participant_ids = data["participant_ids"]

    require(
        len(ids) == expected_count
        and len(set(ids)) == expected_count
        and len(participant_ids) == expected_count,
        "Invalid observation metadata.",
    )

    assignments = {
        row["observation_id"]: row
        for row in read_jsonl(
            SPLIT_DIR
            / "observation_assignments.jsonl"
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
        participant_ids,
        strict=True,
    ):

        require(
            assignments[observation_id][
                "participant_id"
            ] == participant_id,
            "Development participant mismatch.",
        )


def matrix_digest(data):

    return stable_digest({
        "partition": data["partition"],
        "feature_names": data["feature_names"],
        "observation_ids": data["observation_ids"],
        "participant_ids": data["participant_ids"],
        "X": data["X"].tolist(),
        "y": data["y"].tolist(),
        "parameters_digest": data[
            "parameters_digest"
        ],
    })


def train_logistic(
    training_data,
    preprocessing_parameters,
    config=None,
):

    if config is None:

        config = load_config()

    require_valid_config(config)

    validate_parameters(
        preprocessing_parameters
    )

    validate_development_matrix(
        training_data,
        "train",
    )

    require(
        training_data["parameters_digest"]
        == preprocessing_parameters[
            "parameters_digest"
        ],
        "Training preprocessing identity mismatch.",
    )

    classifier = LogisticRegression(
        **config["hyperparameters"]
    )

    before = matrix_digest(training_data)

    with warnings.catch_warnings():

        warnings.simplefilter(
            "error",
            ConvergenceWarning,
        )

        classifier.fit(
            training_data["X"],
            training_data["y"],
        )

    require(
        matrix_digest(training_data) == before,
        "Training data mutated during fitting.",
    )

    require(
        classifier.classes_.tolist() == [0, 1],
        "Unexpected classifier class ordering.",
    )

    require(
        classifier.coef_.shape == (1, 12)
        and classifier.intercept_.shape == (1,),
        "Unexpected fitted model dimensions.",
    )

    parameters = {
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "model_family": "linear",
        "algorithm": PROFILE,
        "feature_schema_id": config[
            "feature_schema_id"
        ],
        "feature_schema_version": config[
            "feature_schema_version"
        ],
        "feature_names": list(
            training_data["feature_names"]
        ),
        "feature_count": 12,
        "target_schema_id": config[
            "target_schema_id"
        ],
        "target_schema_version": config[
            "target_schema_version"
        ],
        "target_id": config["target_id"],
        "classes": [0, 1],
        "positive_class": 1,
        "coefficients": classifier.coef_[0].tolist(),
        "intercept": float(
            classifier.intercept_[0]
        ),
        "iterations": int(
            classifier.n_iter_[0]
        ),
        "hyperparameters": config[
            "hyperparameters"
        ],
        "classification_threshold": 0.5,
        "training_partition": "train",
        "training_observation_count": len(
            training_data["y"]
        ),
        "training_participant_count": len(
            set(training_data["participant_ids"])
        ),
        "training_matrix_digest": before,
        "preprocessing_id": config[
            "preprocessing_id"
        ],
        "preprocessing_version": config[
            "preprocessing_version"
        ],
        "preprocessing_profile": PROFILE,
        "preprocessing_parameters_digest": (
            preprocessing_parameters[
                "parameters_digest"
            ]
        ),
        "score_semantics": "probability",
        "calibration_status": "not_evaluated",
        "prediction_origin": "reference_model",
        "is_trained_model": True,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
        "library_versions": {
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }

    parameters["model_digest"] = stable_digest(
        parameters
    )

    validate_model_parameters(parameters)

    reconstructed = predict_probability(
        training_data["X"],
        parameters,
    )

    np.testing.assert_allclose(
        reconstructed,
        classifier.predict_proba(
            training_data["X"]
        )[:, 1],
        rtol=1e-10,
        atol=1e-12,
    )

    return parameters, classifier


def validate_model_parameters(parameters):

    body = dict(parameters)

    digest = body.pop("model_digest", None)

    require(
        stable_digest(body) == digest,
        "Model parameter digest mismatch.",
    )

    config = expected_configuration()

    for field in (
        "model_id",
        "model_version",
        "model_family",
        "algorithm",
        "feature_schema_id",
        "feature_schema_version",
        "target_schema_id",
        "target_schema_version",
        "target_id",
        "preprocessing_id",
        "preprocessing_version",
        "preprocessing_profile",
        "hyperparameters",
        "classification_threshold",
        "positive_class",
        "score_semantics",
        "calibration_status",
        "prediction_origin",
        "data_origin",
        "is_clinical_assessment",
    ):

        require(
            canonical_json(parameters[field])
            == canonical_json(config[field]),
            f"Unexpected model metadata: {field}",
        )

    require(
        parameters["is_trained_model"] is True,
        "Model is not marked as trained.",
    )

    require(
        parameters["feature_names"]
        == rf.get_feature_order()
        and parameters["feature_count"] == 12,
        "Invalid model feature metadata.",
    )

    require(
        parameters["classes"] == [0, 1],
        "Invalid class ordering.",
    )

    require(
        parameters["training_partition"] == "train"
        and parameters[
            "training_observation_count"
        ] == 2453
        and parameters[
            "training_participant_count"
        ] == 210,
        "Invalid training source metadata.",
    )

    coefficients = np.asarray(
        parameters["coefficients"],
        dtype=np.float64,
    )

    require(
        coefficients.shape == (12,)
        and np.isfinite(coefficients).all(),
        "Invalid model coefficients.",
    )

    require(
        type(parameters["intercept"]) in (int, float)
        and np.isfinite(parameters["intercept"]),
        "Invalid model intercept.",
    )

    require(
        type(parameters["iterations"]) is int
        and 0 < parameters["iterations"] <= 1000,
        "Invalid iteration count.",
    )


def predict_probability(X, parameters):

    validate_model_parameters(parameters)

    X = np.asarray(
        X,
        dtype=np.float64,
    )

    require(
        X.ndim == 2
        and X.shape[1] == 12
        and X.shape[0] > 0,
        "Invalid prediction matrix dimensions.",
    )

    require(
        np.isfinite(X).all(),
        "Nonfinite prediction inputs.",
    )

    coefficients = np.asarray(
        parameters["coefficients"],
        dtype=np.float64,
    )

    logits = (
        X @ coefficients
        + parameters["intercept"]
    )

    require(
        np.isfinite(logits).all(),
        "Nonfinite model logits.",
    )

    probabilities = expit(logits)

    require(
        np.isfinite(probabilities).all()
        and np.all(probabilities >= 0)
        and np.all(probabilities <= 1),
        "Invalid probability output.",
    )

    return probabilities


def classify_probabilities(
    probabilities,
    threshold=0.5,
):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    require(
        type(threshold) in (int, float)
        and np.isfinite(threshold)
        and 0 <= threshold <= 1,
        "Invalid classification threshold.",
    )

    require(
        probabilities.ndim == 1
        and probabilities.size > 0
        and np.isfinite(probabilities).all()
        and np.all(probabilities >= 0)
        and np.all(probabilities <= 1),
        "Invalid probability values.",
    )

    return (
        probabilities >= threshold
    ).astype(np.int64)


def calculate_metrics(
    y,
    probabilities,
    threshold=0.5,
):

    y = np.asarray(y)

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    require(
        y.ndim == 1
        and y.shape == probabilities.shape
        and np.issubdtype(y.dtype, np.integer)
        and set(y.tolist()) == {0, 1},
        "Invalid metric target values.",
    )

    predictions = classify_probabilities(
        probabilities,
        threshold,
    )

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "observation_count": int(len(y)),
        "classification_threshold": threshold,
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "precision": float(
            precision_score(
                y,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y,
                predictions,
                zero_division=0,
            )
        ),
        "specificity": float(
            tn / (tn + fp)
        ),
        "f1": float(
            f1_score(
                y,
                predictions,
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(y, probabilities)
        ),
        "average_precision": float(
            average_precision_score(
                y,
                probabilities,
            )
        ),
        "brier_score": float(
            brier_score_loss(
                y,
                probabilities,
            )
        ),
        "log_loss": float(
            log_loss(
                y,
                probabilities,
                labels=[0, 1],
            )
        ),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }

    return metrics


def evaluate_development_partition(
    data,
    parameters,
):

    partition = data["partition"]

    require(
        partition in DEVELOPMENT_PARTITIONS,
        "Test predictive evaluation is reserved.",
    )

    validate_development_matrix(
        data,
        partition,
    )

    require(
        data["parameters_digest"]
        == parameters[
            "preprocessing_parameters_digest"
        ],
        "Evaluation preprocessing mismatch.",
    )

    probabilities = predict_probability(
        data["X"],
        parameters,
    )

    return calculate_metrics(
        data["y"],
        probabilities,
        parameters["classification_threshold"],
    )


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

    parameters, classifier = train_logistic(
        development["train"],
        preprocessing,
        config,
    )

    for partition in DEVELOPMENT_PARTITIONS:

        data = development[partition]

        probabilities = predict_probability(
            data["X"],
            parameters,
        )

        np.testing.assert_allclose(
            probabilities,
            classifier.predict_proba(
                data["X"]
            )[:, 1],
            rtol=1e-10,
            atol=1e-12,
        )

    require(
        before == snapshot_model_sources(),
        "Model source files changed during training.",
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    parameter_path = (
        output_dir
        / "model_parameters.json"
    )

    write_json(
        parameter_path,
        parameters,
    )

    manifest = {
        "dataset_id": "DS11",
        "dataset_version": "1.0.0",
        "split_version": "1.0.0",
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "configuration_digest": stable_digest(config),
        "source_digests": before,
        "model_digest": parameters["model_digest"],
        "model_file_digest": file_digest(
            parameter_path
        ),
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

    write_json(
        output_dir / "model_manifest.json",
        manifest,
    )

    return manifest


def main():

    print("=" * 65)
    print("C4 - LOGISTIC REGRESSION REFERENCE MODEL")
    print("=" * 65)

    try:

        manifest = write_model()

        print("Model training: PASSED")

        print(
            "Training observations:",
            manifest["training_observation_count"],
        )

        print("Training partition: train")
        print("Numerical features: 12")
        print("Model trained: true")
        print("Test predictive evaluation: false")
        print("Clinical assessment: false")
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
