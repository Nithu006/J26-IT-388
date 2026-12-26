from __future__ import annotations

import inspect
import sys
import warnings

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import sklearn

from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

import reference_logistic as logistic
import reference_preprocessing as preprocessing_module
import reference_features as rf

from reference_preprocessing import (
    ROOT_DIR,
    EXPECTED_COUNTS,
    EXPECTED_PARTICIPANTS,
    canonical_json,
    stable_digest,
    file_digest,
    read_json,
    write_json,
    require,
    validate_parameters,
)


CONFIG_PATH = (
    ROOT_DIR
    / "configs/modeling/reference_mlp_config.json"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "artifacts/modeling/reference_mlp"
)

CONFIG_VERSION = "reference-mlp-v1.0.0"
MODEL_ID = "c4-reference-mlp"
MODEL_VERSION = "1.0.0"

PROFILE = "logistic_regression"

DEVELOPMENT_PARTITIONS = (
    "train",
    "validation",
)

LAYER_SIZES = (12, 32, 16, 1)

WEIGHT_SHAPES = (
    (12, 32),
    (32, 16),
    (16, 1),
)

BIAS_SHAPES = (
    (32,),
    (16,),
    (1,),
)

PARAMETER_COUNT = 961

ARTIFACT_FILES = (
    "model.joblib",
    "model_metadata.json",
    "model_manifest.json",
)

RTOL = 1e-10
ATOL = 1e-12


def load_config(path=CONFIG_PATH):

    return read_json(Path(path))


def expected_configuration():

    config = logistic.expected_configuration()

    config.update({
        "config_version": CONFIG_VERSION,
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "model_family": "neural_network",
        "algorithm": "mlp_classifier",
        "preprocessing_profile": PROFILE,
        "hyperparameters": {
            "hidden_layer_sizes": [32, 16],
            "activation": "relu",
            "solver": "adam",
            "alpha": 0.01,
            "batch_size": 64,
            "learning_rate": "constant",
            "learning_rate_init": 0.001,
            "max_iter": 300,
            "shuffle": True,
            "random_state": 42,
            "tol": 0.0001,
            "early_stopping": False,
            "n_iter_no_change": 20,
            "warm_start": False,
            "beta_1": 0.9,
            "beta_2": 0.999,
            "epsilon": 1e-8,
        },
    })

    return config


def validate_config(config):

    try:

        if canonical_json(config) != canonical_json(
            expected_configuration()
        ):
            return ["Unexpected MLP configuration."]

    except (TypeError, ValueError):

        return ["Invalid MLP configuration."]

    return []


def require_valid_config(config):

    errors = validate_config(config)

    if errors:
        raise ValueError("; ".join(errors))


def verify_constructor_compatibility(config):

    require_valid_config(config)

    supported = set(
        inspect.signature(
            MLPClassifier
        ).parameters
    )

    unsupported = (
        set(config["hyperparameters"]) - supported
    )

    require(
        not unsupported,
        f"Unsupported MLP parameters: {sorted(unsupported)}",
    )

    return True


def constructor_parameters(config):

    parameters = deepcopy(
        config["hyperparameters"]
    )

    parameters["hidden_layer_sizes"] = tuple(
        parameters["hidden_layer_sizes"]
    )

    return parameters


def library_versions():

    return {
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }


def snapshot_model_sources():

    snapshot = logistic.snapshot_model_sources()

    snapshot["model_configuration"] = file_digest(
        CONFIG_PATH
    )

    snapshot["implementation_digests"] = {
        "reference_mlp.py": file_digest(
            Path(__file__)
        ),
        "reference_logistic.py": file_digest(
            Path(logistic.__file__)
        ),
        "reference_preprocessing.py": file_digest(
            Path(preprocessing_module.__file__)
        ),
    }

    return snapshot


def load_development_data():

    before = snapshot_model_sources()

    development, parameters = (
        logistic.load_development_data()
    )

    require(
        set(development) == set(DEVELOPMENT_PARTITIONS),
        "Unexpected development partition inventory.",
    )

    for partition in DEVELOPMENT_PARTITIONS:

        validate_development_matrix(
            development[partition],
            partition,
        )

    require(
        not (
            set(development["train"]["participant_ids"])
            & set(
                development["validation"]["participant_ids"]
            )
        ),
        "Participant overlap detected.",
    )

    require(
        before == snapshot_model_sources(),
        "Source files changed while loading data.",
    )

    return development, parameters


def validate_development_matrix(
    data,
    expected_partition,
):

    logistic.validate_development_matrix(
        data,
        expected_partition,
    )

    count = EXPECTED_COUNTS[expected_partition]

    require(
        len(set(data["participant_ids"]))
        == EXPECTED_PARTICIPANTS[expected_partition],
        "Unexpected participant count.",
    )

    masks = data["availability_mask"]

    require(
        isinstance(masks, np.ndarray)
        and masks.shape == (count, 12)
        and np.isin(masks, [0, 1]).all()
        and np.all(masks.sum(axis=1) > 0),
        "Invalid availability masks.",
    )

    require(
        len(data["languages"]) == count,
        "Invalid language metadata.",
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


def validate_network_parameters(parameters):

    require(
        isinstance(parameters, dict)
        and set(parameters) == {"weights", "biases"},
        "Invalid network parameter structure.",
    )

    weights = parameters["weights"]
    biases = parameters["biases"]

    require(
        len(weights) == 3 and len(biases) == 3,
        "Unexpected network layer count.",
    )

    count = 0

    for values, expected_shape in zip(
        weights,
        WEIGHT_SHAPES,
        strict=True,
    ):

        array = np.asarray(
            values,
            dtype=np.float64,
        )

        require(
            array.shape == expected_shape
            and np.isfinite(array).all(),
            "Invalid network weight matrix.",
        )

        count += array.size

    for values, expected_shape in zip(
        biases,
        BIAS_SHAPES,
        strict=True,
    ):

        array = np.asarray(
            values,
            dtype=np.float64,
        )

        require(
            array.shape == expected_shape
            and np.isfinite(array).all(),
            "Invalid network bias vector.",
        )

        count += array.size

    require(
        count == PARAMETER_COUNT,
        "Unexpected trainable parameter count.",
    )


def extract_network_parameters(classifier):

    parameters = {
        "weights": [
            array.tolist()
            for array in classifier.coefs_
        ],
        "biases": [
            array.tolist()
            for array in classifier.intercepts_
        ],
    }

    validate_network_parameters(parameters)

    return parameters


def validate_classifier(
    classifier,
    config,
):

    require(
        isinstance(classifier, MLPClassifier),
        "Unexpected classifier type.",
    )

    expected = constructor_parameters(config)

    actual = classifier.get_params(deep=False)

    for key, value in expected.items():

        require(
            actual[key] == value,
            f"Classifier parameter mismatch: {key}",
        )

    require(
        classifier.classes_.tolist() == [0, 1],
        "Unexpected class ordering.",
    )

    require(
        classifier.n_features_in_ == 12
        and classifier.n_layers_ == 4
        and classifier.n_outputs_ == 1,
        "Invalid network architecture.",
    )

    require(
        classifier.out_activation_ == "logistic",
        "Unexpected output activation.",
    )

    require(
        1 <= classifier.n_iter_ <= 300,
        "Invalid training iteration count.",
    )

    curve = np.asarray(
        classifier.loss_curve_,
        dtype=np.float64,
    )

    require(
        curve.shape == (classifier.n_iter_,)
        and np.isfinite(curve).all()
        and np.all(curve >= 0),
        "Invalid training loss history.",
    )

    require(
        np.isfinite(classifier.loss_)
        and classifier.loss_ >= 0
        and np.isclose(
            classifier.loss_,
            curve[-1],
            rtol=RTOL,
            atol=ATOL,
        ),
        "Invalid final training loss.",
    )

    extract_network_parameters(classifier)

    return True


def training_stop_status(
    iterations,
    convergence_warnings,
):

    if iterations == 300:
        return "ITERATION_LIMIT_REACHED"

    if convergence_warnings:
        return "CONVERGENCE_WARNING"

    return "STOPPED_BEFORE_LIMIT"


def build_model_metadata(
    classifier,
    training_data,
    preprocessing,
    config,
    convergence_warnings,
):

    parameters = extract_network_parameters(
        classifier
    )

    metadata = {
        "configuration": deepcopy(config),
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "model_family": "neural_network",
        "algorithm": "mlp_classifier",
        "feature_names": list(
            training_data["feature_names"]
        ),
        "feature_count": 12,
        "classes": [0, 1],
        "positive_class": 1,
        "layer_sizes": list(LAYER_SIZES),
        "hidden_activation": "relu",
        "output_activation": "logistic",
        "trainable_parameter_count": PARAMETER_COUNT,
        "network_parameters": parameters,
        "network_parameters_digest": stable_digest(
            parameters
        ),
        "training_iterations": int(
            classifier.n_iter_
        ),
        "final_training_loss": float(
            classifier.loss_
        ),
        "training_loss_curve": [
            float(value)
            for value in classifier.loss_curve_
        ],
        "training_stop_status": training_stop_status(
            classifier.n_iter_,
            convergence_warnings,
        ),
        "convergence_warnings": list(
            convergence_warnings
        ),
        "training_thread_limit": 1,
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
        "library_versions": library_versions(),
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

    config = metadata["configuration"]

    require_valid_config(config)

    expected_fields = {
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "model_family": "neural_network",
        "algorithm": "mlp_classifier",
        "feature_count": 12,
        "feature_names": rf.get_feature_order(),
        "classes": [0, 1],
        "positive_class": 1,
        "layer_sizes": list(LAYER_SIZES),
        "hidden_activation": "relu",
        "output_activation": "logistic",
        "trainable_parameter_count": PARAMETER_COUNT,
        "training_thread_limit": 1,
        "training_partition": "train",
        "training_observation_count": 2453,
        "training_participant_count": 210,
        "classification_threshold": 0.5,
        "score_semantics": "probability",
        "calibration_status": "not_evaluated",
        "prediction_origin": "reference_model",
        "data_origin": "synthetic",
        "is_trained_model": True,
        "is_clinical_assessment": False,
    }

    for key, value in expected_fields.items():

        require(
            canonical_json(metadata[key])
            == canonical_json(value),
            f"Invalid model metadata: {key}",
        )

    parameters = metadata["network_parameters"]

    validate_network_parameters(parameters)

    require(
        stable_digest(parameters)
        == metadata["network_parameters_digest"],
        "Network parameter digest mismatch.",
    )

    iterations = metadata["training_iterations"]

    require(
        type(iterations) is int
        and 1 <= iterations <= 300,
        "Invalid training iteration count.",
    )

    curve = np.asarray(
        metadata["training_loss_curve"],
        dtype=np.float64,
    )

    require(
        curve.shape == (iterations,)
        and np.isfinite(curve).all()
        and np.all(curve >= 0),
        "Invalid training loss curve.",
    )

    require(
        np.isfinite(metadata["final_training_loss"])
        and metadata["final_training_loss"] >= 0
        and np.isclose(
            metadata["final_training_loss"],
            curve[-1],
            rtol=RTOL,
            atol=ATOL,
        ),
        "Invalid final loss.",
    )

    messages = metadata["convergence_warnings"]

    require(
        isinstance(messages, list)
        and all(isinstance(x, str) for x in messages),
        "Invalid convergence warning metadata.",
    )

    require(
        metadata["training_stop_status"]
        == training_stop_status(iterations, messages),
        "Training stop status mismatch.",
    )

    return True


def train_mlp(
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

    classifier = MLPClassifier(
        **constructor_parameters(config)
    )

    with warnings.catch_warnings(record=True) as recorded:

        warnings.simplefilter(
            "always",
            ConvergenceWarning,
        )

        with threadpool_limits(limits=1):

            classifier.fit(
                training_data["X"],
                training_data["y"],
            )

    convergence_warnings = [
        str(item.message)
        for item in recorded
        if issubclass(
            item.category,
            ConvergenceWarning,
        )
    ]

    require(
        matrix_digest(training_data) == before,
        "Training data changed during fitting.",
    )

    validate_classifier(classifier, config)

    metadata = build_model_metadata(
        classifier,
        training_data,
        preprocessing,
        config,
        convergence_warnings,
    )

    validate_model_metadata(metadata)

    return metadata, classifier


def validate_prediction_matrix(X):

    X = np.asarray(X, dtype=np.float64)

    require(
        X.ndim == 2
        and X.shape[0] > 0
        and X.shape[1] == 12,
        "Invalid prediction matrix dimensions.",
    )

    require(
        np.isfinite(X).all(),
        "Nonfinite prediction matrix.",
    )

    return X


def predict_margin(X, metadata):

    X = validate_prediction_matrix(X)

    parameters = metadata["network_parameters"]

    validate_network_parameters(parameters)

    weights = [
        np.asarray(value, dtype=np.float64)
        for value in parameters["weights"]
    ]

    biases = [
        np.asarray(value, dtype=np.float64)
        for value in parameters["biases"]
    ]

    with threadpool_limits(limits=1):

        hidden_1 = np.maximum(
            X @ weights[0] + biases[0],
            0.0,
        )

        hidden_2 = np.maximum(
            hidden_1 @ weights[1] + biases[1],
            0.0,
        )

        margins = (
            hidden_2 @ weights[2] + biases[2]
        ).reshape(-1)

    require(
        np.isfinite(margins).all(),
        "Nonfinite neural network margins.",
    )

    return margins


def predict_probability(X, metadata):

    probabilities = expit(
        predict_margin(X, metadata)
    )

    require(
        np.isfinite(probabilities).all()
        and np.all(probabilities >= 0)
        and np.all(probabilities <= 1),
        "Invalid output probabilities.",
    )

    return probabilities


def classifier_probability(X, classifier):

    X = validate_prediction_matrix(X)

    require(
        classifier.classes_.tolist() == [0, 1],
        "Unexpected classifier class ordering.",
    )

    with threadpool_limits(limits=1):

        probabilities = classifier.predict_proba(X)

    require(
        probabilities.shape == (len(X), 2)
        and np.isfinite(probabilities).all()
        and np.all(probabilities >= 0)
        and np.all(probabilities <= 1),
        "Invalid classifier probabilities.",
    )

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(len(X)),
        rtol=RTOL,
        atol=ATOL,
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

    validate_development_matrix(
        data,
        partition,
    )

    require(
        data["parameters_digest"]
        == metadata["preprocessing_parameters_digest"],
        "Evaluation preprocessing mismatch.",
    )

    probabilities = classifier_probability(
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
        "configuration_digest": stable_digest(config),
        "source_digests": source_digests,
        "model_digest": metadata["model_digest"],
        "network_parameters_digest": (
            metadata["network_parameters_digest"]
        ),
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

    manifest["manifest_digest"] = stable_digest(
        manifest
    )

    return manifest


def write_model(output_dir=OUTPUT_DIR):

    output_dir = Path(output_dir)

    if output_dir.exists():

        raise FileExistsError(
            f"Model directory already exists: {output_dir}"
        )

    config = load_config()

    before = snapshot_model_sources()

    development, preprocessing = (
        load_development_data()
    )

    metadata, classifier = train_mlp(
        development["train"],
        preprocessing,
        config,
    )

    require(
        before == snapshot_model_sources(),
        "Sources changed during training.",
    )

    output_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Stage artifacts before publishing the final directory.
    with TemporaryDirectory(
        prefix=".reference_mlp_",
        dir=output_dir.parent,
    ) as temp:

        stage = Path(temp) / "model"

        stage.mkdir()

        model_path = stage / "model.joblib"

        joblib.dump(
            classifier,
            model_path,
            compress=3,
        )

        write_json(
            stage / "model_metadata.json",
            metadata,
        )

        # Only reload our own trusted local artifact.
        reloaded = joblib.load(model_path)

        validate_classifier(reloaded, config)

        require(
            extract_network_parameters(reloaded)
            == metadata["network_parameters"],
            "Persisted network parameter mismatch.",
        )

        for partition in DEVELOPMENT_PARTITIONS:

            X = development[partition]["X"]

            original = classifier_probability(
                X,
                classifier,
            )

            np.testing.assert_allclose(
                original,
                classifier_probability(X, reloaded),
                rtol=RTOL,
                atol=ATOL,
            )

            np.testing.assert_allclose(
                original,
                predict_probability(X, metadata),
                rtol=RTOL,
                atol=ATOL,
            )

        manifest = build_manifest(
            stage,
            config,
            metadata,
            development,
            preprocessing,
            before,
        )

        write_json(
            stage / "model_manifest.json",
            manifest,
        )

        require(
            read_json(stage / "model_manifest.json")
            == manifest,
            "Manifest serialization mismatch.",
        )

        require(
            read_json(stage / "model_metadata.json")
            == metadata,
            "Metadata serialization mismatch.",
        )

        for name in ARTIFACT_FILES:

            require(
                (stage / name).is_file()
                and (stage / name).stat().st_size > 0,
                f"Invalid generated artifact: {name}",
            )

        require(
            before == snapshot_model_sources(),
            "Sources changed during persistence.",
        )

        if output_dir.exists():

            raise FileExistsError(
                f"Model directory already exists: {output_dir}"
            )

        stage.rename(output_dir)

    return manifest


def main():

    print("=" * 65)
    print("C4 - MLP NEURAL NETWORK REFERENCE MODEL")
    print("=" * 65)

    try:

        manifest = write_model()

        metadata = read_json(
            OUTPUT_DIR / "model_metadata.json"
        )

        print("Model ID:", MODEL_ID)
        print("Dataset: DS11")
        print("Architecture:", metadata["layer_sizes"])

        print(
            "Trainable parameters:",
            metadata["trainable_parameter_count"],
        )

        print(
            "Training observations:",
            metadata["training_observation_count"],
        )

        print(
            "Training participants:",
            metadata["training_participant_count"],
        )

        print(
            "Iterations:",
            metadata["training_iterations"],
        )

        print(
            "Final training loss:",
            metadata["final_training_loss"],
        )

        print(
            "Training stop status:",
            metadata["training_stop_status"],
        )

        print(
            "Convergence warnings:",
            metadata["convergence_warnings"],
        )

        print("Model digest:", metadata["model_digest"])

        print(
            "Manifest digest:",
            manifest["manifest_digest"],
        )

        print("Artifact directory:", OUTPUT_DIR)
        print("Persistence: PASSED")
        print("Test predictive evaluation: false")
        print("Clinical assessment: false")
        print("Overall status: PASS_WITH_LIMITATIONS")

        return 0

    except Exception as error:

        print(
            f"MODEL TRAINING FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())