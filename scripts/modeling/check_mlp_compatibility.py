
from __future__ import annotations

import inspect
import json
import tempfile
import warnings
from pathlib import Path

import joblib
import numpy as np
import sklearn

from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier


ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    ROOT_DIR
    / "configs"
    / "modeling"
    / "reference_mlp_config.json"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_hyperparameters():
    with CONFIG_PATH.open(encoding="utf-8-sig") as handle:
        config = json.load(handle)

    parameters = dict(config["hyperparameters"])

    parameters["hidden_layer_sizes"] = tuple(
        parameters["hidden_layer_sizes"]
    )

    return parameters


def reconstruct_probability(classifier, X):
    output = np.asarray(X, dtype=np.float64)

    layer_count = len(classifier.coefs_)

    for index, (weights, biases) in enumerate(
        zip(classifier.coefs_, classifier.intercepts_)
    ):
        output = output @ weights + biases

        if index < layer_count - 1:
            output = np.maximum(output, 0.0)
        else:
            output = expit(output)

    return output.reshape(-1)


def main():
    print("=" * 65)
    print("C4 - MLP RUNTIME COMPATIBILITY")
    print("=" * 65)

    print("Scikit-learn:", sklearn.__version__)
    print("NumPy:", np.__version__)
    print("Joblib:", joblib.__version__)

    parameters = load_hyperparameters()

    signature = inspect.signature(MLPClassifier)

    unsupported = sorted(
        set(parameters) - set(signature.parameters)
    )

    print("Constructor signature:", signature)
    print("Unsupported parameters:", unsupported)

    require(
        not unsupported,
        "Unsupported MLP hyperparameters",
    )

    rng = np.random.default_rng(42)

    X = rng.normal(size=(160, 12))

    latent = (
        0.8 * X[:, 0]
        - 0.6 * X[:, 1]
        + 0.5 * X[:, 4] * X[:, 8]
        + rng.normal(0, 0.3, size=160)
    )

    y = (latent >= 0.0).astype(int)

    X_train = X[:120]
    y_train = y[:120]

    X_validation = X[120:]

    require(
        set(np.unique(y_train)) == {0, 1},
        "Fixture requires both classes",
    )

    classifier = MLPClassifier(**parameters)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter(
            "always",
            ConvergenceWarning,
        )

        classifier.fit(X_train, y_train)

    convergence_warnings = [
        str(item.message)
        for item in caught
        if issubclass(
            item.category,
            ConvergenceWarning,
        )
    ]

    probabilities = classifier.predict_proba(
        X_validation
    )

    require(
        classifier.classes_.tolist() == [0, 1],
        "Unexpected class ordering",
    )

    require(
        probabilities.shape == (40, 2),
        "Unexpected probability shape",
    )

    require(
        np.isfinite(probabilities).all(),
        "Non-finite probabilities",
    )

    require(
        np.all(
            (probabilities >= 0)
            & (probabilities <= 1)
        ),
        "Probability outside valid range",
    )

    require(
        np.allclose(
            probabilities.sum(axis=1),
            1.0,
        ),
        "Probability rows do not sum to one",
    )

    weight_shapes = [
        tuple(weights.shape)
        for weights in classifier.coefs_
    ]

    bias_shapes = [
        tuple(biases.shape)
        for biases in classifier.intercepts_
    ]

    require(
        weight_shapes == [
            (12, 32),
            (32, 16),
            (16, 1),
        ],
        "Unexpected network architecture",
    )

    require(
        bias_shapes == [
            (32,),
            (16,),
            (1,),
        ],
        "Unexpected bias architecture",
    )

    parameter_count = sum(
        array.size
        for array in (
            classifier.coefs_
            + classifier.intercepts_
        )
    )

    require(
        parameter_count == 961,
        "Unexpected trainable parameter count",
    )

    require(
        classifier.out_activation_ == "logistic",
        "Unexpected output activation",
    )

    reconstructed = reconstruct_probability(
        classifier,
        X_validation,
    )

    reconstruction_difference = float(
        np.max(
            np.abs(
                reconstructed
                - probabilities[:, 1]
            )
        )
    )

    require(
        np.allclose(
            reconstructed,
            probabilities[:, 1],
            rtol=1e-10,
            atol=1e-12,
        ),
        "Manual forward-pass mismatch",
    )

    with tempfile.TemporaryDirectory() as directory:
        model_path = (
            Path(directory) / "fixture_model.joblib"
        )

        joblib.dump(classifier, model_path)

        require(
            model_path.stat().st_size > 0,
            "Empty serialized model",
        )

        restored = joblib.load(model_path)

        restored_probabilities = (
            restored.predict_proba(X_validation)
        )

        serialization_difference = float(
            np.max(
                np.abs(
                    restored_probabilities
                    - probabilities
                )
            )
        )

        require(
            np.allclose(
                restored_probabilities,
                probabilities,
                rtol=1e-10,
                atol=1e-12,
            ),
            "Serialization probability mismatch",
        )

    print("Classes:", classifier.classes_.tolist())
    print("Probability shape:", probabilities.shape)
    print("Weight shapes:", weight_shapes)
    print("Bias shapes:", bias_shapes)
    print("Trainable parameters:", parameter_count)
    print("Output activation:", classifier.out_activation_)
    print("Training iterations:", classifier.n_iter_)
    print("Final loss:", classifier.loss_)

    print(
        "Convergence warnings:",
        convergence_warnings,
    )

    print(
        "Forward-pass maximum difference:",
        reconstruction_difference,
    )

    print(
        "Serialization maximum difference:",
        serialization_difference,
    )

    print("DS11 training performed: false")
    print("Clinical assessment: false")
    print("Runtime compatibility: PASS")


if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print(
            "COMPATIBILITY FAILED:",
            type(error).__name__,
            str(error),
        )

        raise SystemExit(1)
