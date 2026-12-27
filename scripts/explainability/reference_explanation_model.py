from __future__ import annotations

import io
import json
import sys

from copy import deepcopy

import joblib
import numpy as np

from scipy.special import expit

from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from xgboost import XGBClassifier

from reference_explanation_samples import (
    ROOT_DIR,
    REGISTRY_DIR,
    REGISTRY_DIGEST,
    SAMPLE_PATH,
    BACKGROUND_SIZE,
    EVALUATION_SIZE,
    FEATURE_COUNT,
    STABILITY_SIZE,
    STABILITY_SEEDS,
    digest,
    file_digest,
    read_json,
    read_verified_bytes,
    prepare_sample,
    require,
    validate_sample_isolation,
    validate_frozen_preprocessing,
)


MODELING_DIR = ROOT_DIR / "scripts/modeling"

if str(MODELING_DIR) not in sys.path:

    sys.path.insert(0, str(MODELING_DIR))


from model_registry import (
    verify_registry,
    verify_runtime,
)


INTERFACE_VERSION = "reference-explanation-model-v1.0.0"

SAMPLE_REPORT_PATH = (
    ROOT_DIR
    / "reports/explainability"
    / "reference_explanation_samples_report.json"
)

MODEL_VERSION = "1.0.0"

MAX_BATCH_SIZE = 65536

POSITIVE_CLASS = 1

MODEL_SPECS = {
    "c4-reference-logistic": {
        "format": "json_parameters",
        "profile": "logistic_regression",
        "output_spaces": (
            "probability",
            "log_odds",
        ),
        "tree_access": False,
        "gradient_access": False,
    },
    "c4-reference-random-forest": {
        "format": "joblib",
        "profile": "random_forest",
        "output_spaces": (
            "probability",
        ),
        "tree_access": True,
        "gradient_access": False,
    },
    "c4-reference-xgboost": {
        "format": "ubjson",
        "profile": "random_forest",
        "output_spaces": (
            "probability",
            "raw_margin",
        ),
        "tree_access": True,
        "gradient_access": False,
    },
    "c4-reference-mlp": {
        "format": "joblib",
        "profile": "logistic_regression",
        "output_spaces": (
            "probability",
        ),
        "tree_access": False,
        "gradient_access": True,
    },
}

MODEL_IDS = tuple(MODEL_SPECS)


class ExplanationModelError(ValueError):
    pass


def ensure(condition, message):

    if not condition:

        raise ExplanationModelError(message)


def validate_matrix(X):

    # The interface accepts numerical NumPy matrices
    # in the model's transformed feature space.

    ensure(
        isinstance(X, np.ndarray),
        "Expected a NumPy input matrix.",
    )

    ensure(
        X.dtype.kind in ("i", "u", "f"),
        "Unsupported numerical input type.",
    )

    ensure(
        X.ndim == 2
        and X.shape[1] == FEATURE_COUNT,
        "Expected a matrix with 12 feature columns.",
    )

    ensure(
        0 < X.shape[0] <= MAX_BATCH_SIZE,
        "Invalid explanation batch size.",
    )

    matrix = np.array(
        X,
        dtype=np.float64,
        order="C",
        copy=True,
    )

    ensure(
        np.isfinite(matrix).all(),
        "Nonfinite explanation matrix.",
    )

    return matrix


def validate_probability_matrix(
    probabilities,
    row_count,
):

    result = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    ensure(
        result.shape == (row_count, 2),
        "Invalid binary probability dimensions.",
    )

    ensure(
        np.isfinite(result).all(),
        "Nonfinite probability output.",
    )

    ensure(
        np.all(result >= 0.0)
        and np.all(result <= 1.0),
        "Probability outside permitted range.",
    )

    ensure(
        np.allclose(
            result.sum(axis=1),
            np.ones(row_count),
            rtol=0.0,
            atol=1e-6,
        ),
        "Class probabilities do not sum to one.",
    )

    return result.copy()


def validate_output_vector(values, row_count):

    result = np.asarray(
        values,
        dtype=np.float64,
    )

    ensure(
        result.shape == (row_count,)
        and np.isfinite(result).all(),
        "Invalid numerical output vector.",
    )

    return result.copy()


def validate_mlp_parameters(weights, biases):

    expected_weights = (
        (12, 32),
        (32, 16),
        (16, 1),
    )

    expected_biases = (
        (32,),
        (16,),
        (1,),
    )

    ensure(
        tuple(weight.shape for weight in weights)
        == expected_weights,
        "Unexpected MLP weight dimensions.",
    )

    ensure(
        tuple(bias.shape for bias in biases)
        == expected_biases,
        "Unexpected MLP bias dimensions.",
    )

    ensure(
        all(
            np.isfinite(value).all()
            for value in (*weights, *biases)
        ),
        "Nonfinite MLP parameters.",
    )


def mlp_forward(X, weights, biases):

    matrix = validate_matrix(X)

    validate_mlp_parameters(
        weights,
        biases,
    )

    w1, w2, w3 = weights

    b1, b2, b3 = biases

    z1 = matrix @ w1 + b1

    h1 = np.maximum(z1, 0.0)

    z2 = h1 @ w2 + b2

    h2 = np.maximum(z2, 0.0)

    logits = (h2 @ w3 + b3).reshape(-1)

    ensure(
        all(
            np.isfinite(value).all()
            for value in (z1, z2, logits)
        ),
        "Nonfinite MLP forward propagation.",
    )

    probabilities = expit(logits)

    return probabilities, z1, z2


def mlp_probability_gradient(
    X,
    weights,
    biases,
):

    probabilities, z1, z2 = mlp_forward(
        X,
        weights,
        biases,
    )

    w1, w2, w3 = weights

    # Derivative of the sigmoid output.

    output_delta = (
        probabilities
        * (1.0 - probabilities)
    ).reshape(-1, 1)

    # Backpropagate through the two ReLU layers.
    #
    # At a ReLU boundary of exactly zero, this
    # implementation uses zero as the derivative.

    hidden2_delta = (
        output_delta @ w3.T
    ) * (z2 > 0.0)

    hidden1_delta = (
        hidden2_delta @ w2.T
    ) * (z1 > 0.0)

    gradient = hidden1_delta @ w1.T

    ensure(
        gradient.shape == (
            len(probabilities),
            FEATURE_COUNT,
        ),
        "Unexpected input gradient dimensions.",
    )

    ensure(
        np.isfinite(gradient).all(),
        "Nonfinite input gradients.",
    )

    return gradient.copy()


def verify_embedded_digest(
    document,
    field,
):

    body = dict(document)

    recorded = body.pop(
        field,
        None,
    )

    ensure(
        isinstance(recorded, str)
        and digest(body) == recorded,
        f"Invalid embedded digest: {field}",
    )

    return recorded


class ReferenceExplanationContext:

    """
    Verified synthetic explanation experiment context.

    This context consumes the persisted Step 3.2
    sample artifact and its validation report.

    It does not load the original DS11 records
    or target labels.
    """

    def __init__(
        self,
        sample_path=SAMPLE_PATH,
        sample_report_path=SAMPLE_REPORT_PATH,
    ):

        self._sample_path = sample_path

        self._sample_report_path = sample_report_path

        self._sample_file_digest = file_digest(
            sample_path
        )

        self._report_file_digest = file_digest(
            sample_report_path
        )

        self._registry = verify_registry(
            REGISTRY_DIR,
            expected_registry_digest=REGISTRY_DIGEST,
        )

        verify_runtime(self._registry)

        ensure(
            set(self._registry["models"])
            == set(MODEL_IDS),
            "Unexpected registry model inventory.",
        )

        ensure(
            self._registry["dataset_id"] == "DS11"
            and self._registry["data_origin"] == "synthetic"
            and self._registry["is_clinical_assessment"] is False
            and self._registry["allow_test_evaluation"] is False,
            "Unexpected registry research boundary.",
        )

        self._samples = read_json(
            sample_path
        )

        self._sample_report = read_json(
            sample_report_path
        )

        self._parameters = self._read_registry_json(
            "preprocessing/preprocessing_parameters.json"
        )

        self._feature_config = self._read_registry_json(
            "preprocessing/feature_config.json"
        )

        self._definitions = validate_frozen_preprocessing(
            self._feature_config,
            self._parameters,
        )

        self._feature_names = tuple(
            definition["name"]
            for definition in self._definitions
        )

        self._validate_samples()

        self.assert_sources_preserved()

    def _read_registry_bytes(
        self,
        relative_path,
    ):

        ensure(
            relative_path in self._registry["files"],
            "Unregistered artifact rejected.",
        )

        source = REGISTRY_DIR / relative_path

        ensure(
            source.resolve().is_relative_to(
                REGISTRY_DIR.resolve()
            ),
            "Artifact path escapes trusted registry.",
        )

        return read_verified_bytes(
            source,
            self._registry["files"][
                relative_path
            ]["sha256"],
        )

    def _read_registry_json(
        self,
        relative_path,
    ):

        content = self._read_registry_bytes(
            relative_path
        )

        return json.loads(
            content.decode("utf-8-sig")
        )

    def _validate_samples(self):

        samples = self._samples

        report = self._sample_report

        sample_digest = verify_embedded_digest(
            samples,
            "sample_digest",
        )

        verify_embedded_digest(
            report,
            "report_digest",
        )

        ensure(
            samples["interface_version"]
            == "reference-explanation-samples-v1.0.0",
            "Unexpected sample interface version.",
        )

        ensure(
            samples["dataset_id"] == "DS11"
            and samples["dataset_version"] == "1.0.0"
            and samples["split_version"] == "1.0.0"
            and samples["execution_mode"] == "standalone"
            and samples["data_origin"] == "synthetic",
            "Unexpected explanation sample provenance.",
        )

        ensure(
            samples["registry_release"] == "1.0.0"
            and samples["registry_digest"]
            == report["registry_digest"]
            == REGISTRY_DIGEST,
            "Sample registry binding mismatch.",
        )

        ensure(
            report["overall_status"]
            == "PASS_WITH_LIMITATIONS"
            and report["dataset_id"] == "DS11"
            and report["interface_version"]
            == samples["interface_version"]
            and report["sample_digest"]
            == sample_digest,
            "Step 3.2 validation evidence mismatch.",
        )

        required_checks = {
            "artifact_integrity",
            "deterministic_reconstruction",
            "participant_isolation",
            "observation_isolation",
            "feature_order",
            "original_missingness_preservation",
            "frozen_preprocessing_reuse",
            "source_preservation",
            "artifact_preservation",
            "stability_subset",
        }

        ensure(
            set(report["checks"]) == required_checks
            and all(
                value == "PASS"
                for value in report["checks"].values()
            ),
            "Step 3.2 validation gate failed.",
        )

        ensure(
            samples["preprocessing_parameters_digest"]
            == self._parameters["parameters_digest"]
            == self._registry[
                "preprocessing_parameters_digest"
            ]
            == report["preprocessing_parameters_digest"],
            "Frozen preprocessing binding mismatch.",
        )

        ensure(
            tuple(samples["feature_names"])
            == self._feature_names,
            "Explanation feature ordering mismatch.",
        )

        ensure(
            samples["selection_seed"] == 42
            and samples["selection_algorithm"]
            == "sha256_rank_v1"
            and samples["background_partition"] == "train"
            and samples["evaluation_partition"]
            == "validation",
            "Unexpected sample selection policy.",
        )

        boundaries = samples["research_boundaries"]

        ensure(
            boundaries == report["research_boundaries"],
            "Sample/report research boundary mismatch.",
        )

        ensure(
            boundaries["synthetic_inputs_only"] is True,
            "Non-synthetic sample rejected.",
        )

        for field in (
            "label_values_loaded",
            "label_based_selection",
            "test_feature_records_decoded",
            "test_predictive_evaluation",
            "preprocessing_refitted",
            "model_training_performed",
            "trained_model_execution",
            "explanation_generated",
            "clinical_assessment",
        ):

            ensure(
                boundaries[field] is False,
                f"Invalid source research boundary: {field}",
            )

        self._protocol_path = (
            ROOT_DIR
            / "configs/explainability"
            / "reference_explanation_protocol.json"
        )

        self._protocol_file_digest = file_digest(
            self._protocol_path
        )

        ensure(
            self._protocol_file_digest
            == samples["protocol_file_digest"],
            "Explanation protocol changed after sampling.",
        )

        background = samples["background"]

        evaluation = samples["evaluation"]

        ensure(
            len(background) == BACKGROUND_SIZE
            and len(evaluation) == EVALUATION_SIZE,
            "Unexpected explanation sample size.",
        )

        ensure(
            report["background"]["observation_count"]
            == BACKGROUND_SIZE
            and report["evaluation"]["observation_count"]
            == EVALUATION_SIZE
            and report["participant_overlap"] == 0
            and report["observation_overlap"] == 0,
            "Invalid sample report inventory.",
        )

        validate_sample_isolation(
            background,
            evaluation,
        )

        for row in background + evaluation:

            # Reconstruct transformed values using the
            # persisted synthetic raw values and the
            # verified frozen preprocessing parameters.
            #
            # No source feature JSONL is opened here.

            ensure(
                len(row["raw_values"]) == FEATURE_COUNT,
                "Invalid original numerical vector.",
            )

            assignment = {
                key: row[key]
                for key in (
                    "observation_id",
                    "participant_id",
                    "partition",
                )
            }

            record = {
                "observation_id": row[
                    "observation_id"
                ],
                "participant_id": row[
                    "participant_id"
                ],
                "data_origin": "synthetic",
                "is_clinical_assessment": False,
                "input_status": "available",
                "feature_values": dict(zip(
                    self._feature_names,
                    row["raw_values"],
                    strict=True,
                )),
            }

            reconstructed = prepare_sample(
                assignment,
                record,
                self._definitions,
                self._parameters,
            )

            ensure(
                reconstructed == row,
                "Sample preprocessing reconstruction mismatch.",
            )

        stability_ids = samples[
            "stability_observation_ids"
        ]

        ensure(
            stability_ids == [
                row["observation_id"]
                for row in evaluation[:STABILITY_SIZE]
            ],
            "Stability sample mismatch.",
        )

        ensure(
            samples["stability_seeds"]
            == list(STABILITY_SEEDS),
            "Stability seed mismatch.",
        )

    @property
    def feature_names(self):

        return self._feature_names

    @property
    def sample_digest(self):

        return self._samples["sample_digest"]

    @property
    def registry_digest(self):

        return self._registry["registry_digest"]

    @property
    def preprocessing_digest(self):

        return self._parameters["parameters_digest"]

    def model(self, model_id):

        ensure(
            model_id in MODEL_SPECS,
            f"Unknown explanation model: {model_id}",
        )

        return ReferenceExplanationModel(
            self,
            model_id,
        )

    def rows(self, collection):

        if collection == "stability":

            ids = set(
                self._samples[
                    "stability_observation_ids"
                ]
            )

            rows = [
                row
                for row in self._samples["evaluation"]
                if row["observation_id"] in ids
            ]

            return deepcopy(rows)

        ensure(
            collection in (
                "background",
                "evaluation",
            ),
            "Unsupported explanation collection.",
        )

        return deepcopy(
            self._samples[collection]
        )

    def matrix(
        self,
        model_id,
        collection,
    ):

        ensure(
            model_id in MODEL_SPECS,
            "Unknown explanation model.",
        )

        profile = MODEL_SPECS[
            model_id
        ]["profile"]

        rows = self.rows(
            collection
        )

        result = np.asarray([
            row["transformed_values"][profile]
            for row in rows
        ], dtype=np.float64)

        return validate_matrix(result)

    def assert_sources_preserved(self):

        ensure(
            file_digest(self._sample_path)
            == self._sample_file_digest,
            "Explanation sample artifact changed.",
        )

        ensure(
            file_digest(self._sample_report_path)
            == self._report_file_digest,
            "Explanation sample report changed.",
        )

        if hasattr(self, "_protocol_path"):

            ensure(
                file_digest(self._protocol_path)
                == self._protocol_file_digest,
                "Explanation protocol changed.",
            )

        verify_registry(
            REGISTRY_DIR,
            expected_registry_digest=REGISTRY_DIGEST,
        )


class ReferenceExplanationModel:

    """
    Numerical model interface for synthetic XAI experiments.

    Inputs are already-preprocessed feature matrices.
    No fitting or automatic model substitution occurs.
    """

    def __init__(
        self,
        context,
        model_id,
    ):

        ensure(
            isinstance(
                context,
                ReferenceExplanationContext,
            ),
            "Verified explanation context required.",
        )

        ensure(
            model_id in MODEL_SPECS,
            "Unknown explanation model.",
        )

        self._context = context

        self._model_id = model_id

        self._spec = deepcopy(
            MODEL_SPECS[model_id]
        )

        entry = context._registry[
            "models"
        ][model_id]

        ensure(
            entry["model_id"] == model_id
            and entry["model_version"] == MODEL_VERSION
            and entry["format"] == self._spec["format"]
            and entry["preprocessing_profile"]
            == self._spec["profile"],
            "Unexpected model registry entry.",
        )

        self._metadata = context._read_registry_json(
            entry["paths"]["metadata"]
        )

        ensure(
            self._metadata["model_id"] == model_id
            and self._metadata["model_version"]
            == MODEL_VERSION
            and self._metadata["model_digest"]
            == entry["model_digest"]
            and self._metadata[
                "preprocessing_parameters_digest"
            ] == context.preprocessing_digest,
            "Model metadata identity mismatch.",
        )

        ensure(
            tuple(self._metadata["feature_names"])
            == context.feature_names,
            "Model feature ordering mismatch.",
        )

        ensure(
            self._metadata["positive_class"] == POSITIVE_CLASS
            and self._metadata["data_origin"] == "synthetic"
            and self._metadata["is_clinical_assessment"]
            is False,
            "Unexpected model research boundary.",
        )

        model_path = entry["paths"]["model"]

        model_content = context._read_registry_bytes(
            model_path
        )

        self._model_digest = entry["model_digest"]

        self._estimator = None

        if self._spec["format"] == "json_parameters":

            self._load_logistic(
                model_content
            )

        elif self._spec["format"] == "joblib":

            # Deserialize only the verified, trusted
            # original local registry artifact.
            #
            # A checksum is not a general security
            # guarantee for arbitrary Joblib files.

            self._estimator = joblib.load(
                io.BytesIO(model_content)
            )

            self._validate_estimator()

        elif self._spec["format"] == "ubjson":

            self._estimator = XGBClassifier()

            path = REGISTRY_DIR / model_path

            self._estimator.load_model(
                str(path)
            )

            ensure(
                path.read_bytes() == model_content,
                "Native model file changed during loading.",
            )

            self._validate_estimator()

        else:

            raise ExplanationModelError(
                "Unsupported model format."
            )

    def _load_logistic(self, content):

        parameters = json.loads(
            content.decode("utf-8-sig")
        )

        ensure(
            parameters == self._metadata,
            "Logistic parameter metadata mismatch.",
        )

        ensure(
            parameters["classes"] == [0, 1],
            "Unexpected logistic class order.",
        )

        self._coefficients = np.asarray(
            parameters["coefficients"],
            dtype=np.float64,
        ).copy()

        self._intercept = float(
            parameters["intercept"]
        )

        ensure(
            self._coefficients.shape
            == (FEATURE_COUNT,)
            and np.isfinite(
                self._coefficients
            ).all()
            and np.isfinite(self._intercept),
            "Invalid logistic parameters.",
        )

    def _validate_estimator(self):

        expected_types = {
            "c4-reference-random-forest": (
                RandomForestClassifier
            ),
            "c4-reference-xgboost": (
                XGBClassifier
            ),
            "c4-reference-mlp": (
                MLPClassifier
            ),
        }

        ensure(
            isinstance(
                self._estimator,
                expected_types[self._model_id],
            ),
            "Unexpected fitted estimator type.",
        )

        ensure(
            np.asarray(
                self._estimator.classes_
            ).tolist() == [0, 1],
            "Unexpected estimator class order.",
        )

        ensure(
            self._estimator.n_features_in_
            == FEATURE_COUNT,
            "Unexpected fitted feature count.",
        )

        if self._model_id == "c4-reference-mlp":

            ensure(
                self._estimator.activation == "relu"
                and self._estimator.out_activation_
                == "logistic",
                "Unexpected MLP activation functions.",
            )

            self._weights = tuple(
                np.asarray(
                    value,
                    dtype=np.float64,
                ).copy()
                for value in self._estimator.coefs_
            )

            self._biases = tuple(
                np.asarray(
                    value,
                    dtype=np.float64,
                ).copy()
                for value in self._estimator.intercepts_
            )

            validate_mlp_parameters(
                self._weights,
                self._biases,
            )

    def describe(self):

        return {
            "interface_version": INTERFACE_VERSION,
            "model_id": self._model_id,
            "model_version": MODEL_VERSION,
            "model_digest": self._model_digest,
            "registry_digest": self._context.registry_digest,
            "sample_digest": self._context.sample_digest,
            "preprocessing_profile": self._spec["profile"],
            "preprocessing_parameters_digest": (
                self._context.preprocessing_digest
            ),
            "feature_names": list(
                self._context.feature_names
            ),
            "classes": [0, 1],
            "positive_class": POSITIVE_CLASS,
            "output_spaces": list(
                self._spec["output_spaces"]
            ),
            "tree_access": self._spec["tree_access"],
            "gradient_access": self._spec["gradient_access"],
            "input_space": "preprocessed_numerical",
            "data_origin": "synthetic",
            "clinical_assessment": False,
        }

    def predict_proba(self, X):

        matrix = validate_matrix(X)

        if self._model_id == "c4-reference-logistic":

            logits = (
                matrix @ self._coefficients
                + self._intercept
            )

            ensure(
                np.isfinite(logits).all(),
                "Nonfinite logistic output.",
            )

            positive = expit(logits)

            probabilities = np.column_stack((
                1.0 - positive,
                positive,
            ))

        else:

            probabilities = (
                self._estimator.predict_proba(matrix)
            )

        return validate_probability_matrix(
            probabilities,
            len(matrix),
        )

    def predict_positive(self, X):

        return self.predict_proba(X)[:, 1].copy()

    def predict_output(
        self,
        X,
        output_space,
    ):

        ensure(
            output_space in self._spec["output_spaces"],
            f"Unsupported output space: {output_space}",
        )

        matrix = validate_matrix(X)

        if output_space == "probability":

            result = self.predict_positive(matrix)

        elif output_space == "log_odds":

            result = (
                matrix @ self._coefficients
                + self._intercept
            )

        elif output_space == "raw_margin":

            result = self._estimator.predict(
                matrix,
                output_margin=True,
            )

        else:

            raise ExplanationModelError(
                "Unsupported model output."
            )

        return validate_output_vector(
            result,
            len(matrix),
        )

    def linear_parameters(self):

        ensure(
            self._model_id == "c4-reference-logistic",
            "Linear parameter access is not supported.",
        )

        return (
            self._coefficients.copy(),
            self._intercept,
        )

    def copy_tree_estimator(self):

        ensure(
            self._spec["tree_access"],
            "Tree estimator access is not supported.",
        )

        # Future explanation methods receive a
        # detached in-memory estimator, rather than
        # the original internal estimator instance.

        return deepcopy(
            self._estimator
        )

    def mlp_parameters(self):

        ensure(
            self._model_id == "c4-reference-mlp",
            "Neural parameter access is not supported.",
        )

        return (
            tuple(
                value.copy()
                for value in self._weights
            ),
            tuple(
                value.copy()
                for value in self._biases
            ),
        )

    def probability_gradient(self, X):

        ensure(
            self._spec["gradient_access"],
            "Input gradient access is not supported.",
        )

        return mlp_probability_gradient(
            X,
            self._weights,
            self._biases,
        )