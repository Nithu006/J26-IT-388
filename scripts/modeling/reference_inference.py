from __future__ import annotations

import hashlib
import io
import json
import math

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scipy.special import expit

from model_registry import (
    REGISTRY_ROOT,
    verify_registry,
    verify_runtime,
    resolve_model,
    resolve_selected_model,
)


INTERFACE_VERSION = "reference-inference-v1.0.0"

RELEASE_VERSION = "1.0.0"

RELEASE_DIR = REGISTRY_ROOT / f"v{RELEASE_VERSION}"

# Trusted digest from the completed Step 11 publication.
# Do not obtain this dynamically from registry.json.
EXPECTED_REGISTRY_DIGEST = (
    "82b51cbd30d0b830d9312d9b04f2c547"
    "16eb91776d99007c9d0086274cd25cb5"
)

FEATURE_SCHEMA_ID = "c4-reference-features"
FEATURE_SCHEMA_VERSION = "1.0.0"

TARGET_SCHEMA_ID = "c4-reference-targets"
TARGET_SCHEMA_VERSION = "1.0.0"
TARGET_ID = "REF-TARGET001"
TARGET_NAME = "synthetic_elevated_state"

MODEL_VERSION = "1.0.0"

MODEL_SPECS = {
    "c4-reference-logistic": (
        "json_parameters",
        "logistic_regression",
    ),
    "c4-reference-random-forest": (
        "joblib",
        "random_forest",
    ),
    "c4-reference-xgboost": (
        "ubjson",
        "random_forest",
    ),
    "c4-reference-mlp": (
        "joblib",
        "logistic_regression",
    ),
}


class ReferenceInferenceError(ValueError):
    """Base error for reference inference."""


class InvalidReferenceInputError(ReferenceInferenceError):
    """Input is incompatible with the reference feature schema."""


class InvalidReferenceOutputError(ReferenceInferenceError):
    """Model returned an invalid numerical output."""


def require(condition, message):
    if not condition:
        raise ReferenceInferenceError(message)


@dataclass(frozen=True)
class ReferenceInferenceResult:

    model_id: str
    model_version: str

    registry_digest: str
    model_digest: str

    preprocessing_profile: str
    preprocessing_version: str

    target_schema_id: str
    target_schema_version: str
    target_id: str
    target_name: str

    prediction_status: str
    probability: float | None

    feature_names: tuple[str, ...]
    availability_mask: tuple[int, ...]
    imputed_feature_names: tuple[str, ...]

    score_semantics: str = "probability"
    calibration_status: str = "not_evaluated"

    prediction_origin: str = "reference_model"
    data_origin: str = "synthetic"

    trained_model_executed: bool = False
    is_clinical_assessment: bool = False


class ReferenceInferenceEngine:
    """
    Offline numerical inference for verified DS11 models.

    This engine does not train models, read participant
    datasets, generate explanations or assess real people.

    Model selection is explicit. Automatic fallback
    and automatic retry are not implemented.
    """

    def __init__(
        self,
        model_id=None,
        model_version=MODEL_VERSION,
        release_dir=RELEASE_DIR,
    ):

        self._release_dir = Path(release_dir).resolve()

        require(
            model_version == MODEL_VERSION,
            "Unsupported reference model version.",
        )

        # Verify registry integrity using the independently
        # recorded Step 11 digest.
        self._registry = verify_registry(
            self._release_dir,
            expected_registry_digest=EXPECTED_REGISTRY_DIGEST,
        )

        verify_runtime(self._registry)

        if model_id is None:

            self._resolved = resolve_selected_model(
                self._release_dir,
                expected_registry_digest=EXPECTED_REGISTRY_DIGEST,
            )

        else:

            require(
                model_id in MODEL_SPECS,
                f"Unknown reference model: {model_id}",
            )

            self._resolved = resolve_model(
                self._release_dir,
                model_id,
                model_version,
                expected_registry_digest=EXPECTED_REGISTRY_DIGEST,
            )

        self._model_id = self._resolved["model_id"]
        self._model_version = self._resolved["model_version"]

        require(
            self._model_id in MODEL_SPECS,
            "Unsupported registered model.",
        )

        require(
            self._model_version == MODEL_VERSION,
            "Unexpected resolved model version.",
        )

        expected_format, expected_profile = MODEL_SPECS[
            self._model_id
        ]

        require(
            self._resolved["format"] == expected_format,
            "Unexpected model artifact format.",
        )

        require(
            self._resolved["preprocessing_profile"]
            == expected_profile,
            "Unexpected preprocessing profile.",
        )

        self._profile = expected_profile

        self._feature_config = self._read_verified_json(
            self._release_dir
            / "preprocessing"
            / "feature_config.json"
        )

        self._target_config = self._read_verified_json(
            self._release_dir
            / "preprocessing"
            / "target_config.json"
        )

        self._parameters = self._read_verified_json(
            self._resolved["preprocessing_parameters_path"]
        )

        self._model_config = self._read_verified_json(
            self._resolved["paths"]["configuration"]
        )

        self._metadata = self._read_verified_json(
            self._resolved["paths"]["metadata"]
        )

        self._definitions = tuple(
            deepcopy(self._feature_config["features"])
        )

        self._feature_names = tuple(
            feature["name"]
            for feature in self._definitions
        )

        self._validate_components()

        self._estimator = self._load_estimator()


    @property
    def model_id(self):
        return self._model_id


    @property
    def feature_names(self):
        return self._feature_names


    @property
    def feature_definitions(self):
        return deepcopy(self._definitions)


    def _read_verified_bytes(self, path):

        path = Path(path).resolve()

        require(
            path.is_relative_to(self._release_dir),
            "Artifact is outside the verified registry.",
        )

        relative_path = path.relative_to(
            self._release_dir
        ).as_posix()

        require(
            relative_path in self._registry["files"],
            "Artifact is not registered.",
        )

        record = self._registry["files"][relative_path]

        payload = path.read_bytes()

        require(
            len(payload) == record["size_bytes"],
            "Artifact size mismatch.",
        )

        actual_digest = hashlib.sha256(
            payload
        ).hexdigest()

        require(
            actual_digest == record["sha256"],
            "Artifact digest mismatch.",
        )

        return payload


    def _read_verified_json(self, path):

        payload = self._read_verified_bytes(path)

        return json.loads(
            payload.decode("utf-8-sig")
        )


    def _validate_components(self):

        require(
            len(self._feature_names) == 12
            and len(set(self._feature_names)) == 12,
            "Invalid reference feature inventory.",
        )

        require(
            self._feature_config["feature_schema_id"]
            == FEATURE_SCHEMA_ID
            and self._feature_config["feature_schema_version"]
            == FEATURE_SCHEMA_VERSION,
            "Reference feature schema mismatch.",
        )

        require(
            self._target_config["target_id"] == TARGET_ID
            and self._target_config["target_name"] == TARGET_NAME
            and self._target_config["target_schema_id"]
            == TARGET_SCHEMA_ID
            and self._target_config["target_schema_version"]
            == TARGET_SCHEMA_VERSION,
            "Reference target mismatch.",
        )

        require(
            self._parameters["feature_names"]
            == list(self._feature_names),
            "Preprocessing feature order mismatch.",
        )

        require(
            self._parameters["fit_partition"] == "train",
            "Preprocessor was not fitted on training data.",
        )

        require(
            self._parameters["parameters_digest"]
            == self._registry[
                "preprocessing_parameters_digest"
            ],
            "Preprocessing identity mismatch.",
        )

        require(
            self._parameters["preprocessing_version"]
            == "1.0.0",
            "Unsupported preprocessing version.",
        )

        require(
            self._parameters["imputation_strategy"]
            == "median",
            "Unsupported imputation strategy.",
        )

        require(
            self._parameters[
                "include_missingness_indicators"
            ] is False,
            "Unsupported missingness indicator policy.",
        )

        expected_config = {
            "model_id": self._model_id,
            "model_version": MODEL_VERSION,
            "feature_schema_id": FEATURE_SCHEMA_ID,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "target_schema_id": TARGET_SCHEMA_ID,
            "target_schema_version": TARGET_SCHEMA_VERSION,
            "target_id": TARGET_ID,
            "preprocessing_profile": self._profile,
            "training_partition": "train",
            "positive_class": 1,
            "score_semantics": "probability",
            "calibration_status": "not_evaluated",
            "prediction_origin": "reference_model",
            "data_origin": "synthetic",
            "is_clinical_assessment": False,
        }

        for key, expected in expected_config.items():

            require(
                self._model_config.get(key) == expected,
                f"Model configuration mismatch: {key}",
            )

        require(
            self._metadata["feature_names"]
            == list(self._feature_names),
            "Model feature order mismatch.",
        )

        require(
            self._metadata["model_digest"]
            == self._resolved["model_digest"],
            "Model metadata identity mismatch.",
        )

        for field in (
            "imputation_medians",
            "scaling_mean",
            "scaling_scale",
        ):

            values = np.asarray(
                self._parameters[field],
                dtype=np.float64,
            )

            require(
                values.shape == (12,)
                and np.isfinite(values).all(),
                f"Invalid preprocessing vector: {field}",
            )

        require(
            np.all(
                np.asarray(
                    self._parameters["scaling_scale"]
                ) > 0
            ),
            "Invalid scaling denominator.",
        )


    def _load_estimator(self):

        payload = self._read_verified_bytes(
            self._resolved["paths"]["model"]
        )

        if self._model_id == "c4-reference-logistic":

            parameters = json.loads(
                payload.decode("utf-8-sig")
            )

            coefficients = np.asarray(
                parameters["coefficients"],
                dtype=np.float64,
            )

            require(
                coefficients.shape == (12,)
                and np.isfinite(coefficients).all(),
                "Invalid logistic coefficients.",
            )

            require(
                math.isfinite(parameters["intercept"]),
                "Invalid logistic intercept.",
            )

            require(
                parameters["classes"] == [0, 1],
                "Unexpected logistic class ordering.",
            )

            return parameters

        if self._model_id in (
            "c4-reference-random-forest",
            "c4-reference-mlp",
        ):

            import joblib

            from sklearn.ensemble import (
                RandomForestClassifier,
            )
            from sklearn.neural_network import (
                MLPClassifier,
            )

            # Only deserialize bytes from the trusted local
            # release, after pinned integrity verification.
            estimator = joblib.load(
                io.BytesIO(payload)
            )

            expected_type = (
                RandomForestClassifier
                if self._model_id == "c4-reference-random-forest"
                else MLPClassifier
            )

            require(
                isinstance(estimator, expected_type),
                "Unexpected estimator type.",
            )

            require(
                estimator.classes_.tolist() == [0, 1],
                "Unexpected estimator class ordering.",
            )

            require(
                estimator.n_features_in_ == 12,
                "Unexpected estimator feature count.",
            )

            return estimator

        if self._model_id == "c4-reference-xgboost":

            import xgboost as xgb

            booster = xgb.Booster()

            booster.load_model(
                bytearray(payload)
            )

            booster.set_param({
                "nthread": 1,
                "device": "cpu",
            })

            require(
                booster.num_features() == 12,
                "Unexpected booster feature count.",
            )

            return booster

        raise ReferenceInferenceError(
            "No inference implementation is registered."
        )


    def _validate_input(self, feature_set):

        if not isinstance(feature_set, dict):

            raise InvalidReferenceInputError(
                "Feature set must be a dictionary."
            )

        expected = {
            "feature_schema_id": FEATURE_SCHEMA_ID,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "data_origin": "synthetic",
            "is_clinical_assessment": False,
        }

        for key, value in expected.items():

            actual = feature_set.get(key)

            if type(actual) is not type(value) or actual != value:

                raise InvalidReferenceInputError(
                    f"Incompatible feature metadata: {key}"
                )

        if feature_set.get("feature_order") != list(
            self._feature_names
        ):

            raise InvalidReferenceInputError(
                "Reference feature order mismatch."
            )

        features = feature_set.get("features")

        if not isinstance(features, list) or len(features) != 12:

            raise InvalidReferenceInputError(
                "Exactly 12 reference feature records are required."
            )

        values = []
        mask = []

        for definition, feature in zip(
            self._definitions,
            features,
            strict=True,
        ):

            if not isinstance(feature, dict):

                raise InvalidReferenceInputError(
                    "Invalid feature record."
                )

            name = definition["name"]

            if feature.get("feature_name") != name:

                raise InvalidReferenceInputError(
                    f"Unexpected feature: {name}"
                )

            if feature.get("modality") != definition["modality"]:

                raise InvalidReferenceInputError(
                    f"Modality mismatch: {name}"
                )

            if feature.get("data_origin") != "synthetic":

                raise InvalidReferenceInputError(
                    f"Unsupported feature provenance: {name}"
                )

            status = feature.get("value_status")
            value = feature.get("value")

            if status == "missing":

                if value is not None:

                    raise InvalidReferenceInputError(
                        f"Missing feature must be null: {name}"
                    )

                if feature.get("unit") not in (
                    None,
                    definition["unit"],
                ):

                    raise InvalidReferenceInputError(
                        f"Missing feature unit mismatch: {name}"
                    )

                values.append(np.nan)
                mask.append(0)

                continue

            if status != "available":

                raise InvalidReferenceInputError(
                    f"Unsupported feature status: {name}"
                )

            if feature.get("unit") != definition["unit"]:

                raise InvalidReferenceInputError(
                    f"Feature unit mismatch: {name}"
                )

            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
            ):

                raise InvalidReferenceInputError(
                    f"Invalid numeric value: {name}"
                )

            if not (
                definition["minimum"]
                <= value
                <= definition["maximum"]
            ):

                raise InvalidReferenceInputError(
                    f"Feature outside permitted range: {name}"
                )

            values.append(float(value))
            mask.append(1)

        return (
            np.asarray(values, dtype=np.float64),
            tuple(mask),
        )


    def _transform(self, values):

        medians = np.asarray(
            self._parameters["imputation_medians"],
            dtype=np.float64,
        )

        transformed = np.where(
            np.isnan(values),
            medians,
            values,
        )

        if self._profile == "logistic_regression":

            mean = np.asarray(
                self._parameters["scaling_mean"]
            )

            scale = np.asarray(
                self._parameters["scaling_scale"]
            )

            transformed = (
                transformed - mean
            ) / scale

        require(
            transformed.shape == (12,)
            and np.isfinite(transformed).all(),
            "Invalid transformed inference vector.",
        )

        return transformed.reshape(1, 12)


    def _predict_probability(self, matrix):

        if self._model_id == "c4-reference-logistic":

            coefficients = np.asarray(
                self._estimator["coefficients"],
                dtype=np.float64,
            )

            logits = (
                matrix @ coefficients
                + self._estimator["intercept"]
            )

            output = expit(logits)

        elif self._model_id in (
            "c4-reference-random-forest",
            "c4-reference-mlp",
        ):

            output = self._estimator.predict_proba(
                matrix
            )[:, 1]

        elif self._model_id == "c4-reference-xgboost":

            output = self._estimator.inplace_predict(
                matrix
            )

        else:

            raise ReferenceInferenceError(
                "Unsupported inference model."
            )

        output = np.asarray(output)

        if (
            output.shape != (1,)
            or not np.isfinite(output).all()
        ):

            raise InvalidReferenceOutputError(
                "Invalid probability output shape or value."
            )

        probability = float(output[0])

        if not 0.0 <= probability <= 1.0:

            raise InvalidReferenceOutputError(
                "Probability outside permitted range."
            )

        return probability


    def predict(self, feature_set):

        values, mask = self._validate_input(
            feature_set
        )

        probability = None
        status = "insufficient_input"

        executed = False
        imputed_names = ()

        # Reject all-missing input before imputation
        # and before numerical model execution.
        if any(mask):

            matrix = self._transform(values)

            probability = self._predict_probability(
                matrix
            )

            status = "generated"
            executed = True

            imputed_names = tuple(
                name
                for name, available in zip(
                    self._feature_names,
                    mask,
                    strict=True,
                )
                if not available
            )

        return ReferenceInferenceResult(
            model_id=self._model_id,
            model_version=self._model_version,
            registry_digest=self._resolved["registry_digest"],
            model_digest=self._resolved["model_digest"],
            preprocessing_profile=self._profile,
            preprocessing_version=self._parameters[
                "preprocessing_version"
            ],
            target_schema_id=TARGET_SCHEMA_ID,
            target_schema_version=TARGET_SCHEMA_VERSION,
            target_id=TARGET_ID,
            target_name=TARGET_NAME,
            prediction_status=status,
            probability=probability,
            feature_names=self._feature_names,
            availability_mask=mask,
            imputed_feature_names=imputed_names,
            trained_model_executed=executed,
        )