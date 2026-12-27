from __future__ import annotations

import hashlib
import json
import sys

from dataclasses import asdict
from datetime import timedelta
from pathlib import Path


MODEL_SCRIPT_DIR = (
    Path(__file__).resolve().parents[1]
    / "modeling"
)

if str(MODEL_SCRIPT_DIR) not in sys.path:

    sys.path.insert(0, str(MODEL_SCRIPT_DIR))


from reference_inference import (
    MODEL_VERSION,
    RELEASE_DIR,
    FEATURE_SCHEMA_ID,
    FEATURE_SCHEMA_VERSION,
    ReferenceInferenceEngine,
    InvalidReferenceInputError,
    ReferenceInferenceError,
)

from prediction_provider import (
    PredictionProvider,
    PredictionRequest,
    PredictionResponse,
    ProviderDescriptor,
    ProviderConfigurationError,
    ProviderUnavailableError,
    ProviderExecutionError,
    InvalidPredictionRequestError,
    validate_prediction_request,
)

from validate_prediction_contract import (
    build_input_information,
)

from validate_observation_contract import (
    parse_datetime,
)


INTERFACE_VERSION = (
    "reference-prediction-provider-v1.0.0"
)

PROVIDER_VERSION = "1.0.0"

PREPROCESSING_ID = "c4-reference-preprocessor"

SUPPORTED_EXECUTION_MODES = (
    "standalone",
)

MODEL_FAMILIES = {
    "c4-reference-logistic": "linear",
    "c4-reference-random-forest": "tree",
    "c4-reference-xgboost": "tree",
    "c4-reference-mlp": "neural_network",
}


def stable_digest(value):

    serialized = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


class ReferencePredictionProvider(PredictionProvider):
    """
    Canonical prediction provider backed by a verified
    reference inference engine.

    Only trusted synthetic research fixtures are supported.

    Model selection is explicit. If no model is specified
    during construction, the verified provisional registry
    selection is used.

    No automatic model fallback is performed.
    """

    def __init__(
        self,
        model_id=None,
        model_version=MODEL_VERSION,
        release_dir=RELEASE_DIR,
        available=True,
    ):

        if type(available) is not bool:

            raise ProviderConfigurationError(
                "Availability must be a boolean."
            )

        try:

            self._engine = ReferenceInferenceEngine(
                model_id=model_id,
                model_version=model_version,
                release_dir=release_dir,
            )

        except Exception as error:

            raise ProviderConfigurationError(
                "Reference model initialization failed: "
                f"{type(error).__name__}: {error}"
            ) from error

        self._model_id = self._engine.model_id

        self._provider_id = (
            f"{self._model_id}-provider"
        )

        self._available = available

        # Successful provider requests, including
        # insufficient-input outcomes.
        self.execution_count = 0

        # Successful numerical model executions only.
        self.trained_model_execution_count = 0


    @property
    def model_id(self):

        return self._model_id


    @property
    def feature_names(self):

        return self._engine.feature_names


    @property
    def feature_definitions(self):

        return self._engine.feature_definitions


    def describe(self) -> ProviderDescriptor:

        return ProviderDescriptor(
            provider_id=self._provider_id,
            provider_version=PROVIDER_VERSION,
            prediction_origin="reference_model",
            supported_execution_modes=(
                SUPPORTED_EXECUTION_MODES
            ),
        )


    def is_available(self) -> bool:

        """
        Availability of the initialized, verified,
        in-memory inference engine.

        This method does not reload model artifacts or
        revalidate explanation prerequisites.
        """

        return self._available


    def _validate_reference_request(self, request):

        errors = validate_prediction_request(
            request,
            self.describe(),
        )

        if errors:

            raise InvalidPredictionRequestError(
                "; ".join(errors)
            )

        observation = request.observation
        feature_set = request.feature_set

        if (
            observation["data_origin"] != "synthetic"
            or feature_set["data_origin"] != "synthetic"
        ):

            raise InvalidPredictionRequestError(
                "Reference predictions require synthetic data."
            )

        if any(
            evidence["data_origin"] != "synthetic"
            for evidence in observation["evidence"]
        ):

            raise InvalidPredictionRequestError(
                "Non-synthetic evidence is unsupported."
            )

        if (
            feature_set["feature_schema_id"]
            != FEATURE_SCHEMA_ID
            or feature_set["feature_schema_version"]
            != FEATURE_SCHEMA_VERSION
        ):

            raise InvalidPredictionRequestError(
                "Incompatible reference feature schema."
            )

        if (
            feature_set["feature_order"]
            != list(self.feature_names)
        ):

            raise InvalidPredictionRequestError(
                "Reference feature order mismatch."
            )

        for feature in feature_set["features"]:

            if feature["data_origin"] != "synthetic":

                raise InvalidPredictionRequestError(
                    "Non-synthetic feature is unsupported."
                )

            if (
                feature["extraction_method"]
                != "synthetic_fixture"
            ):

                raise InvalidPredictionRequestError(
                    "Only trusted synthetic fixture "
                    "extraction is currently supported."
                )

            if (
                feature["value_status"] == "available"
                and feature["extraction_status"] != "simulated"
            ):

                raise InvalidPredictionRequestError(
                    "Available reference fixture features "
                    "must declare simulated extraction."
                )


    def _build_prediction_id(
        self,
        request,
        inference,
    ):

        identity = {
            "interface_version": INTERFACE_VERSION,
            "provider_id": self._provider_id,
            "provider_version": PROVIDER_VERSION,
            "execution_mode": request.execution_mode,
            "observation": request.observation,
            "feature_set": request.feature_set,
            "inference": asdict(inference),
        }

        return (
            "REF-PRD-"
            + stable_digest(identity)[:32]
        )


    def _build_capability(self, inference):

        capability = {
            "contract_version":
                "model-capability-v1.0.0",

            "model_information": {
                "model_id": inference.model_id,
                "model_version": inference.model_version,
                "model_family": MODEL_FAMILIES[
                    inference.model_id
                ],
                "prediction_origin": "reference_model",
                "source_component": "C4",
                "is_trained_model": True,
            },

            "input_information": {
                "feature_schema_id": FEATURE_SCHEMA_ID,
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "feature_names": list(
                    inference.feature_names
                ),
                "preprocessing_id": PREPROCESSING_ID,
                "preprocessing_version":
                    inference.preprocessing_version,
            },

            "output_information": {
                "supported_score_semantics": [
                    "probability"
                ],
            },

            "capabilities": {
                "prediction_callable_available": False,
                "model_object_available": False,
                "feature_metadata_available": True,
                "preprocessing_available": True,
                "background_data_available": False,
                "reference_data_available": False,
            },

            # No explainer-specific runtime interface has
            # been exposed or verified at this stage.
            "supported_explanation_methods": [],

            "verification_status":
                "not_runtime_verified",

            "is_clinical_assessment": False,
        }

        identity = {
            "provider_id": self._provider_id,
            "provider_version": PROVIDER_VERSION,
            "registry_digest": inference.registry_digest,
            "model_digest": inference.model_digest,
            "capability": capability,
        }

        capability["capability_id"] = (
            "REF-CAP-"
            + stable_digest(identity)[:32]
        )

        return capability


    def _build_prediction(
        self,
        request,
        inference,
    ):

        observation = request.observation
        feature_set = request.feature_set

        generated = (
            inference.prediction_status == "generated"
        )

        if generated:

            # Deterministic logical benchmark timestamp.
            # This is not measured wall-clock latency.
            generated_at = (
                parse_datetime(
                    feature_set["feature_set_generated_at"]
                )
                + timedelta(seconds=1)
            ).isoformat()

            failure_reason = None

        else:

            generated_at = None

            failure_reason = "insufficient_features"

        return {
            "contract_version": "prediction-v1.0.0",

            "prediction_id": self._build_prediction_id(
                request,
                inference,
            ),

            "observation_id":
                observation["observation_id"],

            "participant_id":
                observation["participant_id"],

            "feature_set_id":
                feature_set["feature_set_id"],

            "feature_schema_id":
                FEATURE_SCHEMA_ID,

            "feature_schema_version":
                FEATURE_SCHEMA_VERSION,

            "window_start":
                observation["window_start"],

            "window_end":
                observation["window_end"],

            "prediction_cutoff":
                observation["prediction_cutoff"],

            "prediction_generated_at":
                generated_at,

            "prediction_status":
                inference.prediction_status,

            "prediction_origin":
                "reference_model",

            "execution_mode":
                request.execution_mode,

            "target_schema_id":
                inference.target_schema_id,

            "target_schema_version":
                inference.target_schema_version,

            "scores": [
                {
                    "target_id":
                        inference.target_id,

                    "target_name":
                        inference.target_name,

                    "score_semantics":
                        inference.score_semantics,

                    "value":
                        inference.probability,

                    "calibration_status":
                        inference.calibration_status,

                    "uncertainty": {
                        "status": "not_estimated",
                        "method": None,
                        "lower_bound": None,
                        "upper_bound": None,
                        "confidence_level": None,
                    },
                }
            ],

            "model_information": {
                "provider_id": self._provider_id,
                "source_component": "C4",
                "model_id": inference.model_id,
                "model_version": inference.model_version,
                "is_trained_model": True,
                "preprocessing_version":
                    inference.preprocessing_version,
            },

            "input_information": build_input_information(
                feature_set
            ),

            "failure_reason": failure_reason,

            "data_origin": "synthetic",

            "is_clinical_assessment": False,
        }


    def predict(
        self,
        request: PredictionRequest,
    ) -> PredictionResponse:

        self._validate_reference_request(
            request
        )

        if not self.is_available():

            raise ProviderUnavailableError(
                "Reference provider is unavailable."
            )

        try:

            inference = self._engine.predict(
                request.feature_set
            )

        except InvalidReferenceInputError as error:

            raise InvalidPredictionRequestError(
                str(error)
            ) from error

        except ReferenceInferenceError as error:

            raise ProviderExecutionError(
                f"Reference inference failed: {error}"
            ) from error

        input_information = build_input_information(
            request.feature_set
        )

        if list(inference.availability_mask) != (
            input_information["feature_availability_mask"]
        ):

            raise ProviderExecutionError(
                "Inference availability mask mismatch."
            )

        if inference.prediction_status not in (
            "generated",
            "insufficient_input",
        ):

            raise ProviderExecutionError(
                "Unexpected inference status."
            )

        generated = (
            inference.prediction_status == "generated"
        )

        if (
            generated
            != inference.trained_model_executed
        ):

            raise ProviderExecutionError(
                "Inconsistent trained-model execution state."
            )

        response = PredictionResponse(
            request_id=request.request_id,
            provider_id=self._provider_id,
            prediction=self._build_prediction(
                request,
                inference,
            ),
            model_capability=self._build_capability(
                inference
            ),
        )

        self.execution_count += 1

        if inference.trained_model_executed:

            self.trained_model_execution_count += 1

        return response