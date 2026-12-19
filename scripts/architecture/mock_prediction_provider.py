
from __future__ import annotations

import hashlib
import json
import math

from copy import deepcopy
from datetime import timedelta
from pathlib import Path

from prediction_provider import (
    PredictionProvider,
    PredictionRequest,
    PredictionResponse,
    ProviderDescriptor,
    ProviderConfigurationError,
    ProviderUnavailableError,
    InvalidPredictionRequestError,
    validate_prediction_request,
)

from validate_prediction_contract import (
    build_input_information,
)

from validate_observation_contract import (
    parse_datetime,
)


ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    ROOT_DIR
    / "configs"
    / "architecture"
    / "mock_prediction_config.json"
)

CONFIG_VERSION = "mock-prediction-v1.0.0"

SCENARIO_NAMES = {
    "gradual_increase",
    "gradual_decrease",
    "stable_low",
    "sudden_increase_recovery",
    "fluctuating",
    "persistent_elevated",
}

REQUIRED_CONFIG_FIELDS = {
    "config_version",
    "provider_id",
    "provider_version",
    "model_id",
    "model_version",
    "target_schema_id",
    "target_schema_version",
    "target_id",
    "target_name",
    "minimum_available_features",
    "scenarios",
}


def load_config(path=CONFIG_PATH):

    with Path(path).open(
        "r",
        encoding="utf-8-sig",
    ) as file:

        return json.load(file)


def validate_config(config):

    errors = []

    if not isinstance(config, dict):
        return ["Configuration must be a dictionary."]

    if set(config) != REQUIRED_CONFIG_FIELDS:
        return [
            "Configuration fields do not match "
            "the required fields."
        ]

    if config["config_version"] != CONFIG_VERSION:
        errors.append(
            "Unsupported mock configuration version."
        )

    string_fields = REQUIRED_CONFIG_FIELDS - {
        "minimum_available_features",
        "scenarios",
    }

    for field in sorted(string_fields):

        value = config[field]

        if (
            not isinstance(value, str)
            or not value.strip()
        ):
            errors.append(
                f"{field} must be a non-empty string."
            )

    for field in (
        "target_schema_version",
        "provider_version",
        "model_version",
    ):

        value = config[field]

        if isinstance(value, str):

            parts = value.split(".")

            if (
                len(parts) != 3
                or not all(
                    part.isascii() and part.isdigit()
                    for part in parts
                )
            ):
                errors.append(
                    f"{field} must use numeric "
                    "major.minor.patch format."
                )

    minimum = config["minimum_available_features"]

    if type(minimum) is not int or minimum < 1:
        errors.append(
            "Minimum available features must be "
            "a positive integer."
        )

    scenarios = config["scenarios"]

    if not isinstance(scenarios, dict):

        errors.append(
            "Scenarios must be a dictionary."
        )

        return errors

    if set(scenarios) != SCENARIO_NAMES:
        errors.append(
            "Configuration must contain all six "
            "supported scenarios."
        )

    for name, scores in scenarios.items():

        if not isinstance(scores, list) or not scores:

            errors.append(
                f"{name}: scores must be a non-empty list."
            )

            continue

        for index, score in enumerate(scores):

            if (
                type(score) not in (int, float)
                or not 0 <= score <= 1
                or not math.isfinite(score)
            ):

                errors.append(
                    f"{name}[{index}]: invalid score."
                )

    return errors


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


class MockPredictionProvider(PredictionProvider):
    """
    Deterministic synthetic scenario provider.

    This provider does not execute a trained model.
    Feature values are not used to infer risk.

    Feature availability is used only to determine
    whether a simulated output can be returned.
    """

    def __init__(
        self,
        scenario_name="gradual_increase",
        sequence_index=0,
        config=None,
        available=True,
    ):

        try:

            loaded_config = (
                load_config()
                if config is None
                else deepcopy(config)
            )

        except Exception as error:

            raise ProviderConfigurationError(
                "Mock configuration could not be loaded."
            ) from error

        errors = validate_config(loaded_config)

        if errors:

            raise ProviderConfigurationError(
                "; ".join(errors)
            )

        if (
            not isinstance(scenario_name, str)
            or scenario_name
            not in loaded_config["scenarios"]
        ):

            raise ProviderConfigurationError(
                "Unknown simulation scenario."
            )

        scores = loaded_config[
            "scenarios"
        ][scenario_name]

        if (
            type(sequence_index) is not int
            or sequence_index < 0
            or sequence_index >= len(scores)
        ):

            raise ProviderConfigurationError(
                "Sequence index is outside "
                "the configured scenario."
            )

        if type(available) is not bool:

            raise ProviderConfigurationError(
                "Availability must be a boolean."
            )

        self._config = loaded_config

        self._scenario_name = scenario_name

        self._sequence_index = sequence_index

        self._available = available

        self._config_digest = stable_digest(
            self._config
        )

        self.execution_count = 0

    def describe(self) -> ProviderDescriptor:

        return ProviderDescriptor(
            provider_id=self._config["provider_id"],
            provider_version=self._config[
                "provider_version"
            ],
            prediction_origin="simulated",
            supported_execution_modes=(
                "standalone",
            ),
        )

    def is_available(self) -> bool:

        return self._available

    def _build_prediction_id(
        self,
        request,
    ):

        identity = {
            "config_digest": self._config_digest,
            "scenario_name": self._scenario_name,
            "sequence_index": self._sequence_index,
            "execution_mode": request.execution_mode,
            "observation": request.observation,
            "feature_set": request.feature_set,
        }

        return (
            "MOCK-PRD-"
            + stable_digest(identity)[:32]
        )

    def _build_capability(
        self,
        feature_set,
    ):

        config = self._config

        capability_identity = {
            "config_digest": self._config_digest,
            "feature_schema_id": feature_set[
                "feature_schema_id"
            ],
            "feature_schema_version": feature_set[
                "feature_schema_version"
            ],
            "feature_names": feature_set[
                "feature_order"
            ],
        }

        return {
            "contract_version":
                "model-capability-v1.0.0",

            "capability_id":
                "MOCK-CAP-"
                + stable_digest(
                    capability_identity
                )[:32],

            "model_information": {
                "model_id": config["model_id"],
                "model_version": config["model_version"],
                "model_family": "simulated",
                "prediction_origin": "simulated",
                "source_component": "C4",
                "is_trained_model": False,
            },

            "input_information": {
                "feature_schema_id": feature_set[
                    "feature_schema_id"
                ],
                "feature_schema_version": feature_set[
                    "feature_schema_version"
                ],
                "feature_names": list(
                    feature_set["feature_order"]
                ),
                "preprocessing_id": None,
                "preprocessing_version": None,
            },

            "output_information": {
                "supported_score_semantics": [
                    "normalized_score"
                ],
            },

            "capabilities": {
                "prediction_callable_available": False,
                "model_object_available": False,
                "feature_metadata_available": True,
                "preprocessing_available": False,
                "background_data_available": False,
                "reference_data_available": False,
            },

            "supported_explanation_methods": [],

            "verification_status":
                "not_runtime_verified",

            "is_clinical_assessment": False,
        }

    def predict(
        self,
        request: PredictionRequest,
    ) -> PredictionResponse:

        descriptor = self.describe()

        errors = validate_prediction_request(
            request,
            descriptor,
        )

        if errors:

            raise InvalidPredictionRequestError(
                "; ".join(errors)
            )

        if not self.is_available():

            raise ProviderUnavailableError(
                "Mock provider is unavailable."
            )

        self.execution_count += 1

        config = self._config

        observation = request.observation

        feature_set = request.feature_set

        input_information = build_input_information(
            feature_set
        )

        sufficient_input = (
            input_information[
                "available_feature_count"
            ]
            >= config[
                "minimum_available_features"
            ]
        )

        if sufficient_input:

            score = config["scenarios"][
                self._scenario_name
            ][self._sequence_index]

            status = "generated"

            failure_reason = None

            # Logical simulation timestamp.
            # Not a measured wall-clock inference time.

            generated_at = (
                parse_datetime(
                    feature_set[
                        "feature_set_generated_at"
                    ]
                )
                + timedelta(seconds=1)
            ).isoformat()

        else:

            score = None

            status = "insufficient_input"

            failure_reason = "insufficient_features"

            generated_at = None

        prediction = {
            "contract_version": "prediction-v1.0.0",

            "prediction_id":
                self._build_prediction_id(request),

            "observation_id":
                observation["observation_id"],

            "participant_id":
                observation["participant_id"],

            "feature_set_id":
                feature_set["feature_set_id"],

            "feature_schema_id":
                feature_set["feature_schema_id"],

            "feature_schema_version":
                feature_set["feature_schema_version"],

            "window_start":
                observation["window_start"],

            "window_end":
                observation["window_end"],

            "prediction_cutoff":
                observation["prediction_cutoff"],

            "prediction_generated_at": generated_at,

            "prediction_status": status,

            "prediction_origin": "simulated",

            "execution_mode": request.execution_mode,

            "target_schema_id":
                config["target_schema_id"],

            "target_schema_version":
                config["target_schema_version"],

            "scores": [
                {
                    "target_id": config["target_id"],
                    "target_name": config["target_name"],
                    "score_semantics": "normalized_score",
                    "value": score,
                    "calibration_status": "not_applicable",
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
                "provider_id": descriptor.provider_id,
                "source_component": "C4",
                "model_id": config["model_id"],
                "model_version": config["model_version"],
                "is_trained_model": False,
                "preprocessing_version": None,
            },

            "input_information": input_information,

            "failure_reason": failure_reason,

            "data_origin": feature_set["data_origin"],

            "is_clinical_assessment": False,
        }

        return PredictionResponse(
            request_id=request.request_id,
            provider_id=descriptor.provider_id,
            prediction=prediction,
            model_capability=self._build_capability(
                feature_set
            ),
        )
