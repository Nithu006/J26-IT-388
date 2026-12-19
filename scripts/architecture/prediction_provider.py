
from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from validate_feature_contract import (
    validate_feature_set,
)

from validate_prediction_contract import (
    validate_prediction,
)

from validate_model_capability import (
    validate_model_capability,
)

from validate_explanation_contract import (
    validate_model_alignment,
)


INTERFACE_VERSION = "prediction-provider-v1.0.0"

SUPPORTED_EXECUTION_MODES = (
    "standalone",
    "hybrid",
    "integrated",
)

SUPPORTED_PREDICTION_ORIGINS = (
    "simulated",
    "reference_model",
    "external_model",
)


class PredictionProviderError(Exception):
    """Base exception for prediction provider failures."""


class ProviderConfigurationError(PredictionProviderError):
    """Invalid provider configuration."""


class InvalidPredictionRequestError(PredictionProviderError):
    """Invalid prediction request."""


class ProviderUnavailableError(PredictionProviderError):
    """Selected provider is unavailable."""


class ProviderExecutionError(PredictionProviderError):
    """Provider execution failed."""


class InvalidPredictionResponseError(PredictionProviderError):
    """Provider returned an invalid response."""


@dataclass(frozen=True)
class PredictionRequest:
    """
    Standardized input to a prediction provider.

    Nested dictionaries remain mutable, so the execution
    boundary creates defensive copies.
    """

    request_id: str
    execution_mode: str
    observation: dict[str, Any]
    feature_set: dict[str, Any]


@dataclass(frozen=True)
class PredictionResponse:
    """
    Standardized output from a prediction provider.

    Prediction and model capability records must satisfy
    their existing canonical contracts.
    """

    request_id: str
    provider_id: str
    prediction: dict[str, Any]
    model_capability: dict[str, Any]


@dataclass(frozen=True)
class ProviderDescriptor:
    """
    Provider identity and declared execution support.

    This metadata does not prove runtime model access.
    """

    provider_id: str
    provider_version: str
    prediction_origin: str
    supported_execution_modes: tuple[str, ...]


class PredictionProvider(ABC):
    """
    Common interface for all Component 4 prediction sources.

    Implementations must declare their identity and
    explicitly report availability.
    """

    @abstractmethod
    def describe(self) -> ProviderDescriptor:
        """Return provider identity and supported modes."""
        raise NotImplementedError

    @abstractmethod
    def is_available(self) -> bool:
        """Return the provider's current availability."""
        raise NotImplementedError

    @abstractmethod
    def predict(
        self,
        request: PredictionRequest,
    ) -> PredictionResponse:
        """
        Execute a prediction request.

        Implementations must not silently switch to
        another prediction source.
        """
        raise NotImplementedError


def is_non_empty_string(value: Any) -> bool:

    return (
        isinstance(value, str)
        and bool(value.strip())
    )


def validate_provider_descriptor(
    descriptor: ProviderDescriptor,
) -> list[str]:

    errors = []

    if not isinstance(
        descriptor,
        ProviderDescriptor,
    ):
        return [
            "Provider descriptor has an invalid type."
        ]

    if not is_non_empty_string(
        descriptor.provider_id
    ):
        errors.append(
            "Provider ID must be a non-empty string."
        )

    if not is_non_empty_string(
        descriptor.provider_version
    ):
        errors.append(
            "Provider version must be a non-empty string."
        )

    if (
        descriptor.prediction_origin
        not in SUPPORTED_PREDICTION_ORIGINS
    ):
        errors.append(
            "Unsupported provider prediction origin."
        )

    modes = descriptor.supported_execution_modes

    if not isinstance(modes, tuple):

        errors.append(
            "Supported execution modes must be a tuple."
        )

        return errors

    if not modes:
        errors.append(
            "At least one execution mode is required."
        )

    if any(
        not isinstance(mode, str)
        or mode not in SUPPORTED_EXECUTION_MODES
        for mode in modes
    ):

        errors.append(
            "Provider declares an unsupported execution mode."
        )

        return errors

    if len(modes) != len(set(modes)):
        errors.append(
            "Duplicate execution modes are not allowed."
        )

    if descriptor.prediction_origin == "external_model":

        if "standalone" in modes:
            errors.append(
                "External model providers cannot "
                "declare standalone mode."
            )

    elif descriptor.prediction_origin in {
        "simulated",
        "reference_model",
    }:

        if "integrated" in modes:
            errors.append(
                "Simulated and reference model providers "
                "cannot declare integrated mode."
            )

    return errors


def validate_prediction_request(
    request: PredictionRequest,
    descriptor: ProviderDescriptor,
) -> list[str]:

    errors = validate_provider_descriptor(
        descriptor
    )

    if errors:
        return errors

    if not isinstance(
        request,
        PredictionRequest,
    ):
        return [
            "Prediction request has an invalid type."
        ]

    if not is_non_empty_string(
        request.request_id
    ):
        errors.append(
            "Request ID must be a non-empty string."
        )

    if (
        request.execution_mode
        not in SUPPORTED_EXECUTION_MODES
    ):
        errors.append(
            "Unsupported request execution mode."
        )

    elif (
        request.execution_mode
        not in descriptor.supported_execution_modes
    ):
        errors.append(
            "Provider does not support "
            "the requested execution mode."
        )

    if not isinstance(
        request.observation,
        dict,
    ):
        errors.append(
            "Observation must be a dictionary."
        )

    if not isinstance(
        request.feature_set,
        dict,
    ):
        errors.append(
            "Feature set must be a dictionary."
        )

    if errors:
        return errors

    feature_errors = validate_feature_set(
        request.feature_set,
        request.observation,
    )

    if feature_errors:
        return [
            f"Feature contract: {error}"
            for error in feature_errors
        ]

    observation = request.observation
    feature_set = request.feature_set

    if request.execution_mode == "standalone":

        if observation["data_origin"] != "synthetic":
            errors.append(
                "Current standalone contract requires "
                "synthetic observation data."
            )

    if descriptor.prediction_origin == "simulated":

        if feature_set["data_origin"] != "synthetic":
            errors.append(
                "Simulated providers require "
                "synthetic feature data."
            )

    if request.execution_mode == "integrated":

        if observation["data_origin"] != "external":
            errors.append(
                "Integrated mode requires "
                "external observation data."
            )

        if feature_set["data_origin"] != "external":
            errors.append(
                "Integrated mode requires "
                "external feature data."
            )

        if any(
            feature["extraction_status"] == "simulated"
            for feature in feature_set["features"]
        ):
            errors.append(
                "Integrated mode cannot use "
                "simulated feature extraction."
            )

    # All-missing feature sets are not rejected here.
    # A provider may return a valid insufficient_input
    # prediction according to the prediction contract.

    return errors


def validate_prediction_response(
    response: PredictionResponse,
    request: PredictionRequest,
    descriptor: ProviderDescriptor,
) -> list[str]:

    errors = validate_prediction_request(
        request,
        descriptor,
    )

    if errors:
        return [
            f"Request validation: {error}"
            for error in errors
        ]

    if not isinstance(
        response,
        PredictionResponse,
    ):
        return [
            "Prediction response has an invalid type."
        ]

    if response.request_id != request.request_id:
        errors.append(
            "Response request ID mismatch."
        )

    if response.provider_id != descriptor.provider_id:
        errors.append(
            "Response provider ID mismatch."
        )

    if not isinstance(
        response.prediction,
        dict,
    ):
        errors.append(
            "Prediction must be a dictionary."
        )

    if not isinstance(
        response.model_capability,
        dict,
    ):
        errors.append(
            "Model capability must be a dictionary."
        )

    if errors:
        return errors

    prediction = response.prediction
    capability = response.model_capability

    prediction_errors = validate_prediction(
        prediction,
        request.feature_set,
        request.observation,
    )

    if prediction_errors:
        errors.extend([
            f"Prediction contract: {error}"
            for error in prediction_errors
        ])

    capability_errors = validate_model_capability(
        capability
    )

    if capability_errors:
        errors.extend([
            f"Capability contract: {error}"
            for error in capability_errors
        ])

    if errors:
        return errors

    if (
        prediction["model_information"]["provider_id"]
        != descriptor.provider_id
    ):
        errors.append(
            "Prediction model provider ID mismatch."
        )

    if (
        prediction["execution_mode"]
        != request.execution_mode
    ):
        errors.append(
            "Prediction execution mode mismatch."
        )

    if (
        prediction["prediction_origin"]
        != descriptor.prediction_origin
    ):
        errors.append(
            "Prediction origin differs from "
            "the selected provider origin."
        )

    errors.extend(
        validate_model_alignment(
            prediction,
            request.feature_set,
            capability,
        )
    )

    return errors


def execute_prediction(
    provider: PredictionProvider,
    request: PredictionRequest,
) -> PredictionResponse:
    """
    Execute exactly one selected provider.

    No automatic provider selection, retry or fallback
    is performed by this execution boundary.
    """

    if not isinstance(
        provider,
        PredictionProvider,
    ):
        raise ProviderConfigurationError(
            "Provider must implement PredictionProvider."
        )

    try:

        descriptor = provider.describe()

    except Exception as error:

        raise ProviderConfigurationError(
            "Provider description could not be obtained."
        ) from error

    descriptor_errors = validate_provider_descriptor(
        descriptor
    )

    if descriptor_errors:

        raise ProviderConfigurationError(
            "; ".join(descriptor_errors)
        )

    if not isinstance(
        request,
        PredictionRequest,
    ):

        raise InvalidPredictionRequestError(
            "Prediction request has an invalid type."
        )

    # Preserve a stable input snapshot for validation.

    original_request = deepcopy(request)

    request_errors = validate_prediction_request(
        original_request,
        descriptor,
    )

    if request_errors:

        raise InvalidPredictionRequestError(
            "; ".join(request_errors)
        )

    try:

        available = provider.is_available()

    except Exception as error:

        raise ProviderUnavailableError(
            "Provider availability check failed."
        ) from error

    if type(available) is not bool:

        raise ProviderConfigurationError(
            "Provider availability must be a boolean."
        )

    if not available:

        raise ProviderUnavailableError(
            f"Provider unavailable: {descriptor.provider_id}"
        )

    # The provider receives a separate copy so that
    # input mutation cannot modify the caller's records.

    provider_request = deepcopy(
        original_request
    )

    try:

        response = provider.predict(
            provider_request
        )

    except PredictionProviderError:
        raise

    except Exception as error:

        raise ProviderExecutionError(
            f"Provider execution failed: "
            f"{descriptor.provider_id}"
        ) from error

    if provider_request != original_request:

        raise InvalidPredictionResponseError(
            "Provider modified its input request."
        )

    response_errors = validate_prediction_response(
        response,
        original_request,
        descriptor,
    )

    if response_errors:

        raise InvalidPredictionResponseError(
            "; ".join(response_errors)
        )

    # Prevent subsequent provider-side mutations
    # from modifying the returned response.

    return deepcopy(response)
