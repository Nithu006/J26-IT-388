
from __future__ import annotations

import sys

from copy import deepcopy

from prediction_provider import (
    INTERFACE_VERSION,
    PredictionProvider,
    PredictionRequest,
    PredictionResponse,
    ProviderDescriptor,
    execute_prediction,
)

from validate_prediction_contract import (
    EXAMPLE_PATH as PREDICTION_EXAMPLE_PATH,
    FEATURE_EXAMPLE_PATH,
    OBSERVATION_EXAMPLE_PATH,
    load_json,
)

from validate_model_capability import (
    EXAMPLE_PATH as CAPABILITY_EXAMPLE_PATH,
)


class ValidationFixtureProvider(PredictionProvider):
    """
    Validation-only provider.

    Returns existing synthetic contract fixtures.
    Does not calculate prediction scores or execute
    a trained model.

    This is not the production mock provider.
    """

    def __init__(
        self,
        prediction,
        capability,
    ):

        self._prediction = deepcopy(
            prediction
        )

        self._capability = deepcopy(
            capability
        )

        self.execution_count = 0

    def describe(self) -> ProviderDescriptor:

        return ProviderDescriptor(
            provider_id=self._prediction[
                "model_information"
            ]["provider_id"],
            provider_version="fixture-v1.0.0",
            prediction_origin="simulated",
            supported_execution_modes=(
                "standalone",
            ),
        )

    def is_available(self) -> bool:

        return True

    def predict(
        self,
        request: PredictionRequest,
    ) -> PredictionResponse:

        self.execution_count += 1

        return PredictionResponse(
            request_id=request.request_id,
            provider_id=self.describe().provider_id,
            prediction=deepcopy(
                self._prediction
            ),
            model_capability=deepcopy(
                self._capability
            ),
        )


def main():

    print("=" * 60)
    print("C4 - PREDICTION PROVIDER INTERFACE VALIDATION")
    print("=" * 60)

    try:

        observation = load_json(
            OBSERVATION_EXAMPLE_PATH
        )

        feature_set = load_json(
            FEATURE_EXAMPLE_PATH
        )

        prediction = load_json(
            PREDICTION_EXAMPLE_PATH
        )

        capability = load_json(
            CAPABILITY_EXAMPLE_PATH
        )

        request = PredictionRequest(
            request_id="EXAMPLE-REQ001",
            execution_mode="standalone",
            observation=observation,
            feature_set=feature_set,
        )

        provider = ValidationFixtureProvider(
            prediction,
            capability,
        )

        original_request = deepcopy(
            request
        )

        response = execute_prediction(
            provider,
            request,
        )

        if request != original_request:

            raise ValueError(
                "Original request was modified."
            )

        if provider.execution_count != 1:

            raise ValueError(
                "Expected exactly one provider execution."
            )

    except Exception as error:

        print(
            f"\nVALIDATION FAILED: {error}"
        )

        return 1

    prediction = response.prediction

    print("\nVALIDATION PASSED")

    print(
        "Interface version:",
        INTERFACE_VERSION,
    )

    print(
        "Request ID:",
        response.request_id,
    )

    print(
        "Provider ID:",
        response.provider_id,
    )

    print(
        "Provider version:",
        provider.describe().provider_version,
    )

    print(
        "Execution mode:",
        prediction["execution_mode"],
    )

    print(
        "Prediction ID:",
        prediction["prediction_id"],
    )

    print(
        "Prediction origin:",
        prediction["prediction_origin"],
    )

    print(
        "Prediction status:",
        prediction["prediction_status"],
    )

    print(
        "Capability ID:",
        response.model_capability["capability_id"],
    )

    for score in prediction["scores"]:

        print(
            f"Target {score['target_id']}: "
            f"{score['value']} "
            f"({score['score_semantics']})"
        )

    print(
        "Provider executions:",
        provider.execution_count,
    )

    print("Request validation: PASSED")
    print("Response validation: PASSED")
    print("Model alignment: PASSED")
    print("Input preservation: PASSED")
    print("Automatic fallback: not implemented")
    print("Prediction calculation: not performed")
    print("Trained model execution: false")
    print("Clinical assessment: false")

    return 0


if __name__ == "__main__":
    sys.exit(main())
