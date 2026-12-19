
from __future__ import annotations

import sys

from copy import deepcopy
from dataclasses import replace

from prediction_provider import (
    PredictionRequest,
    execute_prediction,
)

from mock_prediction_provider import (
    MockPredictionProvider,
    load_config,
    validate_config,
)

from validate_prediction_contract import (
    FEATURE_EXAMPLE_PATH,
    OBSERVATION_EXAMPLE_PATH,
    load_json,
)

from validate_model_capability import (
    assess_explanation_methods,
)


def make_example_request():

    return PredictionRequest(
        request_id="MOCK-REQ001",
        execution_mode="standalone",
        observation=load_json(
            OBSERVATION_EXAMPLE_PATH
        ),
        feature_set=load_json(
            FEATURE_EXAMPLE_PATH
        ),
    )


def make_missing_request(
    request,
    missing_modalities=None,
):

    result = deepcopy(request)

    for feature in result.feature_set["features"]:

        if (
            missing_modalities is None
            or feature["modality"]
            in missing_modalities
        ):

            feature.update({
                "value": None,
                "value_status": "missing",
                "evidence_ids": [],
                "extraction_status": "not_computed",
                "missing_reason": "not_computed",
            })

    return replace(
        result,
        request_id=request.request_id + "-MISSING",
    )


def require(condition, message):

    if not condition:
        raise ValueError(message)


def main():

    print("=" * 60)
    print("C4 - MOCK PREDICTION PROVIDER VALIDATION")
    print("=" * 60)

    try:

        config = load_config()

        errors = validate_config(config)

        require(
            not errors,
            "; ".join(errors),
        )

        request = make_example_request()

        original_request = deepcopy(request)

        provider = MockPredictionProvider(
            scenario_name="gradual_increase",
            sequence_index=0,
            config=config,
        )

        first = execute_prediction(
            provider,
            request,
        )

        second = execute_prediction(
            provider,
            request,
        )

        require(
            first == second,
            "Deterministic execution failed.",
        )

        require(
            request == original_request,
            "Original request was modified.",
        )

        require(
            first.prediction["scores"][0]["value"]
            == config["scenarios"][
                "gradual_increase"
            ][0],
            "Unexpected simulation score.",
        )

        partial_request = make_missing_request(
            request,
            {"text", "image"},
        )

        partial = execute_prediction(
            provider,
            partial_request,
        )

        require(
            partial.prediction["prediction_status"]
            == "generated",
            "Partial input simulation failed.",
        )

        missing_request = make_missing_request(
            request
        )

        missing = execute_prediction(
            provider,
            missing_request,
        )

        require(
            missing.prediction["prediction_status"]
            == "insufficient_input",
            "All-missing input was not rejected.",
        )

        require(
            missing.prediction["scores"][0]["value"]
            is None,
            "Missing input must produce a null score.",
        )

        assessments = assess_explanation_methods(
            first.model_capability
        )

        require(
            not any(
                item["eligible"]
                for item in assessments
            ),
            "Mock provider declared actual "
            "explanation eligibility.",
        )

        scenario_count = 0

        score_count = 0

        print("\nConfigured scenarios:")

        for scenario, scores in config[
            "scenarios"
        ].items():

            observed_scores = []

            for index, expected_score in enumerate(
                scores
            ):

                scenario_provider = (
                    MockPredictionProvider(
                        scenario_name=scenario,
                        sequence_index=index,
                        config=config,
                    )
                )

                response = execute_prediction(
                    scenario_provider,
                    request,
                )

                value = response.prediction[
                    "scores"
                ][0]["value"]

                require(
                    value == expected_score,
                    f"Scenario mismatch: "
                    f"{scenario}[{index}]",
                )

                observed_scores.append(value)

                score_count += 1

            scenario_count += 1

            print(
                f"  {scenario}: {observed_scores}"
            )

        print("\nVALIDATION PASSED")

        print(
            "Provider ID:",
            provider.describe().provider_id,
        )

        print("Execution mode: standalone")
        print("Prediction origin: simulated")

        print(
            "Scenarios validated:",
            scenario_count,
        )

        print(
            "Scenario scores validated:",
            score_count,
        )

        print(
            "Generated example score:",
            first.prediction["scores"][0]["value"],
        )

        print(
            "Partial input available features:",
            partial.prediction["input_information"][
                "available_feature_count"
            ],
        )

        print(
            "All-missing prediction status:",
            missing.prediction["prediction_status"],
        )

        print(
            "All-missing score:",
            missing.prediction["scores"][0]["value"],
        )

        print("Deterministic execution: PASSED")
        print("Input preservation: PASSED")
        print("Actual explanation eligibility: 0")
        print("Trained model execution: false")
        print("Clinical assessment: false")

        return 0

    except Exception as error:

        print(
            f"\nVALIDATION FAILED: {error}"
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
