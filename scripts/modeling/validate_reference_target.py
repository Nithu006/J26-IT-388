
import sys

from copy import deepcopy

from reference_target import (
    load_config,
    validate_config,
    derive_binary_label,
    build_label_record,
    validate_label_record,
    InvalidLabelSourceError,
)


def require(condition, message):

    if not condition:

        raise AssertionError(message)


def main():

    print("=" * 65)
    print("C4 - REFERENCE TARGET VALIDATION")
    print("=" * 65)

    try:

        config = load_config()

        original_config = deepcopy(config)

        require(
            validate_config(config) == [],
            "Invalid target configuration.",
        )

        print("Target configuration: PASSED")

        cases = [
            (0.0, 0),
            (0.25, 0),
            (0.599999, 0),
            (0.60, 1),
            (0.75, 1),
            (1.0, 1),
            (None, None),
        ]

        for state, expected in cases:

            actual = derive_binary_label(
                state,
                config,
            )

            require(
                actual == expected,
                f"Unexpected label: {state}",
            )

        print("Label boundary validation: PASSED")

        invalid_states = [
            -0.01,
            1.01,
            True,
            False,
            "0.60",
            float("nan"),
            float("inf"),
        ]

        for state in invalid_states:

            try:

                derive_binary_label(
                    state,
                    config,
                )

            except InvalidLabelSourceError:

                continue

            raise AssertionError(
                f"Invalid state accepted: {state}"
            )

        print("Invalid label source rejection: PASSED")

        inputs = {
            "participant_id": "TEST-REF-P001",
            "observation_id": "TEST-REF-OBS001",
            "reference_state": 0.65,
            "source_record_id": "TEST-REF-STATE001",
            "source_kind": "synthetic_reference_state",
            "data_origin": "synthetic",
            "config": config,
        }

        record = build_label_record(**inputs)

        require(
            validate_label_record(
                record,
                config,
            ) == [],
            "Invalid label record.",
        )

        require(
            record["label_value"] == 1,
            "Incorrect positive label.",
        )

        print("Label provenance: PASSED")

        missing = build_label_record(
            **{
                **inputs,
                "reference_state": None,
            }
        )

        require(
            missing["label_value"] is None
            and missing["label_status"] == "missing",
            "Incorrect missing-label handling.",
        )

        print("Missing label handling: PASSED")

        for source_kind in [
            "simulated_prediction",
            "model_prediction",
            "unknown",
        ]:

            try:

                build_label_record(
                    **{
                        **inputs,
                        "source_kind": source_kind,
                    }
                )

            except InvalidLabelSourceError:

                continue

            raise AssertionError(
                "Unsupported label source accepted."
            )

        print("Unsupported source rejection: PASSED")

        try:

            build_label_record(
                **{
                    **inputs,
                    "data_origin": "external",
                }
            )

        except InvalidLabelSourceError:

            pass

        else:

            raise AssertionError(
                "External data origin accepted."
            )

        print("Synthetic-only boundary: PASSED")

        modified = deepcopy(record)

        modified["label_value"] = 0

        require(
            bool(
                validate_label_record(
                    modified,
                    config,
                )
            ),
            "Modified label accepted.",
        )

        print("Label consistency validation: PASSED")

        require(
            build_label_record(**inputs) == record,
            "Non-deterministic label generation.",
        )

        require(
            config == original_config,
            "Configuration modified.",
        )

        print("Deterministic generation: PASSED")
        print("Configuration preservation: PASSED")

        print("\nVALIDATION PASSED")

        print("Target ID:", config["target_id"])

        print(
            "Target name:",
            config["target_name"],
        )

        print(
            "Learning task:",
            config["learning_task"],
        )

        print(
            "Synthetic threshold:",
            config["label_definition"][
                "positive_threshold"
            ],
        )

        print("Example label:", record["label_value"])

        print("Missing label:", missing["label_value"])

        print("Dataset suitability: PENDING")

        print("Actual dataset labels generated: 0")

        print("Model training performed: false")

        print("Clinical assessment: false")

        return 0

    except Exception as error:

        print(
            f"VALIDATION FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())
