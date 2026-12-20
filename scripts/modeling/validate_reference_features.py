
import hashlib
import sys

from copy import deepcopy

from reference_features import (
    DS10_PATH,
    load_config,
    validate_config,
    get_feature_order,
    validate_feature_values,
    build_ordered_vector,
    inspect_ds10,
    make_example_feature_values,
    InvalidFeatureInputError,
)


def require(condition, message):

    if not condition:

        raise AssertionError(message)


def file_digest(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    print("=" * 65)
    print("C4 - REFERENCE FEATURE VALIDATION")
    print("=" * 65)

    try:

        before_digest = file_digest(
            DS10_PATH
        )

        config = load_config()

        require(
            validate_config(config) == [],
            "Invalid configuration.",
        )

        print("Feature configuration: PASSED")

        inspection = inspect_ds10(
            config=config
        )

        require(
            inspection["inventory_matches"],
            f"DS10 inventory mismatch: {inspection}",
        )

        require(
            inspection["record_count"] == 3600,
            "Unexpected DS10 record count.",
        )

        print("DS10 field inventory: PASSED")

        require(
            not inspection[
                "supervised_training_eligible"
            ]
            and inspection[
                "eligible_model_features"
            ] == [],
            "DS10 incorrectly approved.",
        )

        print("DS10 training exclusion: PASSED")

        names = get_feature_order(config)

        require(
            len(names) == 12
            and len(set(names)) == 12,
            "Incorrect feature order.",
        )

        print("Feature allowlist: PASSED")

        values = make_example_feature_values(
            config
        )

        original = deepcopy(values)

        vector = build_ordered_vector(
            values,
            config,
        )

        require(
            vector["feature_names"] == names
            and vector[
                "available_feature_count"
            ] == 12,
            "Incorrect complete vector.",
        )

        print("Complete feature vector: PASSED")

        reversed_values = dict(
            reversed(list(values.items()))
        )

        require(
            build_ordered_vector(
                reversed_values,
                config,
            ) == vector,
            "Input key order changed output.",
        )

        print("Deterministic feature order: PASSED")

        partial = deepcopy(values)

        for definition in config["features"]:

            if definition["modality"] == "image":

                partial[
                    definition["name"]
                ] = None

        partial_vector = build_ordered_vector(
            partial,
            config,
        )

        require(
            partial_vector[
                "available_feature_count"
            ] == 8
            and partial_vector[
                "missing_feature_count"
            ] == 4
            and partial_vector[
                "available_modalities"
            ] == ["text", "behavior"],
            "Incorrect partial vector.",
        )

        print("Partial modality handling: PASSED")

        missing = {
            name: None
            for name in names
        }

        missing_vector = build_ordered_vector(
            missing,
            config,
        )

        require(
            missing_vector["input_status"]
            == "insufficient_input",
            "All-missing input incorrectly accepted.",
        )

        print("Complete feature unavailability: PASSED")

        prohibited = [
            "target_label",
            "label_value",
            "synthetic_reference_state",
            "reference_state",
            "simulated_score",
            "scenario_name",
            "participant_id",
            "split",
            "score_change",
            "future_score",
            "label_provenance",
        ]

        for field in prohibited:

            invalid = {
                **values,
                field: 0.65,
            }

            try:

                build_ordered_vector(
                    invalid,
                    config,
                )

            except InvalidFeatureInputError:

                continue

            raise AssertionError(
                f"Prohibited field accepted: {field}"
            )

        print("Prohibited feature rejection: PASSED")

        for invalid_value in [
            True,
            "0.5",
            float("nan"),
            float("inf"),
            2.0,
            -2.0,
        ]:

            invalid = {
                **values,
                "text_sentiment_score":
                    invalid_value,
            }

            require(
                bool(
                    validate_feature_values(
                        invalid,
                        config,
                    )
                ),
                "Invalid numeric value accepted.",
            )

        print("Numerical range validation: PASSED")

        require(
            values == original,
            "Feature input was modified.",
        )

        print("Input preservation: PASSED")

        require(
            file_digest(DS10_PATH)
            == before_digest,
            "DS10 file was modified.",
        )

        print("DS10 asset preservation: PASSED")

        print("\nVALIDATION PASSED")

        print(
            "DS10 records inspected:",
            inspection["record_count"],
        )

        print(
            "DS10 observed fields:",
            inspection["observed_field_count"],
        )

        print(
            "DS10 eligible model features:",
            len(
                inspection[
                    "eligible_model_features"
                ]
            ),
        )

        print(
            "DS10 training suitability:",
            inspection["decision"],
        )

        print("Proposed benchmark: DS11")
        print("Proposed numerical features:", len(names))
        print("Text features: 4")
        print("Image features: 4")
        print("Behavioral features: 4")
        print("DS11 generation: NOT PERFORMED")
        print("Model training: NOT PERFORMED")
        print("Generator-level leakage: NOT EVALUATED")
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
