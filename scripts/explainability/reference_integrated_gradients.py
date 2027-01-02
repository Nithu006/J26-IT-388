from __future__ import annotations

import math
import sys
import traceback

from pathlib import Path

import numpy as np

from reference_explanation_samples import (
    digest,
    file_digest,
    read_json,
)

from reference_explanation_model import (
    ReferenceExplanationContext,
)

from reference_linear_attributions import (
    attribution_direction,
    write_attribution_artifact,
)


ROOT_DIR = Path(__file__).resolve().parents[2]

INTERFACE_VERSION = (
    "reference-integrated-gradients-v1.0.0"
)

METHOD_ID = "integrated_gradients"

MODEL_ID = "c4-reference-mlp"

ARTIFACT_PATH = (
    ROOT_DIR
    / "artifacts"
    / "explainability"
    / "reference_integrated_gradients"
    / "v1.0.0"
    / "attributions.json"
)

MODEL_REPORT_PATH = (
    ROOT_DIR
    / "reports"
    / "explainability"
    / "reference_explanation_model_report.json"
)

XAI_LOCK_PATH = (
    ROOT_DIR
    / "requirements-xai-lock.txt"
)

REGISTRY_PATH = (
    ROOT_DIR
    / "artifacts"
    / "modeling"
    / "reference_registry"
    / "v1.0.0"
    / "registry.json"
)

PREPROCESSING_RELATIVE_PATH = (
    "preprocessing/preprocessing_parameters.json"
)

FEATURE_COUNT = 12

BACKGROUND_SIZE = 64

EVALUATION_SIZE = 32

INITIAL_STEPS = 256

MAX_STEPS = 4096

COMPLETENESS_TOLERANCE = 0.001

# Post-diagnostic amendment: preserve the initial experiment cap
# and the original protocol; extend the schedule by one refinement.
INTEGRATION_SCHEDULE = (
    256,
    512,
    1024,
    2048,
    4096,
)

ORIGINAL_PROTOCOL_PATH = (
    ROOT_DIR
    / "configs"
    / "explainability"
    / "reference_explanation_protocol.json"
)

PROTOCOL_AMENDMENT_ID = "reference-ig-resolution-amendment-v1.0.0"


def protocol_amendment_record(original_protocol_file_digest):
    """Record the post-hoc resolution amendment with its evidence."""

    return {
        "amendment_id": PROTOCOL_AMENDMENT_ID,
        "amendment_type": "post_hoc_numerical_resolution",
        "original_protocol_path": (
            "configs/explainability/reference_explanation_protocol.json"
        ),
        "original_protocol_file_digest": original_protocol_file_digest,
        "original_maximum_integration_intervals": 2048,
        "amended_maximum_integration_intervals": MAX_STEPS,
        "completeness_absolute_tolerance": COMPLETENESS_TOLERANCE,
        "reason": (
            "One of 32 frozen validation observations exceeded the "
            "original numerical completeness tolerance at 2048 intervals."
        ),
        "diagnostic_evidence_source": "user_reported_validation_diagnostic",
        "diagnostic_evaluation_count": 32,
        "diagnostic_original_cap_passed": 31,
        "diagnostic_original_cap_failed": 1,
        "diagnostic_amended_cap_passed": 32,
        "diagnostic_amended_cap_failed": 0,
        "diagnostic_failing_observation_id": "DS11-P0155-W04",
        "diagnostic_error_at_original_cap": 0.0012947181694233922,
        "diagnostic_error_at_amended_cap": 1.0333955670405182e-05,
        "diagnostic_resolution_counts": {
            "256": 8,
            "512": 10,
            "1024": 9,
            "2048": 4,
            "4096": 1,
        },
        "background_samples_changed": False,
        "evaluation_samples_changed": False,
        "completeness_tolerance_changed": False,
        "integration_rule_changed": False,
        "original_protocol_overwritten": False,
    }


class IntegratedGradientsError(ValueError):
    """Integrated Gradients experiment failure."""


def require(condition, message):

    if not condition:

        raise IntegratedGradientsError(
            message
        )


def checked_numeric(
    value,
    expected_shape,
    label,
):

    array = np.asarray(value)

    require(
        array.shape == expected_shape,
        (
            f"{label}: expected shape "
            f"{expected_shape}, "
            f"received {array.shape}."
        ),
    )

    require(
        array.dtype.kind in "iuf",
        f"{label}: real numeric values required.",
    )

    result = np.array(
        array,
        dtype=np.float64,
        copy=True,
    )

    require(
        bool(np.isfinite(result).all()),
        f"{label}: non-finite values detected.",
    )

    return result


def verify_digest(
    document,
    digest_field,
):

    require(
        isinstance(document, dict),
        "Expected a JSON object.",
    )

    require(
        digest_field in document,
        f"Missing {digest_field}.",
    )

    payload = {
        key: value
        for key, value in document.items()
        if key != digest_field
    }

    require(
        document[digest_field] == digest(payload),
        f"{digest_field} mismatch.",
    )


def integrate_probability_path(
    observation,
    baseline,
    predict_positive,
    probability_gradient,
):
    """
    Compute Integrated Gradients in probability space.

    Numerical method:
        Composite trapezoidal rule.

    Resolution:
        256, 512, 1024, 2048, 4096 intervals.
        The 4096 cap is a documented post-diagnostic amendment.

    Completion:
        Absolute completeness error <= 0.001.

    This function does not modify the observation
    or baseline.
    """

    x = checked_numeric(
        observation,
        (FEATURE_COUNT,),
        "Observation",
    )

    reference = checked_numeric(
        baseline,
        (FEATURE_COUNT,),
        "Baseline",
    )

    delta = x - reference

    endpoints = np.stack(
        (reference, x),
        axis=0,
    )

    endpoint_outputs = checked_numeric(
        predict_positive(endpoints),
        (2,),
        "Endpoint probabilities",
    )

    require(
        bool(
            (
                (endpoint_outputs >= 0.0)
                & (endpoint_outputs <= 1.0)
            ).all()
        ),
        "Endpoint outputs must be probabilities.",
    )

    baseline_output = float(
        endpoint_outputs[0]
    )

    model_output = float(
        endpoint_outputs[1]
    )

    output_difference = (
        model_output - baseline_output
    )

    history = []

    previous_attributions = None

    for steps in INTEGRATION_SCHEDULE:

        alphas = np.linspace(
            0.0,
            1.0,
            num=steps + 1,
            dtype=np.float64,
        )

        path = (
            reference[None, :]
            + alphas[:, None] * delta[None, :]
        )

        # Preserve exact endpoint representations.
        path[0] = reference
        path[-1] = x

        gradients = checked_numeric(
            probability_gradient(path),
            (steps + 1, FEATURE_COUNT),
            "Path gradients",
        )

        # Composite trapezoidal approximation:
        #
        # integral = (g0 / 2 + g1 + ... + gn / 2) / n
        #
        # n is the number of intervals.

        average_gradient = (
            0.5 * gradients[0]
            + np.sum(
                gradients[1:-1],
                axis=0,
                dtype=np.float64,
            )
            + 0.5 * gradients[-1]
        ) / steps

        attributions = checked_numeric(
            delta * average_gradient,
            (FEATURE_COUNT,),
            "Integrated Gradients attributions",
        )

        attribution_sum = math.fsum(
            float(value)
            for value in attributions
        )

        reconstructed_output = (
            baseline_output + attribution_sum
        )

        residual = (
            model_output - reconstructed_output
        )

        absolute_error = abs(residual)

        maximum_attribution_change = None

        if previous_attributions is not None:

            maximum_attribution_change = float(
                np.max(
                    np.abs(
                        attributions
                        - previous_attributions
                    )
                )
            )

        history.append(
            {
                "integration_intervals": steps,
                "gradient_evaluation_points": (
                    steps + 1
                ),
                "completeness_absolute_error": (
                    absolute_error
                ),
                "maximum_attribution_change": (
                    maximum_attribution_change
                ),
            }
        )

        if (
            absolute_error
            <= COMPLETENESS_TOLERANCE
        ):

            return {
                "baseline_output": (
                    baseline_output
                ),
                "model_output": model_output,
                "output_difference": (
                    output_difference
                ),
                "attribution_values": (
                    attributions.tolist()
                ),
                "attribution_sum": (
                    attribution_sum
                ),
                "reconstructed_output": (
                    reconstructed_output
                ),
                "completeness_residual": (
                    residual
                ),
                "completeness_absolute_error": (
                    absolute_error
                ),
                "completeness_passed": True,
                "integration_intervals": steps,
                "gradient_evaluation_points": (
                    steps + 1
                ),
                "total_gradient_evaluation_points": (
                    sum(
                        item[
                            "gradient_evaluation_points"
                        ]
                        for item in history
                    )
                ),
                "integration_history": history,
            }

        previous_attributions = (
            attributions.copy()
        )

    raise IntegratedGradientsError(
        "Completeness tolerance was not achieved "
        f"at {MAX_STEPS} intervals. "
        f"Absolute error: {absolute_error:.12f}; "
        f"required tolerance: "
        f"{COMPLETENESS_TOLERANCE}."
    )


def verify_registered_preprocessing(
    context,
    model_description,
):
    """Verify preprocessing through the frozen, validated registry."""

    registry = read_json(REGISTRY_PATH)

    verify_digest(registry, "registry_digest")

    require(
        registry["registry_digest"] == context.registry_digest,
        "Frozen registry identity mismatch.",
    )

    registered_model = registry["models"][MODEL_ID]

    for field in (
        "model_id",
        "model_version",
        "model_digest",
        "preprocessing_profile",
    ):
        require(
            registered_model[field] == model_description[field],
            f"Registered model {field} mismatch.",
        )

    parameters_digest = registry["preprocessing_parameters_digest"]

    require(
        isinstance(parameters_digest, str)
        and len(parameters_digest) == 64
        and all(c in "0123456789abcdef" for c in parameters_digest),
        "Invalid registered preprocessing parameters digest.",
    )

    parameters_path = (
        REGISTRY_PATH.parent / PREPROCESSING_RELATIVE_PATH
    )

    registered_file = registry["files"][
        PREPROCESSING_RELATIVE_PATH
    ]

    require(
        parameters_path.stat().st_size
        == registered_file["size_bytes"],
        "Frozen preprocessing file size mismatch.",
    )

    require(
        file_digest(parameters_path) == registered_file["sha256"],
        "Frozen preprocessing file SHA-256 mismatch.",
    )

    parameters = read_json(parameters_path)

    require(
        parameters["parameters_digest"] == parameters_digest,
        "Frozen preprocessing parameter identity mismatch.",
    )

    # If the descriptor exposes the canonical parameter digest,
    # it must also match the verified registry.
    if "preprocessing_parameters_digest" in model_description:
        require(
            model_description["preprocessing_parameters_digest"]
            == parameters_digest,
            "Model preprocessing parameter digest mismatch.",
        )

    return parameters_digest


def verify_model_report(
    context,
    model_description,
    report_path=MODEL_REPORT_PATH,
):

    report_hash = file_digest(report_path)

    report = read_json(report_path)

    verify_digest(report, "report_digest")

    require(
        report["overall_status"] == "PASS_WITH_LIMITATIONS",
        "Model-access validation is not approved.",
    )

    require(
        report["registry_digest"] == context.registry_digest,
        "Model report registry mismatch.",
    )

    require(
        report["sample_digest"] == context.sample_digest,
        "Model report sample mismatch.",
    )

    matching_models = [
        item
        for item in report["models"]
        if item["model"]["model_id"] == MODEL_ID
    ]

    require(
        len(matching_models) == 1,
        "Expected one verified MLP report.",
    )

    model_result = matching_models[0]

    require(
        model_result["status"] == "PASS",
        "MLP model-access validation failed.",
    )

    verified_model = model_result["model"]

    for field in (
        "model_id",
        "model_version",
        "model_digest",
        "preprocessing_profile",
    ):
        require(
            verified_model[field] == model_description[field],
            f"MLP report {field} mismatch.",
        )

    # The earlier report is linked to the exact registry through
    # registry_digest. It need not repeat the preprocessing
    # identity as a separate field. Verify the actual registered
    # parameters instead of requiring an undocumented report key.
    preprocessing_parameters_digest = verify_registered_preprocessing(
        context,
        model_description,
    )

    for document in (report, verified_model):
        if "preprocessing_parameters_digest" in document:
            require(
                document["preprocessing_parameters_digest"]
                == preprocessing_parameters_digest,
                "Model report preprocessing parameters mismatch.",
            )

    output_validation = model_result[
        "output_validation"
    ]

    require(
        output_validation[
            "independent_forward_propagation"
        ] == "PASS",
        "Independent MLP forward validation failed.",
    )

    require(
        model_result[
            "gradient_validation"
        ]["gradient_validation"] == "PASS",
        "MLP analytical gradient validation failed.",
    )

    require(
        file_digest(report_path) == report_hash,
        "Model report changed during validation.",
    )

    return report_hash


def build_integrated_gradients_artifact():

    context = ReferenceExplanationContext()

    model = context.model(
        MODEL_ID
    )

    description = model.describe()

    require(
        description["model_id"] == MODEL_ID,
        "Unexpected model selected.",
    )

    require(
        "probability"
        in description["output_spaces"],
        "Probability output is unsupported.",
    )

    require(
        description["positive_class"] == 1,
        "Unexpected positive class.",
    )

    model_report_hash = verify_model_report(
        context,
        description,
        report_path=MODEL_REPORT_PATH,
    )

    preprocessing_parameters_digest = (
        verify_registered_preprocessing(
            context,
            description,
        )
    )

    xai_lock_hash = file_digest(
        XAI_LOCK_PATH
    )

    original_protocol_hash = file_digest(
        ORIGINAL_PROTOCOL_PATH
    )

    feature_names = list(
        context.feature_names
    )

    require(
        len(feature_names) == FEATURE_COUNT,
        "Feature count mismatch.",
    )

    require(
        len(set(feature_names)) == FEATURE_COUNT,
        "Duplicate feature names.",
    )

    background_rows = context.rows(
        "background"
    )

    evaluation_rows = context.rows(
        "evaluation"
    )

    require(
        len(background_rows) == BACKGROUND_SIZE,
        "Background row count mismatch.",
    )

    require(
        len(evaluation_rows) == EVALUATION_SIZE,
        "Evaluation row count mismatch.",
    )

    require(
        all(
            row["partition"] == "train"
            for row in background_rows
        ),
        "Background must come from training.",
    )

    require(
        all(
            row["partition"] == "validation"
            for row in evaluation_rows
        ),
        "Evaluation must use validation only.",
    )

    background_participants = {
        row["participant_id"]
        for row in background_rows
    }

    evaluation_participants = {
        row["participant_id"]
        for row in evaluation_rows
    }

    require(
        not (
            background_participants
            & evaluation_participants
        ),
        "Background/evaluation participant overlap.",
    )

    evaluation_ids = [
        row["observation_id"]
        for row in evaluation_rows
    ]

    require(
        len(set(evaluation_ids))
        == EVALUATION_SIZE,
        "Duplicate evaluation observations.",
    )

    background = checked_numeric(
        context.matrix(
            MODEL_ID,
            "background",
        ),
        (BACKGROUND_SIZE, FEATURE_COUNT),
        "Background matrix",
    )

    evaluation = checked_numeric(
        context.matrix(
            MODEL_ID,
            "evaluation",
        ),
        (EVALUATION_SIZE, FEATURE_COUNT),
        "Evaluation matrix",
    )

    original_background = background.copy()

    original_evaluation = evaluation.copy()

    baseline = np.mean(
        background,
        axis=0,
        dtype=np.float64,
    )

    baseline_probability = float(
        checked_numeric(
            model.predict_positive(
                baseline.reshape(1, -1)
            ),
            (1,),
            "Baseline probability",
        )[0]
    )

    require(
        0.0 <= baseline_probability <= 1.0,
        "Invalid baseline probability.",
    )

    explanations = []

    for row, observation in zip(
        evaluation_rows,
        evaluation,
        strict=True,
    ):

        observation_id = row[
            "observation_id"
        ]

        try:

            result = integrate_probability_path(
                observation=observation,
                baseline=baseline,
                predict_positive=(
                    model.predict_positive
                ),
                probability_gradient=(
                    model.probability_gradient
                ),
            )

        except IntegratedGradientsError as error:

            raise IntegratedGradientsError(
                f"{observation_id}: {error}"
            ) from error

        require(
            math.isclose(
                result["baseline_output"],
                baseline_probability,
                rel_tol=0.0,
                abs_tol=1e-12,
            ),
            "Inconsistent baseline output.",
        )

        raw_values = row["raw_values"]

        availability = row[
            "availability_mask"
        ]

        require(
            len(raw_values) == FEATURE_COUNT,
            "Raw feature count mismatch.",
        )

        require(
            len(availability) == FEATURE_COUNT,
            "Availability mask mismatch.",
        )

        require(
            all(
                value in (0, 1)
                for value in availability
            ),
            "Invalid availability mask.",
        )

        imputed_names = {
            feature_names[index]
            for index, value in enumerate(
                availability
            )
            if not value
        }

        require(
            imputed_names
            == set(row["imputed_feature_names"]),
            "Imputation provenance mismatch.",
        )

        feature_attributions = []

        for index, feature_name in enumerate(
            feature_names
        ):

            value = float(
                result["attribution_values"][index]
            )

            available = bool(
                availability[index]
            )

            require(
                available
                == (raw_values[index] is not None),
                "Raw value availability mismatch.",
            )

            feature_attributions.append(
                {
                    "feature_index": index,
                    "feature_name": feature_name,
                    "raw_value": raw_values[index],
                    "preprocessed_value": float(
                        observation[index]
                    ),
                    "reference_value": float(
                        baseline[index]
                    ),
                    "attribution_value": value,
                    "absolute_attribution_value": (
                        abs(value)
                    ),
                    "direction": (
                        attribution_direction(value)
                    ),
                    "source_value_available": (
                        available
                    ),
                    "is_imputed": not available,
                    "input_provenance": (
                        "observed_synthetic_value"
                        if available
                        else "training_median_imputed"
                    ),
                    "real_world_evidence": False,
                }
            )

        explanation = {
            "observation_id": observation_id,
            "participant_id": row[
                "participant_id"
            ],
            "partition": "validation",
            "model_id": MODEL_ID,
            "method": METHOD_ID,
            "output_space": "probability",
            "baseline_output": result[
                "baseline_output"
            ],
            "model_output": result[
                "model_output"
            ],
            "model_probability": result[
                "model_output"
            ],
            "output_difference": result[
                "output_difference"
            ],
            "attribution_sum": result[
                "attribution_sum"
            ],
            "reconstructed_output": result[
                "reconstructed_output"
            ],
            "completeness_residual": result[
                "completeness_residual"
            ],
            "completeness_absolute_error": result[
                "completeness_absolute_error"
            ],
            "completeness_passed": True,

            # Common additive explanation fields
            # used by other explanation methods.
            "additivity_residual": result[
                "completeness_residual"
            ],
            "additivity_absolute_error": result[
                "completeness_absolute_error"
            ],
            "additivity_passed": True,

            "integration_intervals": result[
                "integration_intervals"
            ],
            "gradient_evaluation_points": result[
                "gradient_evaluation_points"
            ],
            "total_gradient_evaluation_points": (
                result[
                    "total_gradient_evaluation_points"
                ]
            ),
            "integration_history": result[
                "integration_history"
            ],
            "feature_attributions": (
                feature_attributions
            ),
            "data_origin": "synthetic",
            "is_clinical_assessment": False,
        }

        explanations.append(
            explanation
        )

    require(
        np.array_equal(
            original_background,
            background,
        ),
        "Background input was modified.",
    )

    require(
        np.array_equal(
            original_evaluation,
            evaluation,
        ),
        "Evaluation input was modified.",
    )

    require(
        file_digest(MODEL_REPORT_PATH)
        == model_report_hash,
        "Source model report was modified.",
    )

    require(
        file_digest(XAI_LOCK_PATH)
        == xai_lock_hash,
        "XAI environment lock was modified.",
    )

    require(
        verify_registered_preprocessing(context, description)
        == preprocessing_parameters_digest,
        "Registered preprocessing identity changed.",
    )

    require(
        file_digest(ORIGINAL_PROTOCOL_PATH)
        == original_protocol_hash,
        "Original explanation protocol was modified.",
    )

    context.assert_sources_preserved()

    artifact = {
        "interface_version": INTERFACE_VERSION,
        "method": METHOD_ID,
        "dataset_id": "DS11",
        "model_id": MODEL_ID,
        "model_version": description[
            "model_version"
        ],
        "model_digest": description[
            "model_digest"
        ],
        "registry_digest": (
            context.registry_digest
        ),
        "sample_digest": context.sample_digest,
        # Retain the existing artifact field for validator
        # compatibility. Its value is the registry's canonical
        # preprocessing_parameters_digest.
        "preprocessing_digest": preprocessing_parameters_digest,
        "model_report_file_digest": (
            model_report_hash
        ),
        "xai_lock_file_digest": xai_lock_hash,
        "preprocessing_profile": description[
            "preprocessing_profile"
        ],
        "feature_names": feature_names,
        "feature_count": FEATURE_COUNT,
        "positive_class": 1,
        "output_space": "probability",
        "background_partition": "train",
        "background_count": BACKGROUND_SIZE,
        "background_observation_ids": [
            row["observation_id"]
            for row in background_rows
        ],
        "evaluation_partition": "validation",
        "evaluation_count": EVALUATION_SIZE,
        "reference_baseline": {
            "strategy": (
                "training_background_mean"
            ),
            "input_space": "preprocessed",
            "baseline_values": baseline.tolist(),
            "baseline_output": (
                baseline_probability
            ),
        },
        "integration_rule": (
            "composite_trapezoidal"
        ),
        "initial_integration_intervals": (
            INITIAL_STEPS
        ),
        "maximum_integration_intervals": (
            MAX_STEPS
        ),
        "integration_schedule": list(
            INTEGRATION_SCHEDULE
        ),
        "protocol_amendment": protocol_amendment_record(
            original_protocol_hash
        ),
        "completeness_absolute_tolerance": (
            COMPLETENESS_TOLERANCE
        ),
        "total_explanations": len(
            explanations
        ),
        "total_feature_attributions": (
            sum(
                len(
                    item["feature_attributions"]
                )
                for item in explanations
            )
        ),
        "explanations": explanations,
        "boundaries": {
            "data_origin": "synthetic",
            "execution_mode": "standalone",
            "trained_model_execution": True,
            "actual_explanation_generation": True,
            "integrated_gradients_executed": True,
            "model_training_performed": False,
            "preprocessing_refitted": False,
            "original_ds11_feature_file_loaded": (
                False
            ),
            "target_labels_loaded": False,
            "test_predictive_evaluation": False,
            "shap_executed": False,
            "lime_executed": False,
            "canonical_explanation_integration": (
                False
            ),
            "is_clinical_assessment": False,
        },
    }

    artifact["artifact_digest"] = digest(
        artifact
    )

    return artifact


def main():

    print("=" * 65)
    print("C4 - INTEGRATED GRADIENTS")
    print("=" * 65)

    try:

        artifact = (
            build_integrated_gradients_artifact()
        )

        write_status = write_attribution_artifact(
            artifact,
            ARTIFACT_PATH,
        )

    except Exception as error:

        print(
            "EXPLANATION GENERATION FAILED: "
            f"{type(error).__name__}: {error}"
        )

        traceback.print_exc()

        return 1

    errors = [
        item["completeness_absolute_error"]
        for item in artifact["explanations"]
    ]

    print("Model:", MODEL_ID)

    print("Method:", METHOD_ID)

    print("Output space: probability")

    print(
        "Baseline probability:",
        artifact["reference_baseline"][
            "baseline_output"
        ],
    )

    print(
        "Background observations:",
        BACKGROUND_SIZE,
    )

    print(
        "Evaluation observations:",
        EVALUATION_SIZE,
    )

    print(
        "Generated feature attributions:",
        artifact["total_feature_attributions"],
    )

    for steps in INTEGRATION_SCHEDULE:

        count = sum(
            item["integration_intervals"] == steps
            for item in artifact["explanations"]
        )

        print(
            f"Accepted at {steps} intervals: "
            f"{count}"
        )

    print(
        "Maximum completeness error:",
        max(errors),
    )

    print(
        "Completeness tolerance:",
        COMPLETENESS_TOLERANCE,
    )

    print("Source preservation: PASSED")

    print("Completeness validation: PASSED")

    print("Actual explanation generation: true")

    print("New model training: false")

    print("Test predictive evaluation: false")

    print("Clinical assessment: false")

    print(
        "Artifact write status:",
        write_status,
    )

    print(
        "Artifact:",
        ARTIFACT_PATH,
    )

    return 0


if __name__ == "__main__":

    sys.exit(main())
