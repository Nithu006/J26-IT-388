from __future__ import annotations

import json
import sys

from pathlib import Path

import numpy as np

from scipy.special import expit

from reference_explanation_model import (
    INTERFACE_VERSION as MODEL_INTERFACE_VERSION,
    ReferenceExplanationContext,
    validate_matrix,
    verify_embedded_digest,
)

from reference_explanation_samples import (
    ROOT_DIR,
    FEATURE_COUNT,
    BACKGROUND_SIZE,
    EVALUATION_SIZE,
    digest,
    file_digest,
    read_json,
)


INTERFACE_VERSION = "reference-linear-attributions-v1.0.0"

METHOD_ID = "exact_linear_attribution"

MODEL_ID = "c4-reference-logistic"

MODEL_VERSION = "1.0.0"

OUTPUT_SPACE = "log_odds"

ATTRIBUTION_TOLERANCE = 1e-10

MODEL_REPORT_PATH = (
    ROOT_DIR
    / "reports/explainability"
    / "reference_explanation_model_report.json"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "artifacts/explainability"
    / "reference_linear_attributions/v1.0.0"
)

ARTIFACT_PATH = OUTPUT_DIR / "attributions.json"


class LinearAttributionError(ValueError):
    pass


def require(condition, message):

    if not condition:

        raise LinearAttributionError(message)


def assert_close(actual, expected, message):

    require(
        np.allclose(
            actual,
            expected,
            rtol=0.0,
            atol=ATTRIBUTION_TOLERANCE,
        ),
        message,
    )


def validate_coefficients(
    coefficients,
    intercept,
):

    weights = np.asarray(coefficients)

    require(
        weights.shape == (FEATURE_COUNT,),
        "Unexpected coefficient dimensions.",
    )

    require(
        weights.dtype.kind in ("i", "u", "f"),
        "Invalid coefficient numerical type.",
    )

    weights = weights.astype(
        np.float64,
        copy=True,
    )

    require(
        np.isfinite(weights).all(),
        "Nonfinite coefficients.",
    )

    require(
        isinstance(
            intercept,
            (
                int,
                float,
                np.integer,
                np.floating,
            ),
        )
        and not isinstance(
            intercept,
            (bool, np.bool_),
        )
        and np.isfinite(intercept),
        "Invalid model intercept.",
    )

    return weights, float(intercept)


def calculate_exact_attributions(
    background,
    evaluation,
    coefficients,
    intercept,
):

    # Both matrices must already be in the
    # trained model's preprocessed feature space.

    background = validate_matrix(
        background
    )

    evaluation = validate_matrix(
        evaluation
    )

    weights, intercept = validate_coefficients(
        coefficients,
        intercept,
    )

    # Feature-wise arithmetic mean of the fixed
    # training-background sample.

    reference_mean = np.mean(
        background,
        axis=0,
        dtype=np.float64,
    )

    baseline_output = float(
        reference_mean @ weights
        + intercept
    )

    # Exact additive decomposition of the
    # linear prediction function.

    contributions = (
        evaluation - reference_mean
    ) * weights

    outputs = (
        evaluation @ weights
        + intercept
    )

    reconstructed = (
        baseline_output
        + contributions.sum(axis=1)
    )

    residuals = outputs - reconstructed

    require(
        np.isfinite(reference_mean).all()
        and np.isfinite(baseline_output)
        and np.isfinite(contributions).all()
        and np.isfinite(outputs).all()
        and np.isfinite(reconstructed).all()
        and np.isfinite(residuals).all(),
        "Nonfinite attribution calculation.",
    )

    assert_close(
        reconstructed,
        outputs,
        "Exact linear additivity failed.",
    )

    return {
        "reference_mean": reference_mean,
        "baseline_output": baseline_output,
        "contributions": contributions,
        "outputs": outputs,
        "reconstructed_outputs": reconstructed,
        "residuals": residuals,
    }


def attribution_direction(value):

    if value > 0:

        return "increases_output"

    if value < 0:

        return "decreases_output"

    return "no_change"


def build_feature_record(
    name,
    index,
    row,
    reference_mean,
    coefficient,
    contribution,
):

    raw_value = row["raw_values"][index]

    available = row["availability_mask"][index]

    require(
        type(available) is int
        and available in (0, 1),
        "Invalid original feature availability.",
    )

    require(
        (raw_value is not None)
        == bool(available),
        "Original feature availability mismatch.",
    )

    imputed = (
        name in row["imputed_feature_names"]
    )

    require(
        imputed == (available == 0),
        "Imputation provenance mismatch.",
    )

    return {
        "feature_index": index,
        "feature_name": name,
        "raw_value": raw_value,
        "preprocessed_value": float(
            row["transformed_values"][
                "logistic_regression"
            ][index]
        ),
        "reference_value": float(
            reference_mean
        ),
        "coefficient": float(
            coefficient
        ),
        "attribution_value": float(
            contribution
        ),
        "absolute_attribution_value": abs(
            float(contribution)
        ),
        "direction": attribution_direction(
            contribution
        ),
        "source_value_available": bool(
            available
        ),
        "input_provenance": (
            "training_median_imputed"
            if imputed
            else "observed_synthetic_value"
        ),
        "is_imputed": imputed,
        "real_world_evidence": False,
    }


def validate_model_report(
    report,
    context,
    model,
):

    report_digest = verify_embedded_digest(
        report,
        "report_digest",
    )

    require(
        report["interface_version"]
        == MODEL_INTERFACE_VERSION,
        "Unexpected Step 3.3 report version.",
    )

    require(
        report["overall_status"]
        == "PASS_WITH_LIMITATIONS"
        and report["model_count"] == 4,
        "Step 3.3 validation gate failed.",
    )

    require(
        report["registry_digest"]
        == context.registry_digest
        and report["sample_digest"]
        == context.sample_digest
        and report["preprocessing_parameters_digest"]
        == context.preprocessing_digest,
        "Step 3.3 provenance mismatch.",
    )

    require(
        report["source_preservation"] == "PASS"
        and report["artifact_preservation"] == "PASS",
        "Step 3.3 source integrity gate failed.",
    )

    matching = [
        result
        for result in report["models"]
        if result["model"]["model_id"] == MODEL_ID
    ]

    require(
        len(matching) == 1,
        "Logistic model validation evidence missing.",
    )

    result = matching[0]

    require(
        result["model"] == model.describe(),
        "Validated model description mismatch.",
    )

    require(
        result["status"] == "PASS"
        and result["batch_consistency"] == "PASS"
        and result["deterministic_execution"] == "PASS",
        "Logistic interface validation failed.",
    )

    require(
        result["output_validation"][
            "phase2_probability_equivalence"
        ] == "PASS"
        and result["output_validation"][
            "log_odds_link"
        ] == "PASS",
        "Logistic output-space evidence missing.",
    )

    boundaries = report[
        "research_boundaries"
    ]

    require(
        boundaries["data_origin"] == "synthetic"
        and boundaries["trained_model_execution"] is True
        and boundaries["test_predictive_evaluation"] is False
        and boundaries["model_training_performed"] is False
        and boundaries["actual_explanation_generation"]
        is False
        and boundaries["clinical_assessment"] is False,
        "Unexpected Step 3.3 research boundaries.",
    )

    return report_digest


def build_attribution_artifact():

    context = ReferenceExplanationContext()

    model = context.model(
        MODEL_ID
    )

    model_description = model.describe()

    require(
        model_description["model_version"]
        == MODEL_VERSION
        and model_description["preprocessing_profile"]
        == "logistic_regression"
        and OUTPUT_SPACE
        in model_description["output_spaces"],
        "Incompatible attribution model.",
    )

    # Bind the experiment to the already validated
    # numerical model interface from Step 3.3.

    model_report_file_digest = file_digest(
        MODEL_REPORT_PATH
    )

    previous_report = read_json(
        MODEL_REPORT_PATH
    )

    model_report_digest = validate_model_report(
        previous_report,
        context,
        model,
    )

    background = context.matrix(
        MODEL_ID,
        "background",
    )

    evaluation = context.matrix(
        MODEL_ID,
        "evaluation",
    )

    rows = context.rows(
        "evaluation"
    )

    require(
        background.shape
        == (BACKGROUND_SIZE, FEATURE_COUNT),
        "Unexpected background dimensions.",
    )

    require(
        evaluation.shape
        == (EVALUATION_SIZE, FEATURE_COUNT)
        and len(rows) == EVALUATION_SIZE,
        "Unexpected evaluation dimensions.",
    )

    weights, intercept = model.linear_parameters()

    original_background = background.copy()

    original_evaluation = evaluation.copy()

    calculations = calculate_exact_attributions(
        background,
        evaluation,
        weights,
        intercept,
    )

    # Independently execute the existing model
    # interface rather than trusting only the
    # attribution reconstruction formula.

    actual_outputs = model.predict_output(
        evaluation,
        OUTPUT_SPACE,
    )

    actual_probabilities = model.predict_positive(
        evaluation
    )

    background_outputs = model.predict_output(
        background,
        OUTPUT_SPACE,
    )

    assert_close(
        calculations["outputs"],
        actual_outputs,
        "Calculated output differs from the model.",
    )

    assert_close(
        calculations["reconstructed_outputs"],
        actual_outputs,
        "Attributions do not reconstruct model output.",
    )

    assert_close(
        expit(actual_outputs),
        actual_probabilities,
        "Probability/log-odds link mismatch.",
    )

    baseline = calculations[
        "baseline_output"
    ]

    baseline_matrix = calculations[
        "reference_mean"
    ].reshape(1, FEATURE_COUNT)

    model_baseline = float(
        model.predict_output(
            baseline_matrix,
            OUTPUT_SPACE,
        )[0]
    )

    assert_close(
        baseline,
        model_baseline,
        "Reference baseline model mismatch.",
    )

    assert_close(
        baseline,
        float(background_outputs.mean()),
        "Background mean output mismatch.",
    )

    names = context.feature_names

    records = []

    for index, row in enumerate(rows):

        require(
            row["partition"] == "validation",
            "Held-out or non-validation observation rejected.",
        )

        require(
            np.array_equal(
                evaluation[index],
                np.asarray(
                    row["transformed_values"][
                        "logistic_regression"
                    ],
                    dtype=np.float64,
                ),
            ),
            "Evaluation row order mismatch.",
        )

        contributions = calculations[
            "contributions"
        ][index]

        features = [
            build_feature_record(
                name,
                feature_index,
                row,
                calculations["reference_mean"][
                    feature_index
                ],
                weights[feature_index],
                contributions[feature_index],
            )
            for feature_index, name in enumerate(names)
        ]

        contribution_sum = float(
            contributions.sum()
        )

        reconstructed = float(
            calculations[
                "reconstructed_outputs"
            ][index]
        )

        model_output = float(
            actual_outputs[index]
        )

        residual = model_output - reconstructed

        require(
            abs(residual) <= ATTRIBUTION_TOLERANCE,
            "Observation-level additivity failed.",
        )

        records.append({
            "observation_id": row["observation_id"],
            "participant_id": row["participant_id"],
            "partition": "validation",
            "method": METHOD_ID,
            "output_space": OUTPUT_SPACE,
            "baseline_output": baseline,
            "model_output": model_output,
            "model_probability": float(
                actual_probabilities[index]
            ),
            "attribution_sum": contribution_sum,
            "reconstructed_output": reconstructed,
            "additivity_residual": residual,
            "additivity_absolute_error": abs(residual),
            "additivity_passed": True,
            "feature_attributions": features,
            "data_origin": "synthetic",
            "clinical_assessment": False,
        })

    require(
        np.array_equal(
            background,
            original_background,
        )
        and np.array_equal(
            evaluation,
            original_evaluation,
        ),
        "Original numerical input changed.",
    )

    require(
        file_digest(MODEL_REPORT_PATH)
        == model_report_file_digest,
        "Step 3.3 validation report changed.",
    )

    context.assert_sources_preserved()

    artifact = {
        "interface_version": INTERFACE_VERSION,
        "method": METHOD_ID,
        "output_space": OUTPUT_SPACE,
        "dataset_id": "DS11",
        "dataset_version": "1.0.0",
        "split_version": "1.0.0",
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "model_digest": model_description[
            "model_digest"
        ],
        "registry_digest": context.registry_digest,
        "sample_digest": context.sample_digest,
        "preprocessing_parameters_digest": (
            context.preprocessing_digest
        ),
        "model_interface_report_digest": (
            model_report_digest
        ),
        "model_interface_report_file_digest": (
            model_report_file_digest
        ),
        "feature_names": list(names),
        "positive_class": 1,
        "background_partition": "train",
        "background_count": BACKGROUND_SIZE,
        "background_observation_ids": [
            row["observation_id"]
            for row in context.rows("background")
        ],
        "evaluation_partition": "validation",
        "evaluation_count": EVALUATION_SIZE,
        "reference_baseline": {
            "strategy": "transformed_background_mean",
            "reference_mean": calculations[
                "reference_mean"
            ].tolist(),
            "baseline_output": baseline,
            "sigmoid_of_baseline_output": float(
                expit(baseline)
            ),
            "mean_background_probability": float(
                model.predict_positive(
                    background
                ).mean()
            ),
        },
        "linear_parameters": {
            "coefficients": weights.tolist(),
            "intercept": intercept,
        },
        "additivity_absolute_tolerance": (
            ATTRIBUTION_TOLERANCE
        ),
        "explanations": records,
        "research_boundaries": {
            "data_origin": "synthetic",
            "execution_mode": "standalone",
            "original_ds11_feature_file_loaded": False,
            "target_labels_loaded": False,
            "test_predictive_evaluation": False,
            "model_training_performed": False,
            "preprocessing_refitted": False,
            "trained_model_execution": True,
            "actual_explanation_generation": True,
            "canonical_explanation_integration": False,
            "causal_interpretation_established": False,
            "shap_library_executed": False,
            "lime_executed": False,
            "integrated_gradients_executed": False,
            "clinical_assessment": False,
        },
    }

    artifact["artifact_digest"] = digest(
        artifact
    )

    return artifact


def write_attribution_artifact(
    artifact,
    path=ARTIFACT_PATH,
):

    path = Path(path)

    if path.exists():

        require(
            read_json(path) == artifact,
            "Existing attribution artifact differs. "
            "No overwrite performed.",
        )

        return "EXISTING_VERIFIED"

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    content = (
        json.dumps(
            artifact,
            indent=2,
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    )

    with path.open(
        "x",
        encoding="utf-8",
        newline="\n",
    ) as handle:

        handle.write(content)

    return "CREATED"


def main():

    print("=" * 65)
    print("C4 - EXACT LINEAR ATTRIBUTION GENERATION")
    print("=" * 65)

    try:

        artifact = build_attribution_artifact()

        status = write_attribution_artifact(
            artifact
        )

    except Exception as error:

        print(
            f"GENERATION FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1

    records = artifact["explanations"]

    print("Artifact status:", status)

    print("Model ID:", artifact["model_id"])

    print("Explanation method:", METHOD_ID)

    print("Output space:", OUTPUT_SPACE)

    print(
        "Background observations:",
        artifact["background_count"],
    )

    print(
        "Generated explanations:",
        len(records),
    )

    print(
        "Generated feature attributions:",
        sum(
            len(row["feature_attributions"])
            for row in records
        ),
    )

    print(
        "Reference baseline:",
        artifact["reference_baseline"][
            "baseline_output"
        ],
    )

    print(
        "Maximum additivity error:",
        max(
            row["additivity_absolute_error"]
            for row in records
        ),
    )

    print("Actual explanation generation: true")
    print("Test predictive evaluation: false")
    print("Clinical assessment: false")

    print(
        "Artifact digest:",
        artifact["artifact_digest"],
    )

    print("Artifact:", ARTIFACT_PATH)

    print("Overall status: PASS_WITH_LIMITATIONS")

    return 0


if __name__ == "__main__":

    sys.exit(main())