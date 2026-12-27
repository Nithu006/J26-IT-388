from __future__ import annotations

import json
import sys

from pathlib import Path

import numpy as np

from scipy.special import expit

from reference_explanation_model import (
    ROOT_DIR,
    INTERFACE_VERSION,
    MODEL_IDS,
    ReferenceExplanationContext,
    mlp_forward,
    ensure,
)

from reference_explanation_samples import digest


REPORT_DIR = ROOT_DIR / "reports/explainability"

FINITE_DIFFERENCE_STEP = 1e-5


def max_difference(first, second):

    return float(
        np.max(
            np.abs(
                np.asarray(first)
                - np.asarray(second)
            )
        )
    )


def validate_batch_consistency(model, X):

    original = X.copy()

    batch = model.predict_proba(X)

    repeated = model.predict_proba(X)

    individual = np.vstack([
        model.predict_proba(
            X[index:index + 1]
        )
        for index in range(len(X))
    ])

    np.testing.assert_array_equal(
        batch,
        repeated,
    )

    np.testing.assert_allclose(
        batch,
        individual,
        rtol=1e-6,
        atol=1e-7,
    )

    np.testing.assert_array_equal(
        X,
        original,
    )

    return max_difference(
        batch,
        individual,
    )


def validate_output_spaces(
    model,
    X,
):

    description = model.describe()

    model_id = description["model_id"]

    native_probability = model.predict_positive(X)

    probability = model.predict_output(
        X,
        "probability",
    )

    np.testing.assert_array_equal(
        probability,
        native_probability,
    )

    result = {}

    if model_id == "c4-reference-logistic":

        from reference_logistic import (
            predict_probability as original_predict_probability,
        )

        # Reuse the original Phase 2 numerical
        # probability implementation for equivalence.

        original_parameters = model._context._read_registry_json(
            model._context._registry["models"][
                model_id
            ]["paths"]["model"]
        )

        phase2_probabilities = (
            original_predict_probability(
                X,
                original_parameters,
            )
        )

        np.testing.assert_allclose(
            native_probability,
            phase2_probabilities,
            rtol=1e-10,
            atol=1e-12,
        )

        coefficients, intercept = (
            model.linear_parameters()
        )

        logits = model.predict_output(
            X,
            "log_odds",
        )

        reconstructed_logits = (
            X @ coefficients + intercept
        )

        np.testing.assert_allclose(
            logits,
            reconstructed_logits,
            rtol=1e-12,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            expit(logits),
            probability,
            rtol=1e-10,
            atol=1e-12,
        )

        result["phase2_probability_equivalence"] = "PASS"

        result["log_odds_link"] = "PASS"

        result["log_odds_probability_max_difference"] = (
            max_difference(
                expit(logits),
                probability,
            )
        )

    elif model_id in (
        "c4-reference-random-forest",
        "c4-reference-xgboost",
    ):

        estimator = model.copy_tree_estimator()

        detached_probabilities = (
            estimator.predict_proba(X)
        )

        np.testing.assert_allclose(
            detached_probabilities,
            model.predict_proba(X),
            rtol=1e-6,
            atol=1e-7,
        )

        result["detached_tree_probability_equivalence"] = (
            "PASS"
        )

        result["tree_probability_max_difference"] = (
            max_difference(
                detached_probabilities,
                model.predict_proba(X),
            )
        )

        if model_id == "c4-reference-xgboost":

            margins = model.predict_output(
                X,
                "raw_margin",
            )

            transformed = expit(margins)

            np.testing.assert_allclose(
                transformed,
                probability,
                rtol=1e-6,
                atol=1e-7,
            )

            result["raw_margin_link"] = "PASS"

            result["margin_probability_max_difference"] = (
                max_difference(
                    transformed,
                    probability,
                )
            )

    elif model_id == "c4-reference-mlp":

        weights, biases = model.mlp_parameters()

        reconstructed, _, _ = mlp_forward(
            X,
            weights,
            biases,
        )

        np.testing.assert_allclose(
            reconstructed,
            probability,
            rtol=1e-10,
            atol=1e-12,
        )

        result["independent_forward_propagation"] = (
            "PASS"
        )

        result["forward_probability_max_difference"] = (
            max_difference(
                reconstructed,
                probability,
            )
        )

    return result


def validate_mlp_gradient(model, X):

    original = X.copy()

    weights, biases = model.mlp_parameters()

    gradient = model.probability_gradient(X)

    step = FINITE_DIFFERENCE_STEP

    compared = 0

    skipped = 0

    differences = []

    # Check every feature dimension using central
    # finite differences on the fixed stability sample.

    for column in range(X.shape[1]):

        positive = X.copy()

        negative = X.copy()

        positive[:, column] += step

        negative[:, column] -= step

        _, z1_positive, z2_positive = mlp_forward(
            positive,
            weights,
            biases,
        )

        _, z1_negative, z2_negative = mlp_forward(
            negative,
            weights,
            biases,
        )

        _, z1_original, z2_original = mlp_forward(
            X,
            weights,
            biases,
        )

        # Exclude perturbations that change ReLU
        # activation patterns, since a smooth
        # derivative comparison may be invalid.

        stable1 = np.all(
            ((z1_positive > 0) == (z1_original > 0))
            & ((z1_negative > 0) == (z1_original > 0)),
            axis=1,
        )

        stable2 = np.all(
            ((z2_positive > 0) == (z2_original > 0))
            & ((z2_negative > 0) == (z2_original > 0)),
            axis=1,
        )

        stable = stable1 & stable2

        p_positive = model.predict_positive(
            positive
        )

        p_negative = model.predict_positive(
            negative
        )

        numerical = (
            p_positive - p_negative
        ) / (2.0 * step)

        actual = gradient[:, column]

        np.testing.assert_allclose(
            actual[stable],
            numerical[stable],
            rtol=1e-4,
            atol=1e-6,
        )

        differences.extend(
            np.abs(
                actual[stable]
                - numerical[stable]
            ).tolist()
        )

        compared += int(
            stable.sum()
        )

        skipped += int(
            (~stable).sum()
        )

    ensure(
        compared > 0,
        "No comparable MLP gradient components.",
    )

    np.testing.assert_array_equal(
        X,
        original,
    )

    return {
        "gradient_validation": "PASS",
        "finite_difference_step": step,
        "gradient_shape": list(gradient.shape),
        "compared_gradient_components": compared,
        "skipped_relu_boundary_components": skipped,
        "maximum_gradient_difference": float(
            max(differences)
        ),
    }


def assess_reference_explanation_models():

    context = ReferenceExplanationContext()

    model_results = []

    for model_id in MODEL_IDS:

        model = context.model(model_id)

        background = context.matrix(
            model_id,
            "background",
        )

        evaluation = context.matrix(
            model_id,
            "evaluation",
        )

        stability = context.matrix(
            model_id,
            "stability",
        )

        combined = np.vstack((
            background,
            evaluation,
        ))

        original = combined.copy()

        batch_difference = validate_batch_consistency(
            model,
            combined,
        )

        outputs = validate_output_spaces(
            model,
            combined,
        )

        gradient_result = None

        if model_id == "c4-reference-mlp":

            gradient_result = validate_mlp_gradient(
                model,
                stability,
            )

        np.testing.assert_array_equal(
            combined,
            original,
        )

        result = {
            "model": model.describe(),
            "background_shape": list(
                background.shape
            ),
            "evaluation_shape": list(
                evaluation.shape
            ),
            "stability_shape": list(
                stability.shape
            ),
            "total_development_sample_count": len(
                combined
            ),
            "probability_shape": list(
                model.predict_proba(
                    combined
                ).shape
            ),
            "deterministic_execution": "PASS",
            "input_preservation": "PASS",
            "batch_consistency": "PASS",
            "batch_single_max_difference": (
                batch_difference
            ),
            "output_validation": outputs,
            "gradient_validation": gradient_result,
            "status": "PASS",
        }

        model_results.append(result)

    context.assert_sources_preserved()

    report = {
        "interface_version": INTERFACE_VERSION,
        "overall_status": "PASS_WITH_LIMITATIONS",
        "registry_digest": context.registry_digest,
        "sample_digest": context.sample_digest,
        "preprocessing_parameters_digest": (
            context.preprocessing_digest
        ),
        "model_count": len(model_results),
        "models": model_results,
        "source_preservation": "PASS",
        "artifact_preservation": "PASS",
        "research_boundaries": {
            "data_origin": "synthetic",
            "execution_mode": "standalone",
            "original_ds11_feature_file_loaded": False,
            "target_labels_loaded": False,
            "test_predictive_evaluation": False,
            "model_training_performed": False,
            "preprocessing_refitted": False,
            "trained_model_execution": True,
            "input_gradient_validation": True,
            "actual_explanation_generation": False,
            "shap_executed": False,
            "lime_executed": False,
            "integrated_gradients_executed": False,
            "automatic_model_fallback": False,
            "clinical_assessment": False,
        },
    }

    report["report_digest"] = digest(
        report
    )

    return report


def render_markdown(report):

    lines = [
        "# C4 Reference Explanation Model Validation",
        "",
        f"- Status: {report['overall_status']}",
        f"- Interface: {report['interface_version']}",
        f"- Registered models executed: {report['model_count']}",
        f"- Registry digest: `{report['registry_digest']}`",
        f"- Sample digest: `{report['sample_digest']}`",
        "",
        "## Model interface validation",
        "",
        "| Model | Background | Evaluation | Batch consistency | Status |",
        "|---|---|---|---|---|",
    ]

    for result in report["models"]:

        model_id = result[
            "model"
        ]["model_id"]

        lines.append(
            f"| {model_id} | "
            f"{result['background_shape']} | "
            f"{result['evaluation_shape']} | "
            f"{result['batch_consistency']} | "
            f"{result['status']} |"
        )

    lines.extend([
        "",
        "## Numerical validation",
        "",
    ])

    for result in report["models"]:

        lines.append(
            f"### {result['model']['model_id']}"
        )

        lines.append("")

        lines.append(
            "- Batch/single maximum difference: "
            f"{result['batch_single_max_difference']}"
        )

        for name, value in result[
            "output_validation"
        ].items():

            lines.append(
                f"- {name}: {value}"
            )

        if result["gradient_validation"] is not None:

            for name, value in result[
                "gradient_validation"
            ].items():

                lines.append(
                    f"- {name}: {value}"
                )

        lines.append("")

    lines.extend([
        "## Research boundaries",
        "",
    ])

    for name, value in report[
        "research_boundaries"
    ].items():

        lines.append(
            f"- {name}: {value}"
        )

    lines.extend([
        "",
        "The Step 3.2 sample artifact and its validation report "
        "were reused. Original dataset membership was not "
        "independently reconstructed in this stage.",
        "",
        "Numerical model compatibility does not establish "
        "explanation fidelity, stability or clinical validity.",
        "",
    ])

    return "\n".join(lines)


def write_reports(
    report,
    output_dir=REPORT_DIR,
):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = (
        output_dir
        / "reference_explanation_model_report.json"
    )

    markdown_path = (
        output_dir
        / "reference_explanation_model_report.md"
    )

    json_path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    markdown_path.write_text(
        render_markdown(report),
        encoding="utf-8",
    )

    return json_path, markdown_path


def main():

    print("=" * 65)
    print("C4 - REFERENCE EXPLANATION MODEL VALIDATION")
    print("=" * 65)

    try:

        report = assess_reference_explanation_models()

        json_path, markdown_path = write_reports(
            report
        )

    except Exception as error:

        print(
            f"VALIDATION FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1

    for result in report["models"]:

        print()

        print(
            "MODEL:",
            result["model"]["model_id"],
        )

        print(
            "Background shape:",
            result["background_shape"],
        )

        print(
            "Evaluation shape:",
            result["evaluation_shape"],
        )

        print(
            "Probability shape:",
            result["probability_shape"],
        )

        print(
            "Batch/single maximum difference:",
            result["batch_single_max_difference"],
        )

        for name, value in result[
            "output_validation"
        ].items():

            print(f"{name}: {value}")

        if result["gradient_validation"] is not None:

            for name, value in result[
                "gradient_validation"
            ].items():

                print(f"{name}: {value}")

        print(
            "Status:",
            result["status"],
        )

    print()

    print("=" * 65)

    print(
        "Models executed:",
        report["model_count"],
    )

    print("Registry preservation: PASS")

    print("Sample artifact preservation: PASS")

    print("Original DS11 feature file loaded: false")

    print("Training performed: false")

    print("Test predictive evaluation: false")

    print("Actual explanation generation: false")

    print("Clinical assessment: false")

    print(
        "Overall status:",
        report["overall_status"],
    )

    print("JSON report:", json_path)

    print("Markdown report:", markdown_path)

    return 0


if __name__ == "__main__":

    sys.exit(main())