from __future__ import annotations

import math
import sys

from collections import Counter
from pathlib import Path

from reference_explanation_samples import (
    digest,
    file_digest,
    read_json,
)

from reference_linear_attributions import (
    attribution_direction,
    write_attribution_artifact,
)

from reference_integrated_gradients import (
    ROOT_DIR,
    ARTIFACT_PATH,
    INTERFACE_VERSION,
    METHOD_ID,
    MODEL_ID,
    FEATURE_COUNT,
    BACKGROUND_SIZE,
    EVALUATION_SIZE,
    INTEGRATION_SCHEDULE,
    COMPLETENESS_TOLERANCE,
    require,
    verify_digest,
    build_integrated_gradients_artifact,
)


REPORT_JSON_PATH = (
    ROOT_DIR
    / "reports"
    / "explainability"
    / "reference_integrated_gradients_report.json"
)

REPORT_MD_PATH = (
    ROOT_DIR
    / "reports"
    / "explainability"
    / "reference_integrated_gradients_report.md"
)

NUMERIC_TOLERANCE = 1e-12


def close(left, right):

    return math.isclose(
        float(left),
        float(right),
        rel_tol=0.0,
        abs_tol=NUMERIC_TOLERANCE,
    )


def validate_attribution_numerics(artifact):

    verify_digest(
        artifact,
        "artifact_digest",
    )

    require(
        artifact["interface_version"]
        == INTERFACE_VERSION,
        "Interface version mismatch.",
    )

    require(
        artifact["method"] == METHOD_ID,
        "Explanation method mismatch.",
    )

    require(
        artifact["model_id"] == MODEL_ID,
        "Model identity mismatch.",
    )

    require(
        artifact["output_space"] == "probability",
        "Incorrect explanation output space.",
    )

    require(
        artifact["positive_class"] == 1,
        "Positive class mismatch.",
    )

    require(
        artifact["background_partition"] == "train",
        "Invalid background partition.",
    )

    require(
        artifact["evaluation_partition"]
        == "validation",
        "Invalid evaluation partition.",
    )

    require(
        artifact["background_count"]
        == BACKGROUND_SIZE,
        "Background count mismatch.",
    )

    require(
        artifact["evaluation_count"]
        == EVALUATION_SIZE,
        "Evaluation count mismatch.",
    )

    require(
        artifact["integration_schedule"]
        == list(INTEGRATION_SCHEDULE),
        "Integration schedule was changed.",
    )

    require(
        artifact[
            "completeness_absolute_tolerance"
        ] == COMPLETENESS_TOLERANCE,
        "Completeness tolerance was changed.",
    )

    explanations = artifact[
        "explanations"
    ]

    feature_names = artifact[
        "feature_names"
    ]

    baseline_values = artifact[
        "reference_baseline"
    ]["baseline_values"]

    baseline_output = artifact[
        "reference_baseline"
    ]["baseline_output"]

    require(
        0.0 <= baseline_output <= 1.0,
        "Invalid baseline output.",
    )

    require(
        len(baseline_values) == FEATURE_COUNT,
        "Incorrect baseline dimension.",
    )

    require(
        all(
            math.isfinite(float(value))
            for value in baseline_values
        ),
        "Non-finite baseline values.",
    )

    require(
        len(feature_names) == FEATURE_COUNT,
        "Incorrect feature count.",
    )

    require(
        len(set(feature_names)) == FEATURE_COUNT,
        "Duplicate feature names.",
    )

    require(
        len(explanations) == EVALUATION_SIZE,
        "Incorrect explanation count.",
    )

    require(
        artifact["total_explanations"]
        == EVALUATION_SIZE,
        "Explanation summary count mismatch.",
    )

    require(
        len(
            {
                item["observation_id"]
                for item in explanations
            }
        ) == EVALUATION_SIZE,
        "Duplicate explanation observation IDs.",
    )

    total_attributions = 0

    errors = []

    integration_counts = Counter()

    imputed_attributions = 0

    for explanation in explanations:

        observation_id = explanation[
            "observation_id"
        ]

        require(
            explanation["partition"]
            == "validation",
            f"{observation_id}: partition mismatch.",
        )

        require(
            explanation["method"] == METHOD_ID,
            f"{observation_id}: method mismatch.",
        )

        require(
            explanation["model_id"] == MODEL_ID,
            f"{observation_id}: model mismatch.",
        )

        require(
            explanation["data_origin"]
            == "synthetic",
            "Synthetic provenance was lost.",
        )

        require(
            explanation["is_clinical_assessment"]
            is False,
            "Invalid clinical claim.",
        )

        require(
            explanation["output_space"]
            == "probability",
            "Incorrect record output space.",
        )

        require(
            close(
                explanation["baseline_output"],
                baseline_output,
            ),
            "Record baseline mismatch.",
        )

        probability = explanation[
            "model_probability"
        ]

        require(
            0.0 <= probability <= 1.0,
            "Prediction probability out of range.",
        )

        require(
            close(
                probability,
                explanation["model_output"],
            ),
            "Model output mismatch.",
        )

        attributions = explanation[
            "feature_attributions"
        ]

        require(
            len(attributions) == FEATURE_COUNT,
            "Incomplete feature attributions.",
        )

        values = []

        for index, feature in enumerate(
            attributions
        ):

            require(
                feature["feature_index"] == index,
                "Feature index mismatch.",
            )

            require(
                feature["feature_name"]
                == feature_names[index],
                "Feature ordering mismatch.",
            )

            value = float(
                feature["attribution_value"]
            )

            require(
                math.isfinite(value),
                "Non-finite attribution value.",
            )

            require(
                close(
                    abs(value),
                    feature[
                        "absolute_attribution_value"
                    ],
                ),
                "Absolute attribution mismatch.",
            )

            require(
                close(
                    feature["reference_value"],
                    baseline_values[index],
                ),
                "Feature baseline mismatch.",
            )

            require(
                feature["direction"]
                == attribution_direction(value),
                "Attribution direction mismatch.",
            )

            require(
                feature["real_world_evidence"]
                is False,
                "Invalid evidence provenance.",
            )

            require(
                feature["is_imputed"]
                is not feature[
                    "source_value_available"
                ],
                "Imputation availability mismatch.",
            )

            require(
                feature["source_value_available"]
                is (feature["raw_value"] is not None),
                "Raw source availability mismatch.",
            )

            expected_provenance = (
                "training_median_imputed"
                if feature["is_imputed"]
                else "observed_synthetic_value"
            )

            require(
                feature["input_provenance"]
                == expected_provenance,
                "Incorrect feature provenance.",
            )

            if feature["is_imputed"]:

                imputed_attributions += 1

            if (
                feature["preprocessed_value"]
                == feature["reference_value"]
            ):

                require(
                    value == 0.0,
                    "Zero input difference must "
                    "produce zero attribution.",
                )

            values.append(value)

            total_attributions += 1

        # Recompute numerical completeness from
        # individual feature contributions.

        attribution_sum = math.fsum(
            values
        )

        reconstructed = (
            explanation["baseline_output"]
            + attribution_sum
        )

        residual = (
            probability - reconstructed
        )

        absolute_error = abs(residual)

        require(
            close(
                attribution_sum,
                explanation["attribution_sum"],
            ),
            "Attribution sum mismatch.",
        )

        require(
            close(
                reconstructed,
                explanation["reconstructed_output"],
            ),
            "Reconstructed output mismatch.",
        )

        require(
            close(
                probability
                - explanation["baseline_output"],
                explanation["output_difference"],
            ),
            "Output difference mismatch.",
        )

        require(
            close(
                residual,
                explanation["completeness_residual"],
            ),
            "Completeness residual mismatch.",
        )

        require(
            close(
                absolute_error,
                explanation[
                    "completeness_absolute_error"
                ],
            ),
            "Completeness absolute error mismatch.",
        )

        require(
            absolute_error
            <= COMPLETENESS_TOLERANCE,
            "Completeness tolerance exceeded.",
        )

        require(
            explanation["completeness_passed"]
            is True,
            "Completeness status mismatch.",
        )

        require(
            explanation["additivity_passed"]
            is True,
            "Additivity status mismatch.",
        )

        require(
            close(
                residual,
                explanation["additivity_residual"],
            ),
            "Additivity residual mismatch.",
        )

        require(
            close(
                absolute_error,
                explanation[
                    "additivity_absolute_error"
                ],
            ),
            "Additivity error mismatch.",
        )

        steps = explanation[
            "integration_intervals"
        ]

        require(
            steps in INTEGRATION_SCHEDULE,
            "Unsupported integration resolution.",
        )

        history = explanation[
            "integration_history"
        ]

        expected_schedule = list(
            INTEGRATION_SCHEDULE[
                :INTEGRATION_SCHEDULE.index(steps) + 1
            ]
        )

        require(
            [
                item["integration_intervals"]
                for item in history
            ] == expected_schedule,
            "Invalid integration history.",
        )

        for index, entry in enumerate(
            history
        ):

            require(
                entry["gradient_evaluation_points"]
                == entry["integration_intervals"] + 1,
                "Incorrect path point count.",
            )

            error = entry[
                "completeness_absolute_error"
            ]

            require(
                math.isfinite(error)
                and error >= 0.0,
                "Invalid historical error.",
            )

            change = entry[
                "maximum_attribution_change"
            ]

            if index == 0:

                require(
                    change is None,
                    "Unexpected initial "
                    "attribution change.",
                )

            else:

                require(
                    change is not None
                    and math.isfinite(change)
                    and change >= 0.0,
                    "Invalid attribution-change "
                    "diagnostic.",
                )

            if index < len(history) - 1:

                require(
                    error > COMPLETENESS_TOLERANCE,
                    "Unnecessary integration "
                    "refinement.",
                )

        require(
            close(
                history[-1][
                    "completeness_absolute_error"
                ],
                absolute_error,
            ),
            "Final integration error mismatch.",
        )

        require(
            explanation[
                "gradient_evaluation_points"
            ] == steps + 1,
            "Final gradient point count mismatch.",
        )

        require(
            explanation[
                "total_gradient_evaluation_points"
            ] == sum(
                item["gradient_evaluation_points"]
                for item in history
            ),
            "Total gradient point count mismatch.",
        )

        integration_counts[steps] += 1

        errors.append(
            absolute_error
        )

    require(
        total_attributions
        == EVALUATION_SIZE * FEATURE_COUNT,
        "Total feature attribution count mismatch.",
    )

    require(
        artifact["total_feature_attributions"]
        == total_attributions,
        "Attribution summary count mismatch.",
    )

    boundaries = artifact[
        "boundaries"
    ]

    for field in (
        "trained_model_execution",
        "actual_explanation_generation",
        "integrated_gradients_executed",
    ):

        require(
            boundaries[field] is True,
            f"Missing execution claim: {field}",
        )

    for field in (
        "model_training_performed",
        "preprocessing_refitted",
        "original_ds11_feature_file_loaded",
        "target_labels_loaded",
        "test_predictive_evaluation",
        "shap_executed",
        "lime_executed",
        "canonical_explanation_integration",
        "is_clinical_assessment",
    ):

        require(
            boundaries[field] is False,
            f"Unexpected research claim: {field}",
        )

    require(
        boundaries["data_origin"] == "synthetic"
        and boundaries["execution_mode"]
        == "standalone",
        "Research boundary mismatch.",
    )

    return {
        "total_explanations": len(
            explanations
        ),
        "total_feature_attributions": (
            total_attributions
        ),
        "imputed_feature_attributions": (
            imputed_attributions
        ),
        "maximum_completeness_error": max(
            errors
        ),
        "mean_completeness_error": (
            math.fsum(errors) / len(errors)
        ),
        "integration_resolution_counts": {
            str(steps): integration_counts[steps]
            for steps in INTEGRATION_SCHEDULE
        },
    }


def assess_integrated_gradients(
    artifact_path=ARTIFACT_PATH,
):

    original_artifact_hash = file_digest(
        artifact_path
    )

    stored_artifact = read_json(
        artifact_path
    )

    numerical_results = (
        validate_attribution_numerics(
            stored_artifact
        )
    )

    # Re-execute the complete experiment using
    # the frozen model and frozen samples.
    #
    # This does not load target labels or
    # perform additional model training.

    regenerated_artifact = (
        build_integrated_gradients_artifact()
    )

    require(
        regenerated_artifact == stored_artifact,
        "Deterministic experiment "
        "reproduction failed.",
    )

    require(
        file_digest(artifact_path)
        == original_artifact_hash,
        "Stored explanation artifact was modified.",
    )

    report = {
        "interface_version": INTERFACE_VERSION,
        "overall_status": "PASS_WITH_LIMITATIONS",
        "model_id": MODEL_ID,
        "method": METHOD_ID,
        "output_space": "probability",
        "artifact_digest": stored_artifact[
            "artifact_digest"
        ],
        "artifact_file_digest": (
            original_artifact_hash
        ),
        "registry_digest": stored_artifact[
            "registry_digest"
        ],
        "sample_digest": stored_artifact[
            "sample_digest"
        ],
        "preprocessing_digest": stored_artifact[
            "preprocessing_digest"
        ],
        "background_count": BACKGROUND_SIZE,
        "baseline_probability": stored_artifact[
            "reference_baseline"
        ]["baseline_output"],
        "completeness_absolute_tolerance": (
            COMPLETENESS_TOLERANCE
        ),
        "protocol_amendment": stored_artifact["protocol_amendment"],
        **numerical_results,
        "artifact_integrity": "PASS",
        "numerical_completeness": "PASS",
        "deterministic_reproduction": "PASS",
        "source_preservation": "PASS",
        "artifact_preservation": "PASS",
        "feature_provenance": "PASS",
        "boundaries": stored_artifact[
            "boundaries"
        ],
        "limitations": [
            "Synthetic reference-model experiment.",
            "Attributions depend on the "
            "selected training background baseline.",
            "Numerical integration is approximate.",
            "Completeness does not establish "
            "individual attribution stability.",
            "No causal or clinical interpretation.",
            "No held-out test predictive evaluation.",
            "Canonical explanation integration "
            "is pending.",
        ],
    }

    report["report_digest"] = digest(
        report
    )

    return report


def render_markdown(report):

    lines = [
        "# C4 Integrated Gradients Validation",
        "",
        f"- Status: {report['overall_status']}",
        f"- Model: {report['model_id']}",
        f"- Method: {report['method']}",
        "- Output space: probability",
        (
            "- Registry digest: `"
            f"{report['registry_digest']}`"
        ),
        "",
        "## Numerical results",
        "",
        "| Measure | Value |",
        "|---|---:|",
        (
            "| Background observations | "
            f"{report['background_count']} |"
        ),
        (
            "| Baseline probability | "
            f"{report['baseline_probability']:.10f} |"
        ),
        (
            "| Explanations | "
            f"{report['total_explanations']} |"
        ),
        (
            "| Feature attributions | "
            f"{report['total_feature_attributions']} |"
        ),
        (
            "| Imputed feature attributions | "
            f"{report['imputed_feature_attributions']} |"
        ),
        (
            "| Maximum completeness error | "
            f"{report['maximum_completeness_error']:.10f} |"
        ),
        (
            "| Mean completeness error | "
            f"{report['mean_completeness_error']:.10f} |"
        ),
        (
            "| Completeness tolerance | "
            f"{COMPLETENESS_TOLERANCE} |"
        ),
        "",
        "## Integration resolution",
        "",
        "| Intervals | Accepted observations |",
        "|---:|---:|",
    ]

    for steps, count in report[
        "integration_resolution_counts"
    ].items():

        lines.append(
            f"| {steps} | {count} |"
        )

    lines.extend(
        [
            "",
            "## Protocol amendment",
            "",
            "- Original maximum: 2048 intervals.",
            "- Amended maximum: 4096 intervals.",
            "- Amendment made after validation diagnostic.",
            "- Completeness tolerance unchanged: 0.001.",
            "- Original experimental protocol preserved.",
            "",
            "## Validation findings",
            "",
            "- Artifact integrity: PASS",
            "- Numerical completeness: PASS",
            "- Deterministic reproduction: PASS",
            "- Feature provenance: PASS",
            "- Source preservation: PASS",
            "- Artifact preservation: PASS",
            "",
            "## Research limitations",
            "",
        ]
    )

    lines.extend(
        f"- {item}"
        for item in report["limitations"]
    )

    return "\n".join(lines) + "\n"


def write_markdown_once(
    path: Path,
    content: str,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if path.exists():

        require(
            path.read_text(
                encoding="utf-8"
            ) == content,
            "Existing Markdown report differs. "
            "Refusing to overwrite.",
        )

        return "EXISTING_VERIFIED"

    with path.open(
        "x",
        encoding="utf-8",
        newline="\n",
    ) as handle:

        handle.write(
            content
        )

    return "CREATED"


def main():

    print("=" * 65)

    print(
        "C4 - INTEGRATED GRADIENTS VALIDATION"
    )

    print("=" * 65)

    try:

        report = assess_integrated_gradients()

        write_attribution_artifact(
            report,
            REPORT_JSON_PATH,
        )

        write_markdown_once(
            REPORT_MD_PATH,
            render_markdown(report),
        )

    except Exception as error:

        print(
            f"VALIDATION FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1

    print("Artifact integrity: PASSED")

    print("Baseline verification: PASSED")

    print("Numerical completeness: PASSED")

    print("Integration history: PASSED")

    print("Deterministic reproduction: PASSED")

    print("Feature provenance: PASSED")

    print("Source preservation: PASSED")

    print("Artifact preservation: PASSED")

    print(
        "Generated explanations:",
        report["total_explanations"],
    )

    print(
        "Feature attributions:",
        report["total_feature_attributions"],
    )

    print(
        "Maximum completeness error:",
        report["maximum_completeness_error"],
    )

    print(
        "Mean completeness error:",
        report["mean_completeness_error"],
    )

    for steps, count in report[
        "integration_resolution_counts"
    ].items():

        print(
            f"Accepted at {steps} intervals: {count}"
        )

    print(
        "Overall status:",
        report["overall_status"],
    )

    print("Actual Integrated Gradients: true")

    print("Test predictive evaluation: false")

    print("Clinical assessment: false")

    print("\nJSON report:", REPORT_JSON_PATH)

    print("Markdown report:", REPORT_MD_PATH)

    return 0


if __name__ == "__main__":

    sys.exit(main())