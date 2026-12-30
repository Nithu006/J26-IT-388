from __future__ import annotations

import json
import math
import sys

from pathlib import Path

from scipy.special import expit

from reference_linear_attributions import (
    ROOT_DIR,
    INTERFACE_VERSION,
    ARTIFACT_PATH,
    MODEL_ID,
    METHOD_ID,
    OUTPUT_SPACE,
    ATTRIBUTION_TOLERANCE,
    FEATURE_COUNT,
    BACKGROUND_SIZE,
    EVALUATION_SIZE,
    attribution_direction,
    build_attribution_artifact,
    require,
)

from reference_explanation_samples import (
    digest,
    read_json,
    file_digest,
)


REPORT_DIR = ROOT_DIR / "reports/explainability"


def check_scalar(
    actual,
    expected,
    message,
):

    require(
        math.isfinite(actual)
        and math.isfinite(expected)
        and math.isclose(
            actual,
            expected,
            rel_tol=0.0,
            abs_tol=ATTRIBUTION_TOLERANCE,
        ),
        message,
    )


def validate_attribution_artifact(
    artifact,
    expected,
):

    body = dict(artifact)

    recorded_digest = body.pop(
        "artifact_digest",
        None,
    )

    require(
        digest(body) == recorded_digest,
        "Attribution artifact integrity mismatch.",
    )

    # A valid checksum on its own is insufficient.
    # Compare against independent artifact generation.

    require(
        artifact == expected,
        "Attribution reconstruction mismatch.",
    )

    require(
        artifact["interface_version"]
        == INTERFACE_VERSION
        and artifact["model_id"] == MODEL_ID
        and artifact["method"] == METHOD_ID
        and artifact["output_space"] == OUTPUT_SPACE,
        "Unexpected attribution identity.",
    )

    require(
        artifact["background_partition"] == "train"
        and artifact["evaluation_partition"] == "validation"
        and artifact["background_count"] == BACKGROUND_SIZE
        and artifact["evaluation_count"] == EVALUATION_SIZE,
        "Unexpected experiment partition inventory.",
    )

    require(
        artifact["additivity_absolute_tolerance"]
        == ATTRIBUTION_TOLERANCE,
        "Unexpected attribution tolerance.",
    )

    names = artifact["feature_names"]

    reference = artifact["reference_baseline"]

    baseline = reference["baseline_output"]

    reference_mean = reference["reference_mean"]

    weights = artifact[
        "linear_parameters"
    ]["coefficients"]

    intercept = artifact[
        "linear_parameters"
    ]["intercept"]

    records = artifact["explanations"]

    require(
        len(names) == FEATURE_COUNT
        and len(set(names)) == FEATURE_COUNT
        and len(reference_mean) == FEATURE_COUNT
        and len(weights) == FEATURE_COUNT,
        "Invalid reference feature inventory.",
    )

    require(
        len(records) == EVALUATION_SIZE,
        "Invalid explanation record count.",
    )

    require(
        len({
            row["observation_id"]
            for row in records
        }) == EVALUATION_SIZE,
        "Duplicate explanation observation.",
    )

    require(
        len({
            row["participant_id"]
            for row in records
        }) == EVALUATION_SIZE,
        "Duplicate explanation participant.",
    )

    background_ids = artifact[
        "background_observation_ids"
    ]

    require(
        len(background_ids) == BACKGROUND_SIZE
        and len(set(background_ids)) == BACKGROUND_SIZE,
        "Invalid background observation inventory.",
    )

    require(
        not (
            set(background_ids)
            & {
                row["observation_id"]
                for row in records
            }
        ),
        "Background/evaluation observation overlap.",
    )

    # Independent scalar arithmetic using fsum.

    check_scalar(
        baseline,
        intercept + math.fsum(
            coefficient * value
            for coefficient, value in zip(
                weights,
                reference_mean,
                strict=True,
            )
        ),
        "Invalid reference baseline reconstruction.",
    )

    check_scalar(
        reference["sigmoid_of_baseline_output"],
        float(expit(baseline)),
        "Invalid reference sigmoid transformation.",
    )

    for record in records:

        require(
            record["partition"] == "validation"
            and record["method"] == METHOD_ID
            and record["output_space"] == OUTPUT_SPACE
            and record["data_origin"] == "synthetic"
            and record["clinical_assessment"] is False,
            "Invalid explanation record provenance.",
        )

        check_scalar(
            record["baseline_output"],
            baseline,
            "Record baseline mismatch.",
        )

        features = record[
            "feature_attributions"
        ]

        require(
            len(features) == FEATURE_COUNT,
            "Unexpected attribution vector dimension.",
        )

        contribution_values = []

        for index, feature in enumerate(features):

            require(
                feature["feature_index"] == index
                and feature["feature_name"]
                == names[index],
                "Attribution feature ordering mismatch.",
            )

            check_scalar(
                feature["coefficient"],
                weights[index],
                "Attribution coefficient mismatch.",
            )

            check_scalar(
                feature["reference_value"],
                reference_mean[index],
                "Attribution reference value mismatch.",
            )

            expected_value = (
                feature["coefficient"]
                * (
                    feature["preprocessed_value"]
                    - feature["reference_value"]
                )
            )

            attribution = feature[
                "attribution_value"
            ]

            check_scalar(
                attribution,
                expected_value,
                "Invalid individual feature attribution.",
            )

            check_scalar(
                feature["absolute_attribution_value"],
                abs(attribution),
                "Invalid absolute attribution.",
            )

            require(
                feature["direction"]
                == attribution_direction(attribution),
                "Invalid attribution direction.",
            )

            available = feature[
                "source_value_available"
            ]

            require(
                type(available) is bool
                and type(feature["is_imputed"]) is bool,
                "Invalid feature availability metadata.",
            )

            require(
                available
                == (feature["raw_value"] is not None)
                and feature["is_imputed"]
                == (not available),
                "Original feature availability mismatch.",
            )

            require(
                feature["input_provenance"] == (
                    "observed_synthetic_value"
                    if available
                    else "training_median_imputed"
                )
                and feature["real_world_evidence"] is False,
                "Incorrect feature provenance.",
            )

            contribution_values.append(
                attribution
            )

        contribution_sum = math.fsum(
            contribution_values
        )

        reconstructed = (
            baseline + contribution_sum
        )

        residual = (
            record["model_output"]
            - reconstructed
        )

        check_scalar(
            record["attribution_sum"],
            contribution_sum,
            "Invalid attribution sum.",
        )

        check_scalar(
            record["reconstructed_output"],
            reconstructed,
            "Invalid reconstructed output.",
        )

        check_scalar(
            record["model_output"],
            reconstructed,
            "Observed additivity failure.",
        )

        check_scalar(
            record["additivity_residual"],
            residual,
            "Incorrect recorded residual.",
        )

        check_scalar(
            record["additivity_absolute_error"],
            abs(
                record["additivity_residual"]
            ),
            "Incorrect absolute residual.",
        )

        require(
            record["additivity_absolute_error"]
            <= ATTRIBUTION_TOLERANCE
            and record["additivity_passed"] is True,
            "Explanation additivity gate failed.",
        )

        check_scalar(
            record["model_probability"],
            float(expit(
                record["model_output"]
            )),
            "Incorrect probability transformation.",
        )

    boundaries = artifact[
        "research_boundaries"
    ]

    require(
        boundaries["data_origin"] == "synthetic"
        and boundaries["actual_explanation_generation"] is True
        and boundaries["trained_model_execution"] is True,
        "Incorrect explanation execution provenance.",
    )

    for field in (
        "original_ds11_feature_file_loaded",
        "target_labels_loaded",
        "test_predictive_evaluation",
        "model_training_performed",
        "preprocessing_refitted",
        "canonical_explanation_integration",
        "causal_interpretation_established",
        "shap_library_executed",
        "lime_executed",
        "integrated_gradients_executed",
        "clinical_assessment",
    ):

        require(
            boundaries[field] is False,
            f"Unexpected research boundary: {field}",
        )


def summarize_attributions(artifact):

    records = artifact["explanations"]

    contributions = [
        feature
        for record in records
        for feature in record["feature_attributions"]
    ]

    imputed = [
        feature
        for feature in contributions
        if feature["is_imputed"]
    ]

    observed = [
        feature
        for feature in contributions
        if feature["source_value_available"]
    ]

    feature_summary = []

    for name in artifact["feature_names"]:

        matching = [
            feature
            for feature in contributions
            if feature["feature_name"] == name
        ]

        values = [
            feature["attribution_value"]
            for feature in matching
        ]

        feature_summary.append({
            "feature_name": name,
            "attribution_count": len(matching),
            "mean_signed_attribution": (
                math.fsum(values) / len(values)
            ),
            "mean_absolute_attribution": (
                math.fsum(
                    abs(value)
                    for value in values
                ) / len(values)
            ),
            "imputed_count": sum(
                feature["is_imputed"]
                for feature in matching
            ),
        })

    errors = [
        row["additivity_absolute_error"]
        for row in records
    ]

    return {
        "explanation_count": len(records),
        "participant_count": len({
            row["participant_id"]
            for row in records
        }),
        "total_feature_attributions": len(
            contributions
        ),
        "observed_feature_attributions": len(
            observed
        ),
        "imputed_feature_attributions": len(
            imputed
        ),
        "positive_attributions": sum(
            feature["attribution_value"] > 0
            for feature in contributions
        ),
        "negative_attributions": sum(
            feature["attribution_value"] < 0
            for feature in contributions
        ),
        "zero_attributions": sum(
            feature["attribution_value"] == 0
            for feature in contributions
        ),
        "additivity_passed_count": sum(
            row["additivity_passed"]
            for row in records
        ),
        "maximum_additivity_error": max(errors),
        "mean_additivity_error": (
            math.fsum(errors) / len(errors)
        ),
        "feature_summary": feature_summary,
    }


def assess_linear_attributions(path=ARTIFACT_PATH):

    initial_digest = file_digest(path)

    artifact = read_json(path)

    expected = build_attribution_artifact()

    validate_attribution_artifact(
        artifact,
        expected,
    )

    repeated = build_attribution_artifact()

    require(
        repeated == expected,
        "Non-deterministic attribution reconstruction.",
    )

    require(
        file_digest(path) == initial_digest,
        "Saved attribution artifact changed.",
    )

    summary = summarize_attributions(
        artifact
    )

    require(
        summary["total_feature_attributions"]
        == EVALUATION_SIZE * FEATURE_COUNT,
        "Unexpected total attribution count.",
    )

    require(
        summary["observed_feature_attributions"]
        + summary["imputed_feature_attributions"]
        == summary["total_feature_attributions"],
        "Attribution provenance inventory mismatch.",
    )

    report = {
        "interface_version": INTERFACE_VERSION,
        "overall_status": "PASS_WITH_LIMITATIONS",
        "method": METHOD_ID,
        "model_id": artifact["model_id"],
        "model_version": artifact["model_version"],
        "output_space": OUTPUT_SPACE,
        "dataset_id": artifact["dataset_id"],
        "registry_digest": artifact[
            "registry_digest"
        ],
        "sample_digest": artifact[
            "sample_digest"
        ],
        "artifact_digest": artifact[
            "artifact_digest"
        ],
        "background_count": artifact[
            "background_count"
        ],
        "reference_baseline": artifact[
            "reference_baseline"
        ],
        "additivity_absolute_tolerance": (
            ATTRIBUTION_TOLERANCE
        ),
        "summary": summary,
        "checks": {
            "artifact_integrity": "PASS",
            "deterministic_reconstruction": "PASS",
            "reference_baseline": "PASS",
            "model_output_equivalence": "PASS",
            "feature_attribution_formula": "PASS",
            "additivity": "PASS",
            "probability_link": "PASS",
            "missingness_preservation": "PASS",
            "feature_order": "PASS",
            "source_preservation": "PASS",
            "artifact_preservation": "PASS",
        },
        "research_boundaries": artifact[
            "research_boundaries"
        ],
    }

    report["report_digest"] = digest(
        report
    )

    return report


def render_markdown(report):

    summary = report["summary"]

    reference = report["reference_baseline"]

    lines = [
        "# C4 Exact Linear Attribution Validation",
        "",
        f"- Status: {report['overall_status']}",
        f"- Model: {report['model_id']}",
        f"- Dataset: {report['dataset_id']}",
        f"- Method: {report['method']}",
        f"- Output space: {report['output_space']}",
        f"- Registry digest: `{report['registry_digest']}`",
        f"- Sample digest: `{report['sample_digest']}`",
        f"- Artifact digest: `{report['artifact_digest']}`",
        "",
        "## Reference background",
        "",
        f"- Background count: {report['background_count']}",
        f"- Strategy: {reference['strategy']}",
        f"- Baseline log-odds: {reference['baseline_output']}",
        "- Sigmoid of baseline log-odds: "
        f"{reference['sigmoid_of_baseline_output']}",
        "- Mean background probability: "
        f"{reference['mean_background_probability']}",
        "",
        "## Explanation summary",
        "",
    ]

    for name, value in summary.items():

        if name != "feature_summary":

            lines.append(
                f"- {name}: {value}"
            )

    lines.extend([
        "",
        "## Feature attribution diagnostics",
        "",
        "| Feature | Mean signed attribution | "
        "Mean absolute attribution | Imputed count |",
        "|---|---:|---:|---:|",
    ])

    for feature in summary["feature_summary"]:

        lines.append(
            f"| {feature['feature_name']} | "
            f"{feature['mean_signed_attribution']:.8f} | "
            f"{feature['mean_absolute_attribution']:.8f} | "
            f"{feature['imputed_count']} |"
        )

    lines.extend([
        "",
        "## Validation results",
        "",
    ])

    for name, status in report["checks"].items():

        lines.append(
            f"- {name}: {status}"
        )

    lines.extend([
        "",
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
        "Actual mathematical feature attributions were generated "
        "from a trained synthetic reference model.",
        "",
        "Attributions describe model behavior in log-odds space. "
        "They are not causal effects or observed real-world evidence.",
        "",
        "Imputed feature contributions remain explicitly identified. "
        "The mean of background probabilities is not necessarily "
        "equal to the sigmoid of mean background log-odds.",
        "",
        "Additivity is verified for the exact linear model. "
        "Broader explanation quality evaluation remains pending.",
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
        / "reference_linear_attributions_report.json"
    )

    markdown_path = (
        output_dir
        / "reference_linear_attributions_report.md"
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
    print("C4 - EXACT LINEAR ATTRIBUTION VALIDATION")
    print("=" * 65)

    try:

        report = assess_linear_attributions()

        json_path, markdown_path = write_reports(
            report
        )

    except Exception as error:

        print(
            f"VALIDATION FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1

    for check, status in report["checks"].items():

        print(f"{check}: {status}")

    print()

    for name, value in report["summary"].items():

        if name != "feature_summary":

            print(f"{name}: {value}")

    print()

    print("Model:", report["model_id"])

    print("Output space:", report["output_space"])

    print("Actual explanation generation: true")
    print("Test predictive evaluation: false")
    print("Clinical assessment: false")

    print("Overall status:", report["overall_status"])

    print("JSON report:", json_path)

    print("Markdown report:", markdown_path)

    return 0


if __name__ == "__main__":

    sys.exit(main())