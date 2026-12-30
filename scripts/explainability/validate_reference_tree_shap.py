from __future__ import annotations

import json
import math
import sys

from pathlib import Path

from scipy.special import expit

from reference_tree_shap import (
    ROOT_DIR,
    INTERFACE_VERSION,
    METHOD_ID,
    MODEL_IDS,
    MODEL_SPECS,
    FEATURE_COUNT,
    BACKGROUND_SIZE,
    EVALUATION_SIZE,
    ARTIFACT_PATH,
    build_tree_shap_artifact,
    require,
)

from reference_explanation_samples import (
    digest,
    read_json,
    file_digest,
)

from reference_linear_attributions import (
    attribution_direction,
)


REPORT_DIR = ROOT_DIR / "reports/explainability"


def check_scalar(
    actual,
    expected,
    tolerance,
    message,
):

    require(
        math.isfinite(actual)
        and math.isfinite(expected)
        and math.isclose(
            actual,
            expected,
            rel_tol=0.0,
            abs_tol=tolerance,
        ),
        message,
    )


def validate_model_experiment(
    experiment,
    feature_names,
):

    model_id = experiment[
        "model"
    ]["model_id"]

    require(
        model_id in MODEL_SPECS,
        "Unexpected TreeSHAP model identity.",
    )

    spec = MODEL_SPECS[model_id]

    tolerance = spec["tolerance"]

    require(
        experiment["method"] == METHOD_ID
        and experiment["output_space"]
        == spec["output_space"]
        and experiment["shap_model_output"]
        == spec["shap_model_output"]
        and experiment["feature_perturbation"]
        == "interventional"
        and experiment["approximate"] is False
        and experiment["positive_class"] == 1,
        "Unexpected TreeSHAP experimental settings.",
    )

    require(
        experiment["additivity_absolute_tolerance"]
        == tolerance,
        "Additivity tolerance mismatch.",
    )

    expected_shape = (
        [EVALUATION_SIZE, FEATURE_COUNT, 2]
        if model_id == "c4-reference-random-forest"
        else [EVALUATION_SIZE, FEATURE_COUNT]
    )

    require(
        experiment["original_shap_shape"]
        == expected_shape,
        "Unexpected original SHAP output dimensions.",
    )

    require(
        experiment["normalized_attribution_shape"]
        == [
            EVALUATION_SIZE,
            FEATURE_COUNT,
        ],
        "Invalid normalized attribution matrix.",
    )

    reference = experiment[
        "reference_baseline"
    ]

    baseline = reference["baseline_output"]

    check_scalar(
        baseline,
        reference[
            "mean_background_model_output"
        ],
        tolerance,
        "TreeSHAP reference baseline mismatch.",
    )

    records = experiment["explanations"]

    require(
        len(records) == EVALUATION_SIZE,
        "Unexpected explanation count.",
    )

    require(
        len({
            row["observation_id"]
            for row in records
        }) == EVALUATION_SIZE,
        "Duplicate explanation observations.",
    )

    require(
        len({
            row["participant_id"]
            for row in records
        }) == EVALUATION_SIZE,
        "Duplicate explanation participants.",
    )

    for record in records:

        require(
            record["partition"] == "validation"
            and record["method"] == METHOD_ID
            and record["output_space"]
            == spec["output_space"]
            and record["data_origin"] == "synthetic"
            and record["clinical_assessment"] is False,
            "Invalid local explanation provenance.",
        )

        check_scalar(
            record["baseline_output"],
            baseline,
            tolerance,
            "Local explanation baseline mismatch.",
        )

        features = record[
            "feature_attributions"
        ]

        require(
            len(features) == FEATURE_COUNT,
            "Unexpected feature attribution count.",
        )

        values = []

        for index, feature in enumerate(features):

            require(
                feature["feature_index"] == index
                and feature["feature_name"]
                == feature_names[index],
                "Feature attribution order mismatch.",
            )

            attribution = feature[
                "attribution_value"
            ]

            require(
                type(attribution) in (int, float)
                and math.isfinite(attribution),
                "Invalid feature attribution value.",
            )

            check_scalar(
                feature["absolute_attribution_value"],
                abs(attribution),
                tolerance,
                "Incorrect absolute attribution.",
            )

            require(
                feature["direction"]
                == attribution_direction(attribution),
                "Incorrect attribution direction.",
            )

            available = feature[
                "source_value_available"
            ]

            require(
                type(available) is bool
                and type(feature["is_imputed"]) is bool
                and available
                == (feature["raw_value"] is not None)
                and feature["is_imputed"]
                == (not available),
                "Invalid availability or imputation metadata.",
            )

            require(
                feature["input_provenance"] == (
                    "observed_synthetic_value"
                    if available
                    else "training_median_imputed"
                )
                and feature["real_world_evidence"] is False,
                "Invalid explanation evidence provenance.",
            )

            require(
                math.isfinite(
                    feature["preprocessed_value"]
                ),
                "Invalid transformed feature.",
            )

            values.append(attribution)

        contribution_sum = math.fsum(
            values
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
            tolerance,
            "Invalid recorded contribution sum.",
        )

        check_scalar(
            record["reconstructed_output"],
            reconstructed,
            tolerance,
            "Invalid reconstructed output.",
        )

        check_scalar(
            record["model_output"],
            reconstructed,
            tolerance,
            "TreeSHAP additivity validation failed.",
        )

        check_scalar(
            record["additivity_residual"],
            residual,
            tolerance,
            "Invalid recorded additivity residual.",
        )

        check_scalar(
            record["additivity_absolute_error"],
            abs(
                record["additivity_residual"]
            ),
            tolerance,
            "Invalid recorded absolute error.",
        )

        require(
            abs(residual) <= tolerance
            and 0 <= record[
                "additivity_absolute_error"
            ] <= tolerance
            and record["additivity_passed"] is True,
            "Additivity error exceeds tolerance.",
        )

        probability = record[
            "model_probability"
        ]

        require(
            math.isfinite(probability)
            and 0.0 <= probability <= 1.0,
            "Invalid model probability.",
        )

        expected_probability = (
            record["model_output"]
            if model_id == "c4-reference-random-forest"
            else float(
                expit(record["model_output"])
            )
        )

        check_scalar(
            probability,
            expected_probability,
            1e-6,
            "Model output/probability link mismatch.",
        )


def validate_tree_shap_artifact(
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
        "TreeSHAP artifact integrity mismatch.",
    )

    require(
        artifact == expected,
        "TreeSHAP reconstruction mismatch.",
    )

    require(
        artifact["interface_version"]
        == INTERFACE_VERSION
        and artifact["method"] == METHOD_ID
        and artifact["model_count"] == 2,
        "Unexpected TreeSHAP artifact identity.",
    )

    require(
        artifact["background_partition"] == "train"
        and artifact["evaluation_partition"] == "validation"
        and artifact["background_count"] == BACKGROUND_SIZE
        and artifact["evaluation_count_per_model"]
        == EVALUATION_SIZE,
        "Unexpected experiment sampling policy.",
    )

    names = artifact["feature_names"]

    require(
        len(names) == FEATURE_COUNT
        and len(set(names)) == FEATURE_COUNT,
        "Invalid feature inventory.",
    )

    experiments = artifact[
        "model_experiments"
    ]

    require(
        tuple(
            result["model"]["model_id"]
            for result in experiments
        ) == MODEL_IDS,
        "Unexpected TreeSHAP model inventory.",
    )

    background_ids = artifact[
        "background_observation_ids"
    ]

    require(
        len(background_ids) == BACKGROUND_SIZE
        and len(set(background_ids))
        == BACKGROUND_SIZE,
        "Invalid background observation inventory.",
    )

    reference_evaluation = None

    for experiment in experiments:

        validate_model_experiment(
            experiment,
            names,
        )

        rows = [
            (
                record["observation_id"],
                record["participant_id"],
            )
            for record in experiment["explanations"]
        ]

        require(
            not (
                set(background_ids)
                & {
                    observation_id
                    for observation_id, _ in rows
                }
            ),
            "Background/evaluation observation overlap.",
        )

        if reference_evaluation is None:

            reference_evaluation = rows

        else:

            require(
                rows == reference_evaluation,
                "Cross-model evaluation sample mismatch.",
            )

    boundaries = artifact[
        "research_boundaries"
    ]

    require(
        boundaries["data_origin"] == "synthetic"
        and boundaries["execution_mode"] == "standalone"
        and boundaries["trained_model_execution"] is True
        and boundaries["actual_explanation_generation"] is True
        and boundaries["shap_library_executed"] is True
        and boundaries["tree_shap_executed"] is True,
        "Incorrect TreeSHAP execution provenance.",
    )

    for field in (
        "original_ds11_feature_file_loaded",
        "target_labels_loaded",
        "test_predictive_evaluation",
        "model_training_performed",
        "preprocessing_refitted",
        "automatic_model_fallback",
        "canonical_explanation_integration",
        "causal_interpretation_established",
        "clinical_assessment",
    ):

        require(
            boundaries[field] is False,
            f"Invalid TreeSHAP research boundary: {field}",
        )


def summarize_model(
    experiment,
    feature_names,
):

    records = experiment["explanations"]

    features = [
        feature
        for record in records
        for feature in record["feature_attributions"]
    ]

    errors = [
        record["additivity_absolute_error"]
        for record in records
    ]

    feature_summary = []

    for name in feature_names:

        matching = [
            feature
            for feature in features
            if feature["feature_name"] == name
        ]

        values = [
            feature["attribution_value"]
            for feature in matching
        ]

        feature_summary.append({
            "feature_name": name,
            "attribution_count": len(values),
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

    return {
        "model_id": experiment[
            "model"
        ]["model_id"],
        "output_space": experiment[
            "output_space"
        ],
        "original_shap_shape": experiment[
            "original_shap_shape"
        ],
        "baseline_output": experiment[
            "reference_baseline"
        ]["baseline_output"],
        "explanation_count": len(records),
        "participant_count": len({
            row["participant_id"]
            for row in records
        }),
        "total_feature_attributions": len(
            features
        ),
        "observed_feature_attributions": sum(
            feature["source_value_available"]
            for feature in features
        ),
        "imputed_feature_attributions": sum(
            feature["is_imputed"]
            for feature in features
        ),
        "positive_attributions": sum(
            feature["attribution_value"] > 0
            for feature in features
        ),
        "negative_attributions": sum(
            feature["attribution_value"] < 0
            for feature in features
        ),
        "zero_attributions": sum(
            feature["attribution_value"] == 0
            for feature in features
        ),
        "additivity_passed_count": sum(
            row["additivity_passed"]
            for row in records
        ),
        "additivity_absolute_tolerance": experiment[
            "additivity_absolute_tolerance"
        ],
        "maximum_additivity_error": max(errors),
        "mean_additivity_error": (
            math.fsum(errors) / len(errors)
        ),
        "feature_summary": feature_summary,
        "status": "PASS",
    }


def assess_tree_shap(path=ARTIFACT_PATH):

    before = file_digest(path)

    artifact = read_json(path)

    expected = build_tree_shap_artifact()

    validate_tree_shap_artifact(
        artifact,
        expected,
    )

    require(
        file_digest(path) == before,
        "Persisted TreeSHAP artifact changed.",
    )

    summaries = [
        summarize_model(
            experiment,
            artifact["feature_names"],
        )
        for experiment in artifact[
            "model_experiments"
        ]
    ]

    for summary in summaries:

        require(
            summary["explanation_count"]
            == EVALUATION_SIZE
            and summary["total_feature_attributions"]
            == EVALUATION_SIZE * FEATURE_COUNT
            and summary["additivity_passed_count"]
            == EVALUATION_SIZE,
            "Unexpected model explanation inventory.",
        )

        require(
            summary["observed_feature_attributions"]
            + summary["imputed_feature_attributions"]
            == summary["total_feature_attributions"],
            "Feature attribution provenance mismatch.",
        )

    report = {
        "interface_version": INTERFACE_VERSION,
        "overall_status": "PASS_WITH_LIMITATIONS",
        "method": METHOD_ID,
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
        "runtime_versions": artifact[
            "runtime_versions"
        ],
        "background_count": BACKGROUND_SIZE,
        "evaluation_count_per_model": EVALUATION_SIZE,
        "model_count": len(summaries),
        "total_explanations": sum(
            result["explanation_count"]
            for result in summaries
        ),
        "total_feature_attributions": sum(
            result["total_feature_attributions"]
            for result in summaries
        ),
        "model_results": summaries,
        "checks": {
            "artifact_integrity": "PASS",
            "deterministic_reconstruction": "PASS",
            "background_reference": "PASS",
            "model_output_equivalence": "PASS",
            "shap_output_dimensions": "PASS",
            "additivity": "PASS",
            "probability_link": "PASS",
            "cross_model_sample_alignment": "PASS",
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

    lines = [
        "# C4 TreeSHAP Explanation Validation",
        "",
        f"- Status: {report['overall_status']}",
        f"- Dataset: {report['dataset_id']}",
        f"- Method: {report['method']}",
        f"- SHAP version: {report['runtime_versions']['shap']}",
        f"- Models explained: {report['model_count']}",
        f"- Total explanations: {report['total_explanations']}",
        f"- Total attributions: {report['total_feature_attributions']}",
        f"- Registry digest: `{report['registry_digest']}`",
        f"- Sample digest: `{report['sample_digest']}`",
        "",
        "## Model results",
        "",
        "| Model | Output space | Explanations | "
        "Attributions | Maximum additivity error |",
        "|---|---|---:|---:|---:|",
    ]

    for result in report["model_results"]:

        lines.append(
            f"| {result['model_id']} | "
            f"{result['output_space']} | "
            f"{result['explanation_count']} | "
            f"{result['total_feature_attributions']} | "
            f"{result['maximum_additivity_error']:.10e} |"
        )

    for result in report["model_results"]:

        lines.extend([
            "",
            f"## {result['model_id']}",
            "",
            f"- Output space: {result['output_space']}",
            f"- Baseline: {result['baseline_output']}",
            "- Additivity tolerance: "
            f"{result['additivity_absolute_tolerance']}",
            "- Imputed feature attributions: "
            f"{result['imputed_feature_attributions']}",
            "",
            "| Feature | Mean signed attribution | "
            "Mean absolute attribution | Imputed count |",
            "|---|---:|---:|---:|",
        ])

        for feature in result["feature_summary"]:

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
        "Actual TreeSHAP explanations were generated from "
        "trained synthetic reference models.",
        "",
        "Random Forest contributions are expressed in probability "
        "space. XGBoost contributions are expressed in raw-margin space.",
        "",
        "Absolute attribution magnitudes across those output spaces "
        "must not be interpreted as directly comparable.",
        "",
        "Interventional perturbation does not establish causal effects.",
        "",
        "Imputed contributions do not represent observed evidence.",
        "",
        "No clinical validity or generalization is established.",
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
        / "reference_tree_shap_report.json"
    )

    markdown_path = (
        output_dir
        / "reference_tree_shap_report.md"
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
    print("C4 - TREE SHAP VALIDATION")
    print("=" * 65)

    try:

        report = assess_tree_shap()

        json_path, markdown_path = write_reports(
            report
        )

    except Exception as error:

        print(
            f"VALIDATION FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1

    for name, status in report["checks"].items():

        print(f"{name}: {status}")

    for result in report["model_results"]:

        print()

        for name, value in result.items():

            if name != "feature_summary":

                print(f"{name}: {value}")

    print()

    print(
        "Total explanations:",
        report["total_explanations"],
    )

    print(
        "Total feature attributions:",
        report["total_feature_attributions"],
    )

    print("Actual SHAP execution: true")
    print("Test predictive evaluation: false")
    print("Clinical assessment: false")

    print("Overall status:", report["overall_status"])

    print("JSON report:", json_path)
    print("Markdown report:", markdown_path)

    return 0


if __name__ == "__main__":

    sys.exit(main())