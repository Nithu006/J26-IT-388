
from __future__ import annotations

import sys

from copy import deepcopy
from pathlib import Path

import numpy as np

from reference_logistic import (
    ROOT_DIR,
    OUTPUT_DIR,
    MODEL_ID,
    MODEL_VERSION,
    DEVELOPMENT_PARTITIONS,
    load_config,
    require_valid_config,
    load_development_data,
    snapshot_model_sources,
    matrix_digest,
    train_logistic,
    validate_model_parameters,
    predict_probability,
    evaluate_development_partition,
    calculate_metrics,
    stable_digest,
    file_digest,
    read_json,
    write_json,
    require,
)


REPORT_DIR = ROOT_DIR / "reports/modeling"


def verify_model_reconstruction(
    persisted,
    reconstructed,
):

    validate_model_parameters(persisted)

    validate_model_parameters(reconstructed)

    np.testing.assert_allclose(
        persisted["coefficients"],
        reconstructed["coefficients"],
        rtol=1e-10,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        persisted["intercept"],
        reconstructed["intercept"],
        rtol=1e-10,
        atol=1e-12,
    )

    first = deepcopy(persisted)

    second = deepcopy(reconstructed)

    for record in (first, second):

        record.pop("model_digest")
        record.pop("coefficients")
        record.pop("intercept")

    require(
        first == second,
        "Model reconstruction metadata mismatch.",
    )

    return "PASS"


def verify_probability_equivalence(
    development,
    parameters,
    classifier,
):

    results = {}

    for partition in DEVELOPMENT_PARTITIONS:

        data = development[partition]

        probabilities = predict_probability(
            data["X"],
            parameters,
        )

        expected = classifier.predict_proba(
            data["X"]
        )[:, 1]

        np.testing.assert_allclose(
            probabilities,
            expected,
            rtol=1e-10,
            atol=1e-12,
        )

        results[partition] = {
            "status": "PASS",
            "maximum_absolute_difference": float(
                np.max(
                    np.abs(probabilities - expected)
                )
            ),
        }

    return results


def verify_validation_isolation(
    development,
    preprocessing,
    parameters,
):

    modified = deepcopy(development)

    validation = modified["validation"]

    validation["X"] = (
        validation["X"] * -1.0 + 5.0
    )

    validation["y"] = (
        1 - validation["y"]
    )

    require(
        matrix_digest(validation)
        != matrix_digest(
            development["validation"]
        ),
        "Validation perturbation changed no data.",
    )

    require(
        matrix_digest(modified["train"])
        == matrix_digest(
            development["train"]
        ),
        "Training matrix changed unexpectedly.",
    )

    repeated, _ = train_logistic(
        modified["train"],
        preprocessing,
    )

    verify_model_reconstruction(
        parameters,
        repeated,
    )

    return {
        "status": "PASS",
        "validation_feature_cells_modified": int(
            np.count_nonzero(
                validation["X"]
                != development["validation"]["X"]
            )
        ),
        "validation_labels_modified": int(
            len(validation["y"])
        ),
        "training_matrix_unchanged": True,
        "model_parameters_unchanged_within_tolerance": True,
    }


def build_coefficient_summary(parameters):

    rows = []

    for name, coefficient in zip(
        parameters["feature_names"],
        parameters["coefficients"],
        strict=True,
    ):

        rows.append({
            "feature_name": name,
            "coefficient": coefficient,
            "absolute_coefficient": abs(
                coefficient
            ),
            "direction": (
                "positive"
                if coefficient > 0
                else "negative"
                if coefficient < 0
                else "zero"
            ),
        })

    return sorted(
        rows,
        key=lambda row: (
            -row["absolute_coefficient"],
            row["feature_name"],
        ),
    )


def majority_baseline(
    training_data,
    validation_data,
):

    training_positive_rate = float(
        training_data["y"].mean()
    )

    majority_class = int(
        training_positive_rate >= 0.5
    )

    validation_accuracy = float(
        np.mean(
            validation_data["y"]
            == majority_class
        )
    )

    constant_probabilities = np.full(
        len(validation_data["y"]),
        training_positive_rate,
        dtype=np.float64,
    )

    probability_metrics = calculate_metrics(
        validation_data["y"],
        constant_probabilities,
    )

    return {
        "majority_class": majority_class,
        "validation_accuracy": validation_accuracy,
        "training_positive_rate": (
            training_positive_rate
        ),
        "constant_probability_brier_score": (
            probability_metrics["brier_score"]
        ),
        "constant_probability_log_loss": (
            probability_metrics["log_loss"]
        ),
    }


def assess_logistic(output_dir=OUTPUT_DIR):

    output_dir = Path(output_dir)

    before = snapshot_model_sources()

    config = load_config()

    require_valid_config(config)

    parameter_path = (
        output_dir / "model_parameters.json"
    )

    parameters = read_json(parameter_path)

    manifest = read_json(
        output_dir / "model_manifest.json"
    )

    body = dict(manifest)

    digest = body.pop("manifest_digest", None)

    require(
        stable_digest(body) == digest,
        "Model manifest digest mismatch.",
    )

    validate_model_parameters(parameters)

    development, preprocessing = (
        load_development_data()
    )

    expected_manifest = {
        "dataset_id": "DS11",
        "dataset_version": "1.0.0",
        "split_version": "1.0.0",
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "configuration_digest": stable_digest(config),
        "source_digests": before,
        "model_digest": parameters["model_digest"],
        "model_file_digest": file_digest(
            parameter_path
        ),
        "preprocessing_parameters_digest": (
            preprocessing["parameters_digest"]
        ),
        "training_matrix_digest": matrix_digest(
            development["train"]
        ),
        "validation_matrix_digest": matrix_digest(
            development["validation"]
        ),
        "training_partition": "train",
        "evaluation_partition": "validation",
        "training_observation_count": 2453,
        "validation_observation_count": 522,
        "test_predictive_evaluation_performed": False,
        "model_training_performed": True,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
    }

    require(
        canonical_json_safe(body)
        == canonical_json_safe(expected_manifest),
        "Unexpected model manifest metadata.",
    )

    require(
        parameters["training_matrix_digest"]
        == matrix_digest(
            development["train"]
        ),
        "Training matrix digest mismatch.",
    )

    require(
        parameters["preprocessing_parameters_digest"]
        == preprocessing["parameters_digest"],
        "Model preprocessing identity mismatch.",
    )

    reconstructed, classifier = train_logistic(
        development["train"],
        preprocessing,
        config,
    )

    reconstruction = verify_model_reconstruction(
        parameters,
        reconstructed,
    )

    equivalence = verify_probability_equivalence(
        development,
        parameters,
        classifier,
    )

    isolation = verify_validation_isolation(
        development,
        preprocessing,
        parameters,
    )

    metrics = {
        partition: evaluate_development_partition(
            development[partition],
            parameters,
        )
        for partition in DEVELOPMENT_PARTITIONS
    }

    baseline = majority_baseline(
        development["train"],
        development["validation"],
    )

    coefficients = build_coefficient_summary(
        parameters
    )

    require(
        before == snapshot_model_sources(),
        "Model source files changed during validation.",
    )

    report = {
        "report_version": "1.0.0",
        "dataset_id": "DS11",
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "overall_status": "PASS_WITH_LIMITATIONS",
        "manifest_integrity": "PASS",
        "model_reconstruction": reconstruction,
        "source_preservation": "PASS",
        "model_digest": parameters["model_digest"],
        "training_observation_count": 2453,
        "training_participant_count": 210,
        "validation_observation_count": 522,
        "validation_participant_count": 45,
        "feature_count": 12,
        "iterations": parameters["iterations"],
        "intercept": parameters["intercept"],
        "classification_threshold": 0.5,
        "probability_equivalence": equivalence,
        "validation_isolation": isolation,
        "metrics": metrics,
        "majority_baseline": baseline,
        "coefficient_summary": coefficients,
        "verification_boundaries": {
            "model_training_performed": True,
            "test_predictive_evaluation_performed": False,
            "hyperparameter_tuning_performed": False,
            "probability_calibration": "NOT_EVALUATED",
            "actual_shap_generated": False,
            "actual_lime_generated": False,
            "complete_target_leakage_prevention": (
                "NOT_ESTABLISHED"
            ),
            "empirical_generalization": "NOT_EVALUATED",
            "clinical_assessment": False,
        },
    }

    report["report_digest"] = stable_digest(
        report
    )

    return report


def canonical_json_safe(value):

    from reference_logistic import canonical_json

    return canonical_json(value)


def render_markdown(report):

    lines = [
        "# DS11 Logistic Regression Reference Model",
        "",
        f"Status: {report['overall_status']}",
        "",
        "## Model Information",
        "",
        f"- Model: {report['model_id']}",
        f"- Version: {report['model_version']}",
        f"- Training observations: "
        f"{report['training_observation_count']}",
        f"- Validation observations: "
        f"{report['validation_observation_count']}",
        f"- Features: {report['feature_count']}",
        f"- Iterations: {report['iterations']}",
        f"- Intercept: {report['intercept']:.6f}",
        "",
        "## Technical Verification",
        "",
        "- Manifest integrity: PASS",
        "- Model reconstruction: PASS",
        "- Source preservation: PASS",
        "- Validation isolation: PASS",
        "",
        "## Performance Metrics",
        "",
        "| Metric | Train | Validation |",
        "|---|---|---|",
    ]

    for name in (
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "roc_auc",
        "average_precision",
        "brier_score",
        "log_loss",
    ):

        lines.append(
            f"| {name} | "
            f"{report['metrics']['train'][name]:.6f} | "
            f"{report['metrics']['validation'][name]:.6f} |"
        )

    lines.extend([
        "",
        "## Confusion Matrices",
        "",
        "| Partition | TN | FP | FN | TP |",
        "|---|---|---|---|---|",
    ])

    for partition in DEVELOPMENT_PARTITIONS:

        matrix = report["metrics"][
            partition
        ]["confusion_matrix"]

        lines.append(
            f"| {partition} | "
            f"{matrix['tn']} | "
            f"{matrix['fp']} | "
            f"{matrix['fn']} | "
            f"{matrix['tp']} |"
        )

    lines.extend([
        "",
        "## Majority-Class Baseline",
        "",
    ])

    for key, value in report[
        "majority_baseline"
    ].items():

        lines.append(f"- {key}: {value}")

    lines.extend([
        "",
        "## Coefficient Summary",
        "",
        "| Feature | Coefficient | Absolute | Direction |",
        "|---|---|---|---|",
    ])

    for row in report["coefficient_summary"]:

        lines.append(
            f"| {row['feature_name']} | "
            f"{row['coefficient']:.6f} | "
            f"{row['absolute_coefficient']:.6f} | "
            f"{row['direction']} |"
        )

    lines.extend([
        "",
        "## Validation Isolation",
        "",
    ])

    for key, value in report[
        "validation_isolation"
    ].items():

        lines.append(f"- {key}: {value}")

    lines.extend([
        "",
        "## Research Boundaries",
        "",
    ])

    for key, value in report[
        "verification_boundaries"
    ].items():

        lines.append(f"- {key}: {value}")

    lines.extend([
        "",
        "Technical verification does not establish "
        "predictive superiority or clinical validity.",
        "",
        "Coefficient values are not SHAP or LIME "
        "attribution values.",
    ])

    return "\n".join(lines) + "\n"


def write_reports(report, output_dir=REPORT_DIR):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_json(
        output_dir / "reference_logistic_report.json",
        report,
    )

    (
        output_dir / "reference_logistic_report.md"
    ).write_text(
        render_markdown(report),
        encoding="utf-8",
    )


def main():

    print("=" * 65)
    print("C4 - LOGISTIC REGRESSION VALIDATION")
    print("=" * 65)

    try:

        report = assess_logistic()

        write_reports(report)

        print("Manifest integrity: PASSED")
        print("Model reconstruction: PASSED")
        print("Source preservation: PASSED")
        print("Validation isolation: PASSED")

        print(
            "Model iterations:",
            report["iterations"],
        )

        for partition in DEVELOPMENT_PARTITIONS:

            print(f"\nPARTITION: {partition}")

            for key, value in report[
                "metrics"
            ][partition].items():

                print(f"{key}: {value}")

        print("\nMAJORITY BASELINE")

        for key, value in report[
            "majority_baseline"
        ].items():

            print(f"{key}: {value}")

        print(
            "\nOverall status:",
            report["overall_status"],
        )

        print("Test predictive evaluation: false")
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
