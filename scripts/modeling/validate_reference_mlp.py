from __future__ import annotations

import sys

from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np

from scipy.special import expit

from reference_mlp import (
    ROOT_DIR,
    OUTPUT_DIR,
    MODEL_ID,
    MODEL_VERSION,
    DEVELOPMENT_PARTITIONS,
    ARTIFACT_FILES,
    RTOL,
    ATOL,
    load_config,
    load_development_data,
    snapshot_model_sources,
    validate_model_metadata,
    validate_classifier,
    build_model_metadata,
    build_manifest,
    train_mlp,
    predict_margin,
    predict_probability,
    classifier_probability,
    evaluate_development_partition,
    matrix_digest,
    stable_digest,
    canonical_json,
    file_digest,
    read_json,
    write_json,
    require,
    library_versions,
)

from validate_reference_logistic import (
    majority_baseline,
)


REPORT_DIR = ROOT_DIR / "reports/modeling"


def snapshot_artifacts(output_dir):

    output_dir = Path(output_dir)

    snapshot = {}

    for name in ARTIFACT_FILES:

        path = output_dir / name

        require(
            path.is_file()
            and path.stat().st_size > 0,
            f"Missing or empty artifact: {name}",
        )

        snapshot[name] = file_digest(path)

    return snapshot


def load_verified_model(
    output_dir,
    development,
    preprocessing,
    source_digests,
):

    output_dir = Path(output_dir)

    snapshot_artifacts(output_dir)

    config = load_config()

    metadata = read_json(
        output_dir / "model_metadata.json"
    )

    manifest = read_json(
        output_dir / "model_manifest.json"
    )

    body = dict(manifest)

    digest = body.pop("manifest_digest", None)

    require(
        stable_digest(body) == digest,
        "Manifest digest mismatch.",
    )

    validate_model_metadata(metadata)

    expected = build_manifest(
        output_dir,
        config,
        metadata,
        development,
        preprocessing,
        source_digests,
    )

    require(
        canonical_json(manifest)
        == canonical_json(expected),
        "Unexpected model manifest metadata.",
    )

    require(
        metadata["training_matrix_digest"]
        == matrix_digest(development["train"]),
        "Training matrix digest mismatch.",
    )

    require(
        metadata["preprocessing_parameters_digest"]
        == preprocessing["parameters_digest"],
        "Preprocessing identity mismatch.",
    )

    require(
        metadata["library_versions"]
        == library_versions(),
        "Model runtime version mismatch.",
    )

    # Only load trusted locally generated models.
    # A matching hash does not make arbitrary
    # third-party joblib files safe.
    classifier = joblib.load(
        output_dir / "model.joblib"
    )

    validate_classifier(
        classifier,
        config,
    )

    reconstructed_metadata = build_model_metadata(
        classifier,
        development["train"],
        preprocessing,
        config,
        metadata["convergence_warnings"],
    )

    require(
        canonical_json(reconstructed_metadata)
        == canonical_json(metadata),
        "Persisted model metadata mismatch.",
    )

    return metadata, classifier


def verify_model_reconstruction(
    original,
    reconstructed,
):

    validate_model_metadata(original)
    validate_model_metadata(reconstructed)

    numerical_fields = {
        "network_parameters",
        "network_parameters_digest",
        "training_loss_curve",
        "final_training_loss",
        "model_digest",
    }

    original_identity = {
        key: value
        for key, value in original.items()
        if key not in numerical_fields
    }

    reconstructed_identity = {
        key: value
        for key, value in reconstructed.items()
        if key not in numerical_fields
    }

    require(
        canonical_json(original_identity)
        == canonical_json(reconstructed_identity),
        "Reconstructed model identity mismatch.",
    )

    maximum_difference = 0.0

    for group in ("weights", "biases"):

        for expected, actual in zip(
            original["network_parameters"][group],
            reconstructed["network_parameters"][group],
            strict=True,
        ):

            expected = np.asarray(expected)

            actual = np.asarray(actual)

            np.testing.assert_allclose(
                actual,
                expected,
                rtol=RTOL,
                atol=ATOL,
            )

            difference = float(
                np.max(
                    np.abs(expected - actual)
                )
            )

            maximum_difference = max(
                maximum_difference,
                difference,
            )

    np.testing.assert_allclose(
        original["training_loss_curve"],
        reconstructed["training_loss_curve"],
        rtol=RTOL,
        atol=ATOL,
    )

    np.testing.assert_allclose(
        original["final_training_loss"],
        reconstructed["final_training_loss"],
        rtol=RTOL,
        atol=ATOL,
    )

    return {
        "status": "PASS",
        "maximum_parameter_difference": (
            maximum_difference
        ),
        "loss_history_equivalence": True,
        "network_architecture_equivalence": True,
        "relative_tolerance": RTOL,
        "absolute_tolerance": ATOL,
    }


def verify_probability_equivalence(
    development,
    metadata,
    classifier,
    repeated_classifier,
):

    results = {}

    for partition in DEVELOPMENT_PARTITIONS:

        X = development[partition]["X"]

        original = classifier_probability(
            X,
            classifier,
        )

        independent = predict_probability(
            X,
            metadata,
        )

        repeated = classifier_probability(
            X,
            repeated_classifier,
        )

        margins = predict_margin(
            X,
            metadata,
        )

        np.testing.assert_allclose(
            original,
            independent,
            rtol=RTOL,
            atol=ATOL,
        )

        np.testing.assert_allclose(
            original,
            repeated,
            rtol=RTOL,
            atol=ATOL,
        )

        np.testing.assert_allclose(
            expit(margins),
            independent,
            rtol=RTOL,
            atol=ATOL,
        )

        results[partition] = {
            "status": "PASS",
            "observation_count": len(X),
            "forward_pass_maximum_difference": float(
                np.max(
                    np.abs(original - independent)
                )
            ),
            "reconstruction_maximum_difference": float(
                np.max(
                    np.abs(original - repeated)
                )
            ),
            "margin_transformation_maximum_difference": float(
                np.max(
                    np.abs(
                        expit(margins) - independent
                    )
                )
            ),
        }

    return {
        "status": "PASS",
        "partitions": results,
    }


def verify_validation_isolation(
    development,
    preprocessing,
    metadata,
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
        == matrix_digest(development["train"]),
        "Training matrix changed unexpectedly.",
    )

    reconstructed, repeated_classifier = train_mlp(
        modified["train"],
        preprocessing,
    )

    reconstruction = verify_model_reconstruction(
        metadata,
        reconstructed,
    )

    isolation = {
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
        "preprocessing_refitted_using_validation": False,
    }

    return (
        isolation,
        reconstruction,
        repeated_classifier,
    )


def assess_mlp(output_dir=OUTPUT_DIR):

    output_dir = Path(output_dir)

    before = snapshot_model_sources()

    artifact_before = snapshot_artifacts(
        output_dir
    )

    development, preprocessing = (
        load_development_data()
    )

    matrix_before = {
        partition: matrix_digest(
            development[partition]
        )
        for partition in DEVELOPMENT_PARTITIONS
    }

    metadata, classifier = load_verified_model(
        output_dir,
        development,
        preprocessing,
        before,
    )

    (
        isolation,
        reconstruction,
        repeated_classifier,
    ) = verify_validation_isolation(
        development,
        preprocessing,
        metadata,
    )

    equivalence = verify_probability_equivalence(
        development,
        metadata,
        classifier,
        repeated_classifier,
    )

    metrics = {
        partition: evaluate_development_partition(
            development[partition],
            metadata,
            classifier,
        )
        for partition in DEVELOPMENT_PARTITIONS
    }

    baseline = majority_baseline(
        development["train"],
        development["validation"],
    )

    require(
        before == snapshot_model_sources(),
        "Source files changed during validation.",
    )

    require(
        artifact_before == snapshot_artifacts(
            output_dir
        ),
        "Model artifacts changed during validation.",
    )

    require(
        matrix_before == {
            partition: matrix_digest(
                development[partition]
            )
            for partition in DEVELOPMENT_PARTITIONS
        },
        "Development data changed during validation.",
    )

    report = {
        "report_version": "1.0.0",
        "dataset_id": "DS11",
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "overall_status": "PASS_WITH_LIMITATIONS",
        "manifest_integrity": "PASS",
        "source_preservation": "PASS",
        "artifact_preservation": "PASS",
        "input_preservation": "PASS",
        "model_reconstruction": reconstruction,
        "validation_isolation": isolation,
        "probability_equivalence": equivalence,
        "model_digest": metadata["model_digest"],
        "network_parameters_digest": (
            metadata["network_parameters_digest"]
        ),
        "training_observation_count": 2453,
        "training_participant_count": 210,
        "validation_observation_count": 522,
        "validation_participant_count": 45,
        "reserved_test_observation_count": 527,
        "feature_count": 12,
        "classification_threshold": 0.5,
        "network_architecture": {
            "layer_sizes": metadata["layer_sizes"],
            "hidden_activation": (
                metadata["hidden_activation"]
            ),
            "output_activation": (
                metadata["output_activation"]
            ),
            "trainable_parameter_count": (
                metadata["trainable_parameter_count"]
            ),
        },
        "training_diagnostics": {
            "iterations": metadata[
                "training_iterations"
            ],
            "final_training_loss": metadata[
                "final_training_loss"
            ],
            "loss_curve": metadata[
                "training_loss_curve"
            ],
            "training_stop_status": metadata[
                "training_stop_status"
            ],
            "convergence_warnings": metadata[
                "convergence_warnings"
            ],
        },
        "metrics": metrics,
        "majority_baseline": baseline,
        "verification_boundaries": {
            "model_training_performed": True,
            "test_predictive_evaluation_performed": False,
            "hyperparameter_tuning_performed": False,
            "probability_calibration": "NOT_EVALUATED",
            "actual_shap_generated": False,
            "actual_lime_generated": False,
            "integrated_gradients_generated": False,
            "gradient_explanation_runtime_verified": False,
            "clinical_assessment": False,
            "complete_target_leakage_prevention": (
                "NOT_ESTABLISHED"
            ),
            "empirical_generalization": "NOT_EVALUATED",
            "data_origin": "synthetic",
        },
    }

    report["report_digest"] = stable_digest(
        report
    )

    return report


def render_markdown(report):

    diagnostics = report["training_diagnostics"]

    architecture = report["network_architecture"]

    lines = [
        "# C4 MLP Reference Model Validation",
        "",
        f"- Model: {report['model_id']}",
        f"- Dataset: {report['dataset_id']}",
        f"- Overall status: {report['overall_status']}",
        "",
        "## Network architecture",
        "",
        f"- Layers: {architecture['layer_sizes']}",
        "- Hidden activation: ReLU",
        "- Output activation: sigmoid",
        (
            "- Trainable parameters: "
            f"{architecture['trainable_parameter_count']}"
        ),
        "",
        "## Training diagnostics",
        "",
        f"- Iterations: {diagnostics['iterations']}",
        (
            "- Final training loss: "
            f"{diagnostics['final_training_loss']:.8f}"
        ),
        (
            "- Training stop status: "
            f"{diagnostics['training_stop_status']}"
        ),
        (
            "- Convergence warnings: "
            f"{diagnostics['convergence_warnings']}"
        ),
        "",
        "Stopping before the iteration limit does not "
        "establish mathematical convergence.",
        "",
        "## Integrity and reproducibility",
        "",
        "| Check | Status |",
        "|---|---|",
        "| Manifest integrity | PASS |",
        "| Source preservation | PASS |",
        "| Artifact preservation | PASS |",
        "| Input preservation | PASS |",
        "| Model reconstruction | PASS |",
        "| Validation isolation | PASS |",
        "| Independent forward propagation | PASS |",
        "",
        "## Development performance",
        "",
        "| Metric | Train | Validation |",
        "|---|---:|---:|",
    ]

    metrics = report["metrics"]

    metric_names = (
        "observation_count",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "roc_auc",
        "average_precision",
        "brier_score",
        "log_loss",
    )

    for name in metric_names:

        train_value = metrics["train"][name]

        validation_value = metrics[
            "validation"
        ][name]

        if name == "observation_count":

            lines.append(
                f"| {name} | {train_value} "
                f"| {validation_value} |"
            )

        else:

            lines.append(
                f"| {name} | {train_value:.6f} "
                f"| {validation_value:.6f} |"
            )

    lines.extend([
        "",
        "## Confusion matrices",
        "",
        "| Partition | TN | FP | FN | TP |",
        "|---|---:|---:|---:|---:|",
    ])

    for partition in DEVELOPMENT_PARTITIONS:

        cm = metrics[partition]["confusion_matrix"]

        lines.append(
            f"| {partition} | {cm['tn']} "
            f"| {cm['fp']} | {cm['fn']} "
            f"| {cm['tp']} |"
        )

    baseline = report["majority_baseline"]

    lines.extend([
        "",
        "## Majority baseline",
        "",
        (
            "- Validation majority-class accuracy: "
            f"{baseline['validation_accuracy']:.6f}"
        ),
        "",
        "## Research limitations",
        "",
        "- Synthetic reference benchmark only.",
        "- Test predictive evaluation not performed.",
        "- Probability calibration not evaluated.",
        "- External generalization not established.",
        "- No clinical assessment.",
        "- No actual SHAP, LIME or Integrated Gradients.",
        "- Technical integrity does not establish "
        "complete absence of target leakage.",
        "",
        "## Report integrity",
        "",
        f"- Report digest: `{report['report_digest']}`",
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
        / "reference_mlp_report.json"
    )

    markdown_path = (
        output_dir
        / "reference_mlp_report.md"
    )

    write_json(json_path, report)

    markdown_path.write_text(
        render_markdown(report),
        encoding="utf-8",
    )

    return json_path, markdown_path


def main():

    print("=" * 65)
    print("C4 - MLP REFERENCE MODEL VALIDATION")
    print("=" * 65)

    try:

        report = assess_mlp()

        json_path, markdown_path = write_reports(
            report
        )

        print("Manifest integrity: PASSED")
        print("Model reconstruction: PASSED")
        print("Source preservation: PASSED")
        print("Artifact preservation: PASSED")
        print("Input preservation: PASSED")
        print("Validation isolation: PASSED")
        print("Probability equivalence: PASSED")
        print("Independent forward propagation: PASSED")
        print("Margin transformation: PASSED")

        for partition in DEVELOPMENT_PARTITIONS:

            print(f"\nPARTITION: {partition}")

            for key, value in report["metrics"][
                partition
            ].items():

                print(f"{key}: {value}")

        print("\nTRAINING DIAGNOSTICS")

        diagnostics = report["training_diagnostics"]

        for key in (
            "iterations",
            "final_training_loss",
            "training_stop_status",
            "convergence_warnings",
        ):

            print(f"{key}: {diagnostics[key]}")

        print(
            "\nOverall status:",
            report["overall_status"],
        )

        print("Test predictive evaluation: false")
        print("Actual explanation generation: false")
        print("Clinical assessment: false")

        print("\nJSON report:", json_path)
        print("Markdown report:", markdown_path)

        return 0

    except Exception as error:

        print(
            f"VALIDATION FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())