
from __future__ import annotations

import sys

from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import sklearn

from validate_reference_logistic import majority_baseline

from reference_random_forest import (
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
    train_random_forest,
    validate_classifier,
    validate_model_metadata,
    forest_structure_digest,
    predict_probability,
    evaluate_development_partition,
    build_manifest,
    stable_digest,
    file_digest,
    canonical_json,
    read_json,
    write_json,
    require,
)


REPORT_DIR = ROOT_DIR / "reports/modeling"


def load_verified_model(
    output_dir,
    development,
    preprocessing,
    source_digests,
):

    # Only use artifacts from a trusted local directory.
    # Digest validation does not make pickle/joblib safe
    # for untrusted external files.

    output_dir = Path(output_dir)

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

    versions = metadata["library_versions"]

    require(
        versions == {
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "Model runtime version mismatch.",
    )

    classifier = joblib.load(
        output_dir / "model.joblib"
    )

    validate_classifier(classifier, config)

    require(
        forest_structure_digest(classifier)
        == metadata["forest_structure_digest"],
        "Persisted forest structure mismatch.",
    )

    np.testing.assert_allclose(
        classifier.feature_importances_,
        metadata["impurity_feature_importances"],
        rtol=1e-10,
        atol=1e-12,
    )

    require(
        metadata["tree_depths"] == [
            int(tree.tree_.max_depth)
            for tree in classifier.estimators_
        ],
        "Persisted tree depth mismatch.",
    )

    require(
        metadata["tree_node_counts"] == [
            int(tree.tree_.node_count)
            for tree in classifier.estimators_
        ],
        "Persisted tree node count mismatch.",
    )

    return metadata, classifier


def verify_model_reconstruction(
    persisted,
    reconstructed,
):

    validate_model_metadata(persisted)
    validate_model_metadata(reconstructed)

    require(
        persisted == reconstructed,
        "Deterministic model reconstruction failed.",
    )

    return "PASS"


def verify_probability_equivalence(
    development,
    persisted_classifier,
    reconstructed_classifier,
):

    results = {}

    for partition in DEVELOPMENT_PARTITIONS:

        X = development[partition]["X"]

        actual = predict_probability(
            X,
            persisted_classifier,
        )

        expected = predict_probability(
            X,
            reconstructed_classifier,
        )

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-10,
            atol=1e-12,
        )

        # Independent ensemble probability calculation.
        tree_probabilities = np.asarray([
            tree.predict_proba(X.astype(np.float32))[:, 1]
            for tree in persisted_classifier.estimators_
        ])

        manual_average = tree_probabilities.mean(axis=0)

        np.testing.assert_allclose(
            actual,
            manual_average,
            rtol=1e-10,
            atol=1e-12,
        )

        results[partition] = {
            "status": "PASS",
            "reconstruction_max_difference": float(
                np.max(np.abs(actual - expected))
            ),
            "tree_average_max_difference": float(
                np.max(np.abs(actual - manual_average))
            ),
        }

    return results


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

    validation["y"] = 1 - validation["y"]

    require(
        matrix_digest(validation)
        != matrix_digest(development["validation"]),
        "Validation perturbation changed no data.",
    )

    require(
        matrix_digest(modified["train"])
        == matrix_digest(development["train"]),
        "Training matrix changed unexpectedly.",
    )

    repeated, _ = train_random_forest(
        modified["train"],
        preprocessing,
    )

    verify_model_reconstruction(metadata, repeated)

    return {
        "status": "PASS",
        "validation_labels_modified": len(
            validation["y"]
        ),
        "validation_feature_cells_modified": int(
            np.count_nonzero(
                validation["X"]
                != development["validation"]["X"]
            )
        ),
        "training_matrix_unchanged": True,
        "model_structure_unchanged": True,
    }


def build_importance_summary(metadata):

    rows = [
        {
            "feature_name": name,
            "impurity_importance": importance,
        }
        for name, importance in zip(
            metadata["feature_names"],
            metadata["impurity_feature_importances"],
            strict=True,
        )
    ]

    return sorted(
        rows,
        key=lambda row: (
            -row["impurity_importance"],
            row["feature_name"],
        ),
    )


def assess_random_forest(output_dir=OUTPUT_DIR):

    output_dir = Path(output_dir)

    before = snapshot_model_sources()

    artifact_before = {
        name: file_digest(output_dir / name)
        for name in (
            "model.joblib",
            "model_metadata.json",
            "model_manifest.json",
        )
    }

    development, preprocessing = load_development_data()

    metadata, classifier = load_verified_model(
        output_dir,
        development,
        preprocessing,
        before,
    )

    reconstructed, repeated_classifier = (
        train_random_forest(
            development["train"],
            preprocessing,
        )
    )

    reconstruction = verify_model_reconstruction(
        metadata,
        reconstructed,
    )

    equivalence = verify_probability_equivalence(
        development,
        classifier,
        repeated_classifier,
    )

    isolation = verify_validation_isolation(
        development,
        preprocessing,
        metadata,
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
        artifact_before == {
            name: file_digest(output_dir / name)
            for name in artifact_before
        },
        "Model artifacts changed during validation.",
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
        "artifact_preservation": "PASS",
        "model_digest": metadata["model_digest"],
        "training_observation_count": 2453,
        "training_participant_count": 210,
        "validation_observation_count": 522,
        "validation_participant_count": 45,
        "feature_count": 12,
        "tree_count": metadata["tree_count"],
        "tree_statistics": {
            "minimum_depth": min(metadata["tree_depths"]),
            "maximum_depth": max(metadata["tree_depths"]),
            "mean_depth": float(
                np.mean(metadata["tree_depths"])
            ),
            "total_nodes": sum(
                metadata["tree_node_counts"]
            ),
        },
        "classification_threshold": 0.5,
        "probability_equivalence": equivalence,
        "validation_isolation": isolation,
        "metrics": metrics,
        "majority_baseline": baseline,
        "importance_summary": build_importance_summary(
            metadata
        ),
        "verification_boundaries": {
            "model_training_performed": True,
            "test_predictive_evaluation_performed": False,
            "hyperparameter_tuning_performed": False,
            "probability_calibration": "NOT_EVALUATED",
            "actual_shap_generated": False,
            "actual_lime_generated": False,
            "tree_shap_runtime_verified": False,
            "importance_is_local_attribution": False,
            "complete_target_leakage_prevention": (
                "NOT_ESTABLISHED"
            ),
            "empirical_generalization": "NOT_EVALUATED",
            "clinical_assessment": False,
        },
    }

    report["report_digest"] = stable_digest(report)

    return report


def render_markdown(report):

    lines = [
        "# DS11 Random Forest Reference Model",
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
        f"- Trees: {report['tree_count']}",
        "",
        "## Technical Verification",
        "",
        "- Manifest integrity: PASS",
        "- Model reconstruction: PASS",
        "- Source preservation: PASS",
        "- Artifact preservation: PASS",
        "- Validation isolation: PASS",
        "",
        "## Tree Statistics",
        "",
    ]

    for key, value in report["tree_statistics"].items():

        lines.append(f"- {key}: {value}")

    lines.extend([
        "",
        "## Performance Metrics",
        "",
        "| Metric | Train | Validation |",
        "|---|---|---|",
    ])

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

        matrix = report["metrics"][partition][
            "confusion_matrix"
        ]

        lines.append(
            f"| {partition} | {matrix['tn']} | "
            f"{matrix['fp']} | {matrix['fn']} | "
            f"{matrix['tp']} |"
        )

    lines.extend([
        "",
        "## Majority-Class Baseline",
        "",
    ])

    for key, value in report["majority_baseline"].items():

        lines.append(f"- {key}: {value}")

    lines.extend([
        "",
        "## Global Impurity Feature Importance",
        "",
        "| Feature | Impurity importance |",
        "|---|---|",
    ])

    for row in report["importance_summary"]:

        lines.append(
            f"| {row['feature_name']} | "
            f"{row['impurity_importance']:.6f} |"
        )

    lines.extend([
        "",
        "## Probability Equivalence",
        "",
    ])

    for partition, result in report[
        "probability_equivalence"
    ].items():

        lines.append(f"- {partition}: {result}")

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
        "Impurity importance is a global model statistic.",
        "It is not a signed local attribution, SHAP value, "
        "LIME explanation, or causal effect.",
        "",
        "Synthetic benchmark performance does not "
        "establish clinical validity.",
    ])

    return "\n".join(lines) + "\n"


def write_reports(report, output_dir=REPORT_DIR):

    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    write_json(
        output_dir / "reference_random_forest_report.json",
        report,
    )

    (
        output_dir / "reference_random_forest_report.md"
    ).write_text(
        render_markdown(report),
        encoding="utf-8",
    )


def main():

    print("=" * 65)
    print("C4 - RANDOM FOREST VALIDATION")
    print("=" * 65)

    try:

        report = assess_random_forest()

        write_reports(report)

        print("Manifest integrity: PASSED")
        print("Model reconstruction: PASSED")
        print("Source preservation: PASSED")
        print("Artifact preservation: PASSED")
        print("Validation isolation: PASSED")
        print("Probability equivalence: PASSED")

        print("\nTREE STATISTICS")

        for key, value in report["tree_statistics"].items():

            print(f"{key}: {value}")

        for partition in DEVELOPMENT_PARTITIONS:

            print(f"\nPARTITION: {partition}")

            for key, value in report["metrics"][
                partition
            ].items():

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
