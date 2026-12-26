
from __future__ import annotations

import sys

from copy import deepcopy
from pathlib import Path

import numpy as np
import xgboost as xgb

from scipy.special import expit

from validate_reference_logistic import (
    majority_baseline,
)

from reference_preprocessing import (
    read_json,
    write_json,
)

from reference_xgboost import (
    ROOT_DIR,
    OUTPUT_DIR,
    MODEL_ID,
    MODEL_VERSION,
    ARTIFACT_FILES,
    DEVELOPMENT_PARTITIONS,
    load_config,
    runtime_versions,
    load_development_data,
    snapshot_model_sources,
    matrix_digest,
    model_structure_digest,
    native_model_digest,
    validate_classifier,
    validate_model_metadata,
    extract_gain_importance,
    train_xgboost,
    predict_probability,
    predict_margin,
    evaluate_development_partition,
    build_manifest,
    stable_digest,
    canonical_json,
    file_digest,
    require,
)


REPORT_DIR = ROOT_DIR / "reports/modeling"


def load_verified_model(
    output_dir,
    development,
    preprocessing,
    source_digests,
):

    output_dir = Path(output_dir)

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
        load_config(),
        metadata,
        development,
        preprocessing,
        source_digests,
    )

    require(
        canonical_json(manifest)
        == canonical_json(expected),
        "Model manifest integrity mismatch.",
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
        == runtime_versions(),
        "Model runtime version mismatch.",
    )

    classifier = xgb.XGBClassifier(n_jobs=1)

    classifier.load_model(
        output_dir / "model.ubj"
    )

    validate_classifier(classifier)

    require(
        model_structure_digest(classifier)
        == metadata["model_structure_digest"],
        "Persisted model structure mismatch.",
    )

    require(
        native_model_digest(classifier)
        == metadata["native_model_digest"],
        "Persisted native model mismatch.",
    )

    require(
        canonical_json(
            extract_gain_importance(classifier)
        )
        == canonical_json(
            metadata["gain_importance"]
        ),
        "Persisted gain importance mismatch.",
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
        "Deterministic reconstruction mismatch.",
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

        reconstructed = predict_probability(
            X,
            reconstructed_classifier,
        )

        margins = predict_margin(
            X,
            persisted_classifier,
        )

        expected_probability = expit(margins)

        np.testing.assert_allclose(
            actual,
            reconstructed,
            rtol=1e-6,
            atol=1e-7,
        )

        np.testing.assert_allclose(
            actual,
            expected_probability,
            rtol=1e-6,
            atol=1e-7,
        )

        results[partition] = {
            "status": "PASS",
            "reconstruction_max_difference": float(
                np.max(
                    np.abs(actual - reconstructed)
                )
            ),
            "margin_probability_max_difference": float(
                np.max(
                    np.abs(
                        actual - expected_probability
                    )
                )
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
        != matrix_digest(
            development["validation"]
        ),
        "Validation perturbation failed.",
    )

    require(
        matrix_digest(modified["train"])
        == matrix_digest(development["train"]),
        "Training matrix changed unexpectedly.",
    )

    reconstructed, _ = train_xgboost(
        modified["train"],
        preprocessing,
    )

    verify_model_reconstruction(
        metadata,
        reconstructed,
    )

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

    gain = metadata["gain_importance"]

    rows = []

    modality_totals = {
        "text": 0.0,
        "image": 0.0,
        "behavior": 0.0,
    }

    for name, raw, normalized in zip(
        metadata["feature_names"],
        gain["raw_values"],
        gain["normalized_values"],
        strict=True,
    ):

        modality = name.split("_", 1)[0]

        require(
            modality in modality_totals,
            "Unexpected feature modality.",
        )

        rows.append({
            "feature_name": name,
            "modality": modality,
            "average_split_gain": raw,
            "normalized_gain": normalized,
        })

        modality_totals[modality] += normalized

    rows.sort(
        key=lambda row: (
            -row["normalized_gain"],
            row["feature_name"],
        )
    )

    return {
        "features": rows,
        "modality_normalized_gain": (
            modality_totals
        ),
        "is_local_attribution": False,
    }


def assess_xgboost(output_dir=OUTPUT_DIR):

    output_dir = Path(output_dir)

    before = snapshot_model_sources()

    artifact_names = (
        *ARTIFACT_FILES,
        "model_manifest.json",
    )

    artifact_before = {
        name: file_digest(output_dir / name)
        for name in artifact_names
    }

    development, preprocessing = (
        load_development_data()
    )

    metadata, classifier = load_verified_model(
        output_dir,
        development,
        preprocessing,
        before,
    )

    reconstructed, repeated_classifier = (
        train_xgboost(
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
            for name in artifact_names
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
        "library_versions": runtime_versions(),
        "training_observation_count": 2453,
        "training_participant_count": 210,
        "validation_observation_count": 522,
        "validation_participant_count": 45,
        "feature_count": 12,
        "boosting_rounds": 200,
        "classification_threshold": 0.5,
        "probability_equivalence": equivalence,
        "validation_isolation": isolation,
        "metrics": metrics,
        "majority_baseline": baseline,
        "importance_summary": (
            build_importance_summary(metadata)
        ),
        "verification_boundaries": {
            "model_training_performed": True,
            "test_predictive_evaluation_performed": False,
            "hyperparameter_tuning_performed": False,
            "early_stopping_used": False,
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

    report["report_digest"] = stable_digest(
        report
    )

    return report


def render_markdown(report):

    lines = [
        "# DS11 XGBoost Reference Model",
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
        f"- Boosting rounds: "
        f"{report['boosting_rounds']}",
        "",
        "## Runtime Versions",
        "",
    ]

    for key, value in report[
        "library_versions"
    ].items():

        lines.append(f"- {key}: {value}")

    lines.extend([
        "",
        "## Technical Verification",
        "",
        "- Manifest integrity: PASS",
        "- Model reconstruction: PASS",
        "- Source preservation: PASS",
        "- Artifact preservation: PASS",
        "- Validation isolation: PASS",
        "- Probability equivalence: PASS",
        "- Margin transformation: PASS",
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

    for key, value in report[
        "majority_baseline"
    ].items():

        lines.append(f"- {key}: {value}")

    lines.extend([
        "",
        "## Global Gain Importance",
        "",
        "| Feature | Modality | Gain | Normalized gain |",
        "|---|---|---:|---:|",
    ])

    for row in report[
        "importance_summary"
    ]["features"]:

        lines.append(
            f"| {row['feature_name']} | "
            f"{row['modality']} | "
            f"{row['average_split_gain']:.6f} | "
            f"{row['normalized_gain']:.6f} |"
        )

    lines.extend([
        "",
        "## Modality-Level Global Gain",
        "",
    ])

    for key, value in report[
        "importance_summary"
    ]["modality_normalized_gain"].items():

        lines.append(
            f"- {key}: {value:.6f}"
        )

    lines.extend([
        "",
        "## Probability Equivalence",
        "",
    ])

    for key, value in report[
        "probability_equivalence"
    ].items():

        lines.append(f"- {key}: {value}")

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
        "Normalized gain is a descriptive global "
        "importance statistic, not a local SHAP "
        "attribution or causal effect.",
        "",
        "Synthetic benchmark performance does not "
        "establish clinical validity.",
    ])

    return "\n".join(lines) + "\n"


def write_reports(report, output_dir=REPORT_DIR):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_json(
        output_dir / "reference_xgboost_report.json",
        report,
    )

    (
        output_dir / "reference_xgboost_report.md"
    ).write_text(
        render_markdown(report),
        encoding="utf-8",
    )


def main():

    print("=" * 65)
    print("C4 - XGBOOST MODEL VALIDATION")
    print("=" * 65)

    try:

        report = assess_xgboost()

        write_reports(report)

        print("Manifest integrity: PASSED")
        print("Model reconstruction: PASSED")
        print("Source preservation: PASSED")
        print("Artifact preservation: PASSED")
        print("Validation isolation: PASSED")
        print("Probability equivalence: PASSED")
        print("Margin transformation: PASSED")

        for partition in DEVELOPMENT_PARTITIONS:

            print(f"\nPARTITION: {partition}")

            for key, value in report[
                "metrics"
            ][partition].items():

                print(f"{key}: {value}")

        print("\nMODALITY GLOBAL GAIN")

        for key, value in report[
            "importance_summary"
        ]["modality_normalized_gain"].items():

            print(f"{key}: {value:.6f}")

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
