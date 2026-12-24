
from __future__ import annotations

import sys

from copy import deepcopy
from pathlib import Path

import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

import reference_features as rf

from reference_preprocessing import (
    ROOT_DIR,
    BENCHMARK_DIR,
    SPLIT_DIR,
    OUTPUT_DIR,
    PARTITIONS,
    PROFILES,
    EXPECTED_COUNTS,
    load_config,
    snapshot_sources,
    load_verified_partitions,
    fit_from_partitions,
    fit_source_digest,
    rows_to_matrix,
    transform_rows,
    validate_parameters,
    stable_digest,
    file_digest,
    read_json,
    write_json,
    require,
)


REPORT_DIR = ROOT_DIR / "reports/modeling"


def perturb_held_out(partitions):

    modified = deepcopy(partitions)

    feature_config = rf.load_config()

    definitions = {
        feature["name"]: feature
        for feature in feature_config["features"]
    }

    changed = 0

    for partition in ("validation", "test"):

        for row in modified[partition]:

            for name, value in row[
                "feature_values"
            ].items():

                if value is None:

                    continue

                definition = definitions[name]

                minimum = definition["minimum"]

                maximum = definition["maximum"]

                replacement = (
                    maximum
                    if value != maximum
                    else minimum
                )

                row["feature_values"][
                    name
                ] = replacement

                changed += 1

    require(
        changed > 0,
        "Held-out perturbation changed no values.",
    )

    return modified, changed


def verify_fit_isolation(
    partitions,
    parameters,
    split_dir=SPLIT_DIR,
):

    modified, changed = perturb_held_out(
        partitions
    )

    require(
        fit_source_digest(
            modified["train"]
        ) == fit_source_digest(
            partitions["train"]
        ),
        "Training source changed unexpectedly.",
    )

    repeated = fit_from_partitions(
        modified,
        split_dir,
    )

    require(
        repeated == parameters,
        "Held-out perturbation influenced fitting.",
    )

    # Preprocessing must also be independent
    # of target labels.

    changed_labels = deepcopy(partitions)

    for partition in PARTITIONS:

        for row in changed_labels[partition]:

            row["label"] = 1 - row["label"]

    label_independent = fit_from_partitions(
        changed_labels,
        split_dir,
    )

    require(
        label_independent == parameters,
        "Target labels influenced preprocessing.",
    )

    return {
        "held_out_values_modified": changed,
        "held_out_fit_invariance": "PASS",
        "label_fit_invariance": "PASS",
    }


def verify_numerical_parameters(
    training_rows,
    parameters,
):

    matrix, masks = rows_to_matrix(
        training_rows
    )

    expected_medians = np.nanmedian(
        matrix,
        axis=0,
    )

    np.testing.assert_allclose(
        parameters["imputation_medians"],
        expected_medians,
        rtol=1e-10,
        atol=1e-12,
    )

    imputed = np.where(
        np.isnan(matrix),
        expected_medians,
        matrix,
    )

    np.testing.assert_allclose(
        parameters["scaling_mean"],
        imputed.mean(axis=0),
        rtol=1e-10,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        parameters["scaling_variance"],
        imputed.var(axis=0),
        rtol=1e-10,
        atol=1e-12,
    )

    require(
        parameters["training_observed_counts"]
        == masks.sum(axis=0).tolist(),
        "Training observed counts mismatch.",
    )

    require(
        parameters["training_missing_counts"]
        == (1 - masks).sum(axis=0).tolist(),
        "Training missing counts mismatch.",
    )

    return {
        "training_median_verification": "PASS",
        "training_mean_verification": "PASS",
        "training_variance_verification": "PASS",
        "training_availability_verification": "PASS",
    }


def verify_transformations(
    partitions,
    parameters,
):

    before = stable_digest(parameters)

    training_matrix, _ = rows_to_matrix(
        partitions["train"]
    )

    # Independently reconstruct the sklearn
    # training-only transformation.

    imputer = SimpleImputer(
        strategy="median"
    )

    imputed_training = imputer.fit_transform(
        training_matrix
    )

    scaler = StandardScaler()

    scaler.fit(imputed_training)

    results = {}

    for profile in PROFILES:

        results[profile] = {}

        for partition in PARTITIONS:

            rows = partitions[partition]

            raw, original_masks = rows_to_matrix(
                rows
            )

            transformed = transform_rows(
                rows,
                parameters,
                profile,
            )

            matrix = transformed["X"]

            expected = imputer.transform(raw)

            if profile == "logistic_regression":

                expected = scaler.transform(
                    expected
                )

            np.testing.assert_allclose(
                matrix,
                expected,
                rtol=1e-10,
                atol=1e-12,
            )

            require(
                matrix.shape == (
                    EXPECTED_COUNTS[partition],
                    12,
                ),
                "Unexpected matrix dimensions.",
            )

            require(
                np.isfinite(matrix).all(),
                "Nonfinite output.",
            )

            require(
                np.array_equal(
                    original_masks,
                    transformed["availability_mask"],
                ),
                "Original availability mask changed.",
            )

            require(
                transformed["y"].tolist()
                == [row["label"] for row in rows],
                "Label alignment changed.",
            )

            if profile == "random_forest":

                observed = original_masks == 1

                np.testing.assert_array_equal(
                    matrix[observed],
                    raw[observed],
                )

            if (
                profile == "logistic_regression"
                and partition == "train"
            ):

                np.testing.assert_allclose(
                    matrix.mean(axis=0),
                    np.zeros(12),
                    atol=1e-9,
                )

                expected_std = np.where(
                    np.asarray(
                        parameters["scaling_variance"]
                    ) == 0,
                    0.0,
                    1.0,
                )

                np.testing.assert_allclose(
                    matrix.std(axis=0),
                    expected_std,
                    atol=1e-9,
                )

            results[profile][partition] = {
                "shape": list(matrix.shape),
                "finite_output": True,
                "availability_mask_preserved": True,
                "label_alignment_preserved": True,
                "sklearn_equivalence": "PASS",
                "imputed_value_count": int(
                    (original_masks == 0).sum()
                ),
            }

    require(
        stable_digest(parameters) == before,
        "Transform operation mutated parameters.",
    )

    return results


def assess_preprocessing(
    output_dir=OUTPUT_DIR,
    benchmark_dir=BENCHMARK_DIR,
    split_dir=SPLIT_DIR,
):

    output_dir = Path(output_dir)

    config = load_config()

    before = snapshot_sources(
        benchmark_dir,
        split_dir,
    )

    parameters_path = (
        output_dir
        / "preprocessing_parameters.json"
    )

    parameters = read_json(parameters_path)

    manifest = read_json(
        output_dir
        / "preprocessing_manifest.json"
    )

    body = dict(manifest)

    digest = body.pop(
        "manifest_digest",
        None,
    )

    require(
        stable_digest(body) == digest,
        "Manifest digest mismatch.",
    )

    validate_parameters(parameters)

    require(
        manifest["source_digests"] == before,
        "Source digest mismatch.",
    )

    require(
        manifest["configuration_digest"]
        == stable_digest(config),
        "Configuration digest mismatch.",
    )

    require(
        manifest["parameters_file_digest"]
        == file_digest(parameters_path),
        "Parameter file digest mismatch.",
    )

    require(
        manifest["parameters_digest"]
        == parameters["parameters_digest"],
        "Parameter identity mismatch.",
    )

    partitions, excluded = load_verified_partitions(
        benchmark_dir,
        split_dir,
    )

    expected_manifest = {
        "dataset_id": "DS11",
        "dataset_version": "1.0.0",
        "split_version": "1.0.0",
        "preprocessing_version": "1.0.0",
        "configuration_digest": stable_digest(config),
        "source_digests": before,
        "parameters_digest": parameters[
            "parameters_digest"
        ],
        "parameters_file_digest": file_digest(
            parameters_path
        ),
        "eligible_counts": {
            partition: len(partitions[partition])
            for partition in PARTITIONS
        },
        "excluded_counts": {
            partition: len(excluded[partition])
            for partition in PARTITIONS
        },
        "fit_partition": "train",
        "preprocessing_fitted": True,
        "model_training_performed": False,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
    }

    require(
        body == expected_manifest,
        "Unexpected preprocessing manifest metadata.",
    )

    repeated = fit_from_partitions(
        partitions,
        split_dir,
        config,
    )

    require(
        repeated == parameters,
        "Deterministic parameter reconstruction failed.",
    )

    isolation = verify_fit_isolation(
        partitions,
        parameters,
        split_dir,
    )

    numerical = verify_numerical_parameters(
        partitions["train"],
        parameters,
    )

    transformations = verify_transformations(
        partitions,
        parameters,
    )

    require(
        before == snapshot_sources(
            benchmark_dir,
            split_dir,
        ),
        "Source assets changed during validation.",
    )

    report = {
        "report_version": "1.0.0",
        "dataset_id": "DS11",
        "preprocessing_version": "1.0.0",
        "overall_status": "PASS_WITH_LIMITATIONS",
        "manifest_integrity": "PASS",
        "deterministic_fit": "PASS",
        "source_preservation": "PASS",
        "fit_partition": "train",
        "fit_observation_count": parameters[
            "fit_observation_count"
        ],
        "fit_participant_count": parameters[
            "fit_participant_count"
        ],
        "feature_count": parameters["feature_count"],
        "feature_statistics": [
            {
                "feature_name": name,
                "training_median": parameters[
                    "imputation_medians"
                ][index],
                "training_mean": parameters[
                    "scaling_mean"
                ][index],
                "training_scale": parameters[
                    "scaling_scale"
                ][index],
                "training_observed_count": parameters[
                    "training_observed_counts"
                ][index],
                "training_missing_count": parameters[
                    "training_missing_counts"
                ][index],
            }
            for index, name in enumerate(
                parameters["feature_names"]
            )
        ],
        "eligible_counts": manifest["eligible_counts"],
        "excluded_counts": manifest["excluded_counts"],
        "fit_isolation": isolation,
        "numerical_verification": numerical,
        "transformations": transformations,
        "verification_boundaries": {
            "ds11_preprocessing_leakage_checks": "PASS",
            "complete_target_leakage_prevention": (
                "NOT_ESTABLISHED"
            ),
            "actual_content_leakage": "NOT_EVALUATED",
            "empirical_generalization": "NOT_EVALUATED",
            "preprocessing_fitted": True,
            "model_training_performed": False,
            "clinical_assessment": False,
        },
    }

    report["report_digest"] = stable_digest(report)

    return report


def render_markdown(report):

    lines = [
        "# DS11 Reference Preprocessing Report",
        "",
        f"Status: {report['overall_status']}",
        "",
        "## Fit Source",
        "",
        "- Partition: train",
        f"- Observations: {report['fit_observation_count']}",
        f"- Participants: {report['fit_participant_count']}",
        f"- Features: {report['feature_count']}",
        "",
        "## Integrity",
        "",
        "- Manifest integrity: PASS",
        "- Deterministic fit: PASS",
        "- Source preservation: PASS",
        "",
        "## Fit Isolation",
        "",
    ]

    for key, value in report[
        "fit_isolation"
    ].items():

        lines.append(
            f"- {key}: {value}"
        )

    lines.extend([
        "",
        "## Training Feature Statistics",
        "",
        "| Feature | Median | Mean | Scale | Observed | Missing |",
        "|---|---|---|---|---|---|",
    ])

    for feature in report["feature_statistics"]:

        lines.append(
            f"| {feature['feature_name']} | "
            f"{feature['training_median']:.6f} | "
            f"{feature['training_mean']:.6f} | "
            f"{feature['training_scale']:.6f} | "
            f"{feature['training_observed_count']} | "
            f"{feature['training_missing_count']} |"
        )

    lines.extend([
        "",
        "## Transformed Matrix Summary",
        "",
        "| Profile | Partition | Rows | Features | Imputed Cells |",
        "|---|---|---|---|---|",
    ])

    for profile, partitions in report[
        "transformations"
    ].items():

        for partition, stats in partitions.items():

            lines.append(
                f"| {profile} | {partition} | "
                f"{stats['shape'][0]} | "
                f"{stats['shape'][1]} | "
                f"{stats['imputed_value_count']} |"
            )

    lines.extend([
        "",
        "## Research Boundaries",
        "",
        "Training-only preprocessing was verified "
        "for the tested DS11 workflow.",
        "",
        "Complete leakage prevention and clinical "
        "validity have not been established.",
        "",
        "No predictive model was trained.",
    ])

    return "\n".join(lines) + "\n"


def write_reports(report, output_dir=REPORT_DIR):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_json(
        output_dir
        / "reference_preprocessing_report.json",
        report,
    )

    (
        output_dir
        / "reference_preprocessing_report.md"
    ).write_text(
        render_markdown(report),
        encoding="utf-8",
    )


def main():

    print("=" * 65)
    print("C4 - PREPROCESSING VALIDATION")
    print("=" * 65)

    try:

        report = assess_preprocessing()

        write_reports(report)

        print("Manifest integrity: PASSED")
        print("Deterministic fit: PASSED")
        print("Source preservation: PASSED")

        for key, value in report[
            "fit_isolation"
        ].items():

            print(f"{key}: {value}")

        for key, value in report[
            "numerical_verification"
        ].items():

            print(f"{key}: {value}")

        for profile, partitions in report[
            "transformations"
        ].items():

            print(f"\nPROFILE: {profile}")

            for partition, stats in partitions.items():

                print(
                    f"{partition}: "
                    f"{stats['shape']}, "
                    f"imputed cells="
                    f"{stats['imputed_value_count']}"
                )

        print(
            "\nOverall status:",
            report["overall_status"],
        )

        print("Model training: NOT PERFORMED")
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
