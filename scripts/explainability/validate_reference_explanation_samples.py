from __future__ import annotations

import argparse
import json
import math
import sys

from pathlib import Path

from reference_explanation_samples import (
    ROOT_DIR,
    INTERFACE_VERSION,
    SAMPLE_PATH,
    BACKGROUND_SIZE,
    EVALUATION_SIZE,
    STABILITY_SIZE,
    STABILITY_SEEDS,
    FEATURE_COUNT,
    PROFILES,
    build_samples,
    validate_sample_isolation,
    digest,
    read_json,
    require,
)


REPORT_DIR = ROOT_DIR / "reports/explainability"


def validate_artifact(
    artifact,
    expected,
):

    body = dict(artifact)

    recorded_digest = body.pop(
        "sample_digest",
        None,
    )

    require(
        digest(body) == recorded_digest,
        "Sample artifact digest mismatch.",
    )

    require(
        artifact == expected,
        "Persisted sample reconstruction mismatch.",
    )

    require(
        artifact["interface_version"]
        == INTERFACE_VERSION,
        "Sample interface mismatch.",
    )

    background = artifact["background"]

    evaluation = artifact["evaluation"]

    require(
        len(background) == BACKGROUND_SIZE,
        "Unexpected background size.",
    )

    require(
        len(evaluation) == EVALUATION_SIZE,
        "Unexpected evaluation size.",
    )

    validate_sample_isolation(
        background,
        evaluation,
    )

    names = artifact["feature_names"]

    require(
        len(names) == FEATURE_COUNT
        and len(set(names)) == FEATURE_COUNT,
        "Invalid feature inventory.",
    )

    for row in background + evaluation:

        raw = row["raw_values"]

        mask = row["availability_mask"]

        require(
            len(raw) == FEATURE_COUNT
            and len(mask) == FEATURE_COUNT,
            "Invalid sample vector dimension.",
        )

        require(
            all(
                type(value) is int
                and value in (0, 1)
                for value in mask
            ),
            "Invalid availability mask.",
        )

        require(
            mask == [
                int(value is not None)
                for value in raw
            ],
            "Original missingness mismatch.",
        )

        require(
            any(mask),
            "All-missing sample rejected.",
        )

        require(
            row["imputed_feature_names"] == [
                name
                for name, available in zip(
                    names,
                    mask,
                    strict=True,
                )
                if not available
            ],
            "Imputed feature identity mismatch.",
        )

        require(
            set(row["transformed_values"])
            == set(PROFILES),
            "Unexpected profile inventory.",
        )

        for profile in PROFILES:

            transformed = row[
                "transformed_values"
            ][profile]

            require(
                len(transformed) == FEATURE_COUNT
                and all(
                    type(value) in (int, float)
                    and math.isfinite(value)
                    for value in transformed
                ),
                "Invalid transformed vector.",
            )

        require(
            "label" not in row
            and "label_value" not in row,
            "Target value present in sample.",
        )

    stability_ids = artifact[
        "stability_observation_ids"
    ]

    require(
        len(stability_ids) == STABILITY_SIZE
        and len(set(stability_ids)) == STABILITY_SIZE,
        "Invalid stability subset.",
    )

    require(
        stability_ids == [
            row["observation_id"]
            for row in evaluation[:STABILITY_SIZE]
        ],
        "Unexpected stability subset selection.",
    )

    require(
        artifact["stability_seeds"]
        == list(STABILITY_SEEDS),
        "Stability seed mismatch.",
    )

    boundaries = artifact["research_boundaries"]

    for field in (
        "label_values_loaded",
        "label_based_selection",
        "sampling_with_replacement",
        "test_feature_records_decoded",
        "physical_test_file_isolation",
        "test_predictive_evaluation",
        "preprocessing_refitted",
        "model_training_performed",
        "trained_model_execution",
        "explanation_generated",
        "clinical_assessment",
    ):

        require(
            boundaries[field] is False,
            f"Research boundary violation: {field}",
        )

    for field in (
        "synthetic_inputs_only",
        "shared_feature_file_scanned",
        "test_assignment_metadata_read",
    ):

        require(
            boundaries[field] is True,
            f"Incorrect research disclosure: {field}",
        )


def summarize(rows, feature_names):

    observation_count = len(rows)

    cells = observation_count * len(feature_names)

    missing_cells = sum(
        1 - available
        for row in rows
        for available in row["availability_mask"]
    )

    missing_by_feature = {
        name: sum(
            row["availability_mask"][index] == 0
            for row in rows
        )
        for index, name in enumerate(feature_names)
    }

    return {
        "observation_count": observation_count,
        "participant_count": len({
            row["participant_id"]
            for row in rows
        }),
        "feature_count": len(feature_names),
        "missing_cells": missing_cells,
        "observed_cells": cells - missing_cells,
        "missing_fraction": missing_cells / cells,
        "complete_observations": sum(
            all(row["availability_mask"])
            for row in rows
        ),
        "partial_observations": sum(
            not all(row["availability_mask"])
            for row in rows
        ),
        "missing_by_feature": missing_by_feature,
    }


def assess_samples(
    path=SAMPLE_PATH,
    *,
    acknowledge_shared_source_scan=False,
):

    artifact = read_json(path)

    expected = build_samples(
        acknowledge_shared_source_scan=(
            acknowledge_shared_source_scan
        ),
    )

    # Independently reconstruct and compare.
    # No persisted artifact is trusted solely because
    # its internal checksum is valid.

    validate_artifact(
        artifact,
        expected,
    )

    repeated = build_samples(
        acknowledge_shared_source_scan=(
            acknowledge_shared_source_scan
        ),
    )

    require(
        expected == repeated,
        "Non-deterministic sample reconstruction.",
    )

    require(
        read_json(path) == artifact,
        "Persisted sample artifact changed.",
    )

    names = artifact["feature_names"]

    report = {
        "interface_version": INTERFACE_VERSION,
        "overall_status": "PASS_WITH_LIMITATIONS",
        "dataset_id": artifact["dataset_id"],
        "registry_digest": artifact["registry_digest"],
        "sample_digest": artifact["sample_digest"],
        "preprocessing_parameters_digest": artifact[
            "preprocessing_parameters_digest"
        ],
        "selection_algorithm": artifact[
            "selection_algorithm"
        ],
        "selection_seed": artifact["selection_seed"],
        "background": summarize(
            artifact["background"],
            names,
        ),
        "evaluation": summarize(
            artifact["evaluation"],
            names,
        ),
        "stability_observation_count": len(
            artifact["stability_observation_ids"]
        ),
        "stability_seeds": artifact["stability_seeds"],
        "participant_overlap": 0,
        "observation_overlap": 0,
        "checks": {
            "artifact_integrity": "PASS",
            "deterministic_reconstruction": "PASS",
            "participant_isolation": "PASS",
            "observation_isolation": "PASS",
            "feature_order": "PASS",
            "original_missingness_preservation": "PASS",
            "frozen_preprocessing_reuse": "PASS",
            "source_preservation": "PASS",
            "artifact_preservation": "PASS",
            "stability_subset": "PASS",
        },
        "research_boundaries": artifact[
            "research_boundaries"
        ],
    }

    report["report_digest"] = digest(report)

    return report


def render_markdown(report):

    background = report["background"]

    evaluation = report["evaluation"]

    boundaries = report["research_boundaries"]

    lines = [
        "# C4 Reference Explanation Sample Validation",
        "",
        f"- Status: {report['overall_status']}",
        f"- Dataset: {report['dataset_id']}",
        f"- Interface: {report['interface_version']}",
        f"- Selection algorithm: {report['selection_algorithm']}",
        f"- Seed: {report['selection_seed']}",
        f"- Sample digest: `{report['sample_digest']}`",
        f"- Registry digest: `{report['registry_digest']}`",
        "",
        "## Sample inventory",
        "",
        "| Property | Background | Evaluation |",
        "|---|---:|---:|",
    ]

    for field in (
        "observation_count",
        "participant_count",
        "feature_count",
        "complete_observations",
        "partial_observations",
        "observed_cells",
        "missing_cells",
    ):

        lines.append(
            f"| {field} | "
            f"{background[field]} | "
            f"{evaluation[field]} |"
        )

    lines.extend([
        "",
        "## Isolation and stability",
        "",
        f"- Participant overlap: {report['participant_overlap']}",
        f"- Observation overlap: {report['observation_overlap']}",
        f"- Stability observations: {report['stability_observation_count']}",
        f"- Stability seeds: {report['stability_seeds']}",
        "",
        "## Missing feature inventory",
        "",
        "| Feature | Background missing | Evaluation missing |",
        "|---|---:|---:|",
    ])

    for name, count in background[
        "missing_by_feature"
    ].items():

        evaluation_count = evaluation[
            "missing_by_feature"
        ][name]

        lines.append(
            f"| {name} | {count} | {evaluation_count} |"
        )

    lines.extend([
        "",
        "## Validation findings",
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

    for field, value in boundaries.items():

        lines.append(
            f"- {field}: {str(value).lower()}"
        )

    lines.extend([
        "",
        "DS11 stores all partition feature records in a shared source file.",
        "The source file bytes and assignment metadata were accessed.",
        "Only selected training and validation feature records were decoded.",
        "Physical test-file isolation is not established.",
        "",
        "No explanation algorithms were executed.",
        "No real-world or clinical validity is established.",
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
        / "reference_explanation_samples_report.json"
    )

    markdown_path = (
        output_dir
        / "reference_explanation_samples_report.md"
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

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--acknowledge-shared-source-scan",
        action="store_true",
    )

    args = parser.parse_args()

    print("=" * 65)
    print("C4 - EXPLANATION SAMPLE VALIDATION")
    print("=" * 65)

    try:

        report = assess_samples(
            acknowledge_shared_source_scan=(
                args.acknowledge_shared_source_scan
            ),
        )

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

    for name in ("background", "evaluation"):

        print("SAMPLE:", name.upper())

        for field, value in report[name].items():

            if field != "missing_by_feature":

                print(f"{field}: {value}")

        print()

    print("Participant overlap:", report["participant_overlap"])

    print("Observation overlap:", report["observation_overlap"])

    print(
        "Stability observations:",
        report["stability_observation_count"],
    )

    print("Physical test-file isolation: NOT ESTABLISHED")
    print("Test predictive evaluation: false")
    print("Actual explanation generation: false")
    print("Clinical assessment: false")

    print("Overall status:", report["overall_status"])

    print("JSON report:", json_path)

    print("Markdown report:", markdown_path)

    return 0


if __name__ == "__main__":

    sys.exit(main())