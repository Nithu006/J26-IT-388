
from __future__ import annotations

import sys

from collections import Counter, defaultdict
from pathlib import Path

import reference_features as rf

from reference_split import (
    ROOT_DIR,
    BENCHMARK_DIR,
    OUTPUT_DIR,
    PARTITIONS,
    ASSIGNMENT_FILES,
    load_config,
    require_valid_config,
    require,
    snapshot_benchmark,
    load_benchmark,
    generate_assignments,
    canonical_json,
    stable_digest,
    file_digest,
    read_json,
    read_jsonl,
    write_json,
)


REPORT_DIR = ROOT_DIR / "reports/modeling"


def unique_index(records, field):

    result = {}

    for record in records:

        identifier = record[field]

        require(
            identifier not in result,
            f"Duplicate {field}: {identifier}",
        )

        result[identifier] = record

    return result


def validate_manifest(
    manifest,
    output_dir,
    benchmark_dir,
    config,
    assignments,
):

    body = dict(manifest)

    digest = body.pop("manifest_digest", None)

    require(
        stable_digest(body) == digest,
        "Split manifest digest mismatch.",
    )

    expected = {
        "dataset_id": "DS11",
        "dataset_version": config["dataset_version"],
        "split_version": config["split_version"],
        "split_unit": "participant",
        "stratification_field": "language",
        "random_seed": config["random_seed"],
        "configuration_digest": stable_digest(config),
        "benchmark_file_digests": snapshot_benchmark(
            benchmark_dir
        ),
        "assignment_file_digests": {
            name: file_digest(output_dir / name)
            for name in ASSIGNMENT_FILES
        },
        "record_counts": {
            name: len(assignments[name])
            for name in ASSIGNMENT_FILES
        },
        "preprocessing_fitted": False,
        "model_training_performed": False,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
    }

    require(
        canonical_json(body)
        == canonical_json(expected),
        "Split manifest metadata mismatch.",
    )


def assess_assignments(
    records,
    assignments,
    config=None,
):

    if config is None:

        config = load_config()

    require_valid_config(config)

    expected = generate_assignments(
        records,
        config,
    )

    require(
        canonical_json(assignments)
        == canonical_json(expected),
        "Assignment reproducibility mismatch.",
    )

    participants = unique_index(
        assignments["participant_assignments.jsonl"],
        "participant_id",
    )

    observations = unique_index(
        assignments["observation_assignments.jsonl"],
        "observation_id",
    )

    features = unique_index(
        records["feature_records.jsonl"],
        "observation_id",
    )

    labels = unique_index(
        records["label_records.jsonl"],
        "observation_id",
    )

    require(
        set(observations)
        == set(features)
        == set(labels),
        "Observation coverage mismatch.",
    )

    summary = {
        partition: {
            "participant_count": 0,
            "observation_count": 0,
            "eligible_count": 0,
            "excluded_count": 0,
            "language_counts": Counter(),
            "eligible_class_counts": Counter(),
        }
        for partition in PARTITIONS
    }

    participant_sets = {
        partition: set()
        for partition in PARTITIONS
    }

    observation_sets = {
        partition: set()
        for partition in PARTITIONS
    }

    feature_signatures = defaultdict(set)

    signature_observations = defaultdict(list)

    feature_config = rf.load_config()

    for participant_id, assignment in participants.items():

        partition = assignment["partition"]

        participant_sets[partition].add(
            participant_id
        )

        summary[partition]["participant_count"] += 1

        summary[partition]["language_counts"][
            assignment["language"]
        ] += 1

    for observation_id, assignment in observations.items():

        participant_id = assignment["participant_id"]

        partition = assignment["partition"]

        require(
            participants[participant_id]["partition"]
            == partition,
            "Participant partition mismatch.",
        )

        feature = features[observation_id]

        label = labels[observation_id]

        require(
            feature["participant_id"]
            == label["participant_id"]
            == participant_id,
            "Participant alignment mismatch.",
        )

        observation_sets[partition].add(
            observation_id
        )

        stats = summary[partition]

        stats["observation_count"] += 1

        if not assignment["supervised_eligible"]:

            stats["excluded_count"] += 1

            continue

        stats["eligible_count"] += 1

        stats["eligible_class_counts"][
            str(label["label_value"])
        ] += 1

        vector = rf.build_ordered_vector(
            feature["feature_values"],
            feature_config,
        )

        # Compare only ordered numerical measurements.
        # Participant IDs, labels and metadata are excluded.

        ordered_values = [
            feature["feature_values"][name]
            for name in rf.get_feature_order(
                feature_config
            )
        ]

        # Normalize numeric representation so that
        # 1 and 1.0 produce the same signature.

        normalized_values = [
            None
            if value is None
            else (0.0 if value == 0 else float(value))
            for value in ordered_values
        ]

        signature = stable_digest(normalized_values)

        feature_signatures[signature].add(partition)

        signature_observations[signature].append(
            observation_id
        )

    participant_overlap = {}

    observation_overlap = {}

    for first, second in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):

        key = f"{first}_{second}"

        participant_overlap[key] = len(
            participant_sets[first]
            & participant_sets[second]
        )

        observation_overlap[key] = len(
            observation_sets[first]
            & observation_sets[second]
        )

    require(
        not any(participant_overlap.values()),
        "Participant leakage detected.",
    )

    require(
        not any(observation_overlap.values()),
        "Observation leakage detected.",
    )

    expected_participants = {
        "train": 210,
        "validation": 45,
        "test": 45,
    }

    warnings = []

    for partition in PARTITIONS:

        stats = summary[partition]

        require(
            stats["participant_count"]
            == expected_participants[partition],
            "Unexpected participant count.",
        )

        require(
            stats["observation_count"]
            == expected_participants[partition] * 12,
            "Unexpected observation count.",
        )

        require(
            stats["eligible_count"]
            + stats["excluded_count"]
            == stats["observation_count"],
            "Eligibility accounting mismatch.",
        )

        require(
            set(stats["eligible_class_counts"])
            == {"0", "1"},
            "Partition must contain both classes.",
        )

        expected_language_count = config[
            "participants_per_language"
        ][partition]

        require(
            dict(stats["language_counts"])
            == {
                language: expected_language_count
                for language in config["languages"]
            },
            "Language stratification mismatch.",
        )

        positive_rate = (
            stats["eligible_class_counts"]["1"]
            / stats["eligible_count"]
        )

        stats["eligible_positive_rate"] = positive_rate

        if not 0.20 <= positive_rate <= 0.80:

            warnings.append(
                f"Class balance requires review: {partition}"
            )

        stats["language_counts"] = dict(
            stats["language_counts"]
        )

        stats["eligible_class_counts"] = dict(
            stats["eligible_class_counts"]
        )

    duplicate_signatures = sorted(
        signature
        for signature, partitions in feature_signatures.items()
        if len(partitions) > 1
    )

    duplicate_observation_count = sum(
        len(signature_observations[signature])
        for signature in duplicate_signatures
    )

    if duplicate_signatures:

        warnings.append(
            "Exact eligible numerical feature vectors "
            "occur across partitions."
        )

    return {
        "partitions": summary,
        "participant_overlap": participant_overlap,
        "observation_overlap": observation_overlap,
        "cross_partition_exact_vector_groups": len(
            duplicate_signatures
        ),
        "cross_partition_exact_vector_observations": (
            duplicate_observation_count
        ),
        "warnings": warnings,
    }


def assess_split(
    output_dir=OUTPUT_DIR,
    benchmark_dir=BENCHMARK_DIR,
):

    output_dir = Path(output_dir)

    config = load_config()

    before = snapshot_benchmark(benchmark_dir)

    records = load_benchmark(benchmark_dir)

    assignments = {
        name: read_jsonl(output_dir / name)
        for name in ASSIGNMENT_FILES
    }

    manifest = read_json(
        output_dir / "split_manifest.json"
    )

    validate_manifest(
        manifest,
        output_dir,
        benchmark_dir,
        config,
        assignments,
    )

    summary = assess_assignments(
        records,
        assignments,
        config,
    )

    require(
        before == snapshot_benchmark(benchmark_dir),
        "Source benchmark files changed.",
    )

    report = {
        "report_version": "1.0.0",
        "dataset_id": "DS11",
        "split_version": config["split_version"],
        "overall_status": (
            "REQUIRES_REVIEW"
            if summary["warnings"]
            else "PASS_WITH_LIMITATIONS"
        ),
        "manifest_integrity": "PASS",
        "deterministic_assignment": "PASS",
        "participant_isolation": "PASS",
        "observation_isolation": "PASS",
        "source_benchmark_preservation": "PASS",
        "summary": summary,
        "verification_boundaries": {
            "actual_content_leakage": "NOT_EVALUATED",
            "near_duplicate_detection": "NOT_EVALUATED",
            "preprocessing_leakage": "NOT_EVALUATED",
            "complete_target_leakage_prevention": (
                "NOT_ESTABLISHED"
            ),
            "unseen_participant_generalization": (
                "NOT_YET_EVALUATED"
            ),
            "future_window_generalization": (
                "NOT_EVALUATED"
            ),
            "model_training_performed": False,
            "clinical_assessment": False,
        },
    }

    report["report_digest"] = stable_digest(report)

    return report


def render_markdown(report):

    lines = [
        "# DS11 Participant-Level Split Report",
        "",
        f"Status: {report['overall_status']}",
        "",
        "## Partition Summary",
        "",
        "| Partition | Participants | Windows | Eligible | Excluded |",
        "|---|---|---|---|---|",
    ]

    summary = report["summary"]

    for partition, stats in summary[
        "partitions"
    ].items():

        lines.append(
            f"| {partition} | "
            f"{stats['participant_count']} | "
            f"{stats['observation_count']} | "
            f"{stats['eligible_count']} | "
            f"{stats['excluded_count']} |"
        )

    lines.extend([
        "",
        "## Eligible Class Distribution",
        "",
        "| Partition | Class 0 | Class 1 | Positive Rate |",
        "|---|---|---|---|",
    ])

    for partition, stats in summary[
        "partitions"
    ].items():

        classes = stats["eligible_class_counts"]

        lines.append(
            f"| {partition} | "
            f"{classes['0']} | "
            f"{classes['1']} | "
            f"{stats['eligible_positive_rate']:.4f} |"
        )

    lines.extend([
        "",
        "## Leakage Diagnostics",
        "",
        f"- Participant overlap: {summary['participant_overlap']}",
        f"- Observation overlap: {summary['observation_overlap']}",
        f"- Exact vector groups across partitions: "
        f"{summary['cross_partition_exact_vector_groups']}",
        f"- Observations in cross-partition vector groups: "
        f"{summary['cross_partition_exact_vector_observations']}",
        "",
        "## Warnings",
        "",
    ])

    warnings = summary["warnings"]

    lines.extend(
        [f"- {warning}" for warning in warnings]
        if warnings
        else ["No warnings under configured diagnostics."]
    )

    lines.extend([
        "",
        "## Research Boundaries",
        "",
        "Participant isolation does not establish "
        "complete leakage prevention.",
        "",
        "Actual social media content and near-duplicate "
        "content have not been evaluated.",
        "",
        "No preprocessing or model training was performed.",
        "",
        "The dataset remains synthetic and nonclinical.",
    ])

    return "\n".join(lines) + "\n"


def write_reports(report, output_dir=REPORT_DIR):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_json(
        output_dir / "reference_split_report.json",
        report,
    )

    (
        output_dir / "reference_split_report.md"
    ).write_text(
        render_markdown(report),
        encoding="utf-8",
    )


def main():

    print("=" * 65)
    print("C4 - DS11 PARTITION VALIDATION")
    print("=" * 65)

    try:

        report = assess_split()

        write_reports(report)

        print("Manifest integrity: PASSED")
        print("Deterministic assignment: PASSED")
        print("Participant isolation: PASSED")
        print("Observation isolation: PASSED")
        print("Source benchmark preservation: PASSED")

        summary = report["summary"]

        for partition, stats in summary[
            "partitions"
        ].items():

            print(f"\n{partition.upper()}")

            for key, value in stats.items():

                print(f"{key}: {value}")

        print("\nParticipant overlap:")
        print(summary["participant_overlap"])

        print("\nObservation overlap:")
        print(summary["observation_overlap"])

        print(
            "Cross-partition exact vector groups:",
            summary[
                "cross_partition_exact_vector_groups"
            ],
        )

        print("Warnings:", summary["warnings"])

        print(
            "Overall status:",
            report["overall_status"],
        )

        print("Model training: NOT PERFORMED")
        print("Clinical assessment: false")

        return (
            0
            if report["overall_status"]
            == "PASS_WITH_LIMITATIONS"
            else 1
        )

    except Exception as error:

        print(
            f"VALIDATION FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())
