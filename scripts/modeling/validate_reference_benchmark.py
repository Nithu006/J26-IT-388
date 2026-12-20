
from __future__ import annotations

import json
import statistics
import sys

from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import reference_features as rf
import reference_target as rt

from generate_reference_benchmark import (
    ROOT_DIR,
    OUTPUT_DIR,
    DATA_FILES,
    GENERATOR_VERSION,
    load_config,
    require_valid_config,
    canonical_json,
    stable_digest,
    file_digest,
    generate_benchmark,
    snapshot_existing_assets,
    write_json,
)


REPORT_DIR = ROOT_DIR / "reports/modeling"

REPORT_VERSION = "1.0.0"

PARTICIPANT_FIELDS = {
    "participant_id",
    "language",
    "data_origin",
    "is_clinical_assessment",
}

FEATURE_RECORD_FIELDS = {
    "observation_id",
    "participant_id",
    "sequence_index",
    "window_start",
    "window_end",
    "feature_schema_id",
    "feature_schema_version",
    "feature_values",
    "availability_mask",
    "available_modalities",
    "input_status",
    "data_origin",
    "is_clinical_assessment",
}


def require(condition, message):

    if not condition:

        raise ValueError(message)


def read_jsonl(path):

    with Path(path).open(
        encoding="utf-8-sig"
    ) as handle:

        return [
            json.loads(line)
            for line in handle
            if line.strip()
        ]


def read_json(path):

    with Path(path).open(
        encoding="utf-8-sig"
    ) as handle:

        return json.load(handle)


def require_synthetic(record):

    require(
        record.get("data_origin") == "synthetic",
        "Invalid data origin.",
    )

    require(
        record.get("is_clinical_assessment")
        is False,
        "Clinical assessment is prohibited.",
    )


def unique_index(records, key):

    result = {}

    for record in records:

        identifier = record.get(key)

        require(
            isinstance(identifier, str)
            and bool(identifier.strip()),
            f"Invalid identifier: {key}",
        )

        require(
            identifier not in result,
            f"Duplicate identifier: {identifier}",
        )

        result[identifier] = record

    return result


def parse_timestamp(value):

    parsed = datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )

    require(
        parsed.tzinfo is not None,
        "Timezone required.",
    )

    return parsed


def validate_manifest(
    manifest,
    output_dir,
    config,
    feature_config,
    target_config,
    records,
):

    body = dict(manifest)

    supplied_digest = body.pop(
        "manifest_digest",
        None,
    )

    require(
        stable_digest(body) == supplied_digest,
        "Manifest digest mismatch.",
    )

    expected = {
        "dataset_id": "DS11",
        "dataset_version": config["dataset_version"],
        "dataset_status": "generated",
        "generator_version": GENERATOR_VERSION,
        "config_digest": stable_digest(config),
        "feature_config_digest": stable_digest(
            feature_config
        ),
        "target_config_digest": stable_digest(
            target_config
        ),
        "random_seed": config["random_seed"],
        "record_counts": {
            name: len(records[name])
            for name in DATA_FILES
        },
        "file_digests": {
            name: file_digest(output_dir / name)
            for name in DATA_FILES
        },
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
        "actual_evidence_available": False,
        "participant_split_created": False,
        "model_training_performed": False,
    }

    require(
        canonical_json(body)
        == canonical_json(expected),
        "Manifest metadata or file digest mismatch.",
    )


def validate_records(
    records,
    config,
    feature_config,
    target_config,
):

    participants = records["participants.jsonl"]

    features = records["feature_records.jsonl"]

    labels = records["label_records.jsonl"]

    expected_count = (
        config["participant_count"]
        * config["windows_per_participant"]
    )

    require(
        len(participants)
        == config["participant_count"],
        "Unexpected participant count.",
    )

    require(
        len(features) == expected_count
        and len(labels) == expected_count,
        "Unexpected observation count.",
    )

    participant_index = unique_index(
        participants,
        "participant_id",
    )

    feature_index = unique_index(
        features,
        "observation_id",
    )

    label_index = unique_index(
        labels,
        "observation_id",
    )

    require(
        set(feature_index) == set(label_index),
        "Feature-label alignment mismatch.",
    )

    language_counts = Counter()

    for participant in participants:

        require(
            set(participant) == PARTICIPANT_FIELDS,
            "Unexpected participant fields.",
        )

        require_synthetic(participant)

        require(
            participant["language"]
            in config["languages"],
            "Unsupported language.",
        )

        language_counts[
            participant["language"]
        ] += 1

    sequence_counts = Counter()

    seen_sequences = set()

    eligible_count = 0

    class_counts = Counter()

    eligible_classes = Counter()

    input_status_counts = Counter()

    modality_counts = Counter()

    feature_samples = {
        name: []
        for name in rf.get_feature_order(
            feature_config
        )
    }

    for observation_id, feature in feature_index.items():

        label = label_index[observation_id]

        require(
            set(feature) == FEATURE_RECORD_FIELDS,
            "Unexpected feature record fields.",
        )

        require_synthetic(feature)

        require_synthetic(label)

        participant_id = feature["participant_id"]

        require(
            participant_id in participant_index,
            "Unknown participant.",
        )

        require(
            label["participant_id"] == participant_id,
            "Feature-label participant mismatch.",
        )

        require(
            rt.validate_label_record(
                label,
                target_config,
            ) == [],
            "Invalid label record.",
        )

        require(
            label["label_provenance"][
                "source_record_id"
            ] == f"{observation_id}-STATE",
            "Label provenance mismatch.",
        )

        require(
            label["label_status"] == "available",
            "Missing generated reference label.",
        )

        sequence = feature["sequence_index"]

        require(
            type(sequence) is int
            and 0 <= sequence
            < config["windows_per_participant"],
            "Invalid sequence index.",
        )

        require(
            (participant_id, sequence)
            not in seen_sequences,
            "Duplicate participant window.",
        )

        seen_sequences.add(
            (participant_id, sequence)
        )

        sequence_counts[participant_id] += 1

        require(
            observation_id
            == f"{participant_id}-W{sequence + 1:02d}",
            "Observation identity mismatch.",
        )

        start = parse_timestamp(
            feature["window_start"]
        )

        end = parse_timestamp(
            feature["window_end"]
        )

        expected_start = parse_timestamp(
            config["start_date"] + "T00:00:00Z"
        ) + timedelta(
            days=sequence * config["window_days"]
        )

        require(
            start == expected_start
            and end - start == timedelta(
                days=config["window_days"]
            ),
            "Invalid temporal window.",
        )

        require(
            feature["feature_schema_id"]
            == feature_config["feature_schema_id"]
            and feature["feature_schema_version"]
            == feature_config[
                "feature_schema_version"
            ],
            "Feature schema mismatch.",
        )

        vector = rf.build_ordered_vector(
            feature["feature_values"],
            feature_config,
        )

        for field in (
            "availability_mask",
            "available_modalities",
            "input_status",
        ):

            require(
                canonical_json(feature[field])
                == canonical_json(vector[field]),
                f"Inconsistent feature metadata: {field}",
            )

        for modality in rf.MODALITIES:

            count = vector[
                "modality_feature_counts"
            ][modality]

            require(
                count in (0, 4),
                "Unexpected partial modality generation.",
            )

        label_value = label["label_value"]

        require(
            type(label_value) is int
            and label_value in (0, 1),
            "Invalid binary label.",
        )

        class_counts[label_value] += 1

        input_status_counts[
            vector["input_status"]
        ] += 1

        for modality in vector["available_modalities"]:

            modality_counts[modality] += 1

        if vector["input_status"] == "available":

            eligible_count += 1

            eligible_classes[label_value] += 1

        for name, value in feature[
            "feature_values"
        ].items():

            if value is not None:

                feature_samples[name].append(
                    (value, label_value)
                )

    require(
        set(sequence_counts)
        == set(participant_index),
        "Participant observation coverage mismatch.",
    )

    require(
        all(
            count == config["windows_per_participant"]
            for count in sequence_counts.values()
        ),
        "Incomplete participant window coverage.",
    )

    require(
        set(eligible_classes) == {0, 1},
        "Eligible observations require both classes.",
    )

    feature_statistics = {}

    shortcut_warnings = []

    for name, samples in feature_samples.items():

        require(
            len(samples) >= 2,
            f"Insufficient feature samples: {name}",
        )

        values = [
            value for value, label in samples
        ]

        targets = [
            label for value, label in samples
        ]

        require(
            len(set(values)) > 1,
            f"Constant feature: {name}",
        )

        correlation = None

        if len(set(targets)) > 1:

            correlation = statistics.correlation(
                values,
                targets,
            )

        if (
            correlation is not None
            and abs(correlation) >= 0.90
        ):

            shortcut_warnings.append(
                f"High marginal target correlation: {name}"
            )

        negative = [
            value
            for value, label in samples
            if label == 0
        ]

        positive = [
            value
            for value, label in samples
            if label == 1
        ]

        perfect_separation = (
            bool(negative)
            and bool(positive)
            and (
                max(negative) < min(positive)
                or max(positive) < min(negative)
            )
        )

        if perfect_separation:

            shortcut_warnings.append(
                f"Perfect single-feature separation: {name}"
            )

        feature_statistics[name] = {
            "available_count": len(values),
            "missing_count": (
                expected_count - len(values)
            ),
            "minimum": min(values),
            "maximum": max(values),
            "mean": statistics.mean(values),
            "standard_deviation": statistics.pstdev(
                values
            ),
            "target_correlation": correlation,
            "perfect_class_separation": (
                perfect_separation
            ),
        }

    positive_rate = (
        eligible_classes[1] / eligible_count
    )

    if not 0.20 <= positive_rate <= 0.80:

        shortcut_warnings.append(
            "Eligible class distribution outside "
            "proposed balance range."
        )

    return {
        "participant_count": len(participants),
        "observation_count": len(features),
        "label_count": len(labels),
        "eligible_observation_count": eligible_count,
        "excluded_all_missing_count": (
            expected_count - eligible_count
        ),
        "language_counts": dict(language_counts),
        "class_counts": {
            str(key): value
            for key, value in class_counts.items()
        },
        "eligible_class_counts": {
            str(key): value
            for key, value in eligible_classes.items()
        },
        "eligible_positive_rate": positive_rate,
        "input_status_counts": dict(
            input_status_counts
        ),
        "modality_availability_counts": {
            modality: modality_counts[modality]
            for modality in rf.MODALITIES
        },
        "feature_statistics": feature_statistics,
        "shortcut_warnings": shortcut_warnings,
    }


def assess_benchmark(output_dir=OUTPUT_DIR):

    output_dir = Path(output_dir)

    config = load_config()

    feature_config = rf.load_config()

    target_config = rt.load_config()

    require_valid_config(config)

    records = {
        name: read_jsonl(output_dir / name)
        for name in DATA_FILES
    }

    manifest = read_json(
        output_dir / "generation_manifest.json"
    )

    validate_manifest(
        manifest,
        output_dir,
        config,
        feature_config,
        target_config,
        records,
    )

    summary = validate_records(
        records,
        config,
        feature_config,
        target_config,
    )

    regenerated = generate_benchmark(
        config,
        feature_config,
        target_config,
    )

    require(
        canonical_json(records)
        == canonical_json(regenerated),
        "Reproducibility mismatch.",
    )

    report = {
        "report_version": REPORT_VERSION,
        "dataset_id": "DS11",
        "dataset_version": config["dataset_version"],
        "overall_status": (
            "REQUIRES_REVIEW"
            if summary["shortcut_warnings"]
            else "PASS_WITH_LIMITATIONS"
        ),
        "manifest_integrity": "PASS",
        "record_integrity": "PASS",
        "feature_label_alignment": "PASS",
        "deterministic_regeneration": "PASS",
        "direct_feature_allowlist": "PASS",
        "summary": summary,
        "verification_boundaries": {
            "generator_dependency": (
                "FEATURES_AND_LABELS_SHARE_SYNTHETIC_STATE"
            ),
            "complete_target_leakage_prevention": (
                "NOT_ESTABLISHED"
            ),
            "preprocessing_leakage": "NOT_EVALUATED",
            "cross_split_leakage": "NOT_EVALUATED",
            "participant_split_created": False,
            "model_training_performed": False,
            "clinical_assessment": False,
            "empirical_validity": "NOT_EVALUATED",
        },
    }

    report["report_digest"] = stable_digest(
        report
    )

    return report


def render_markdown(report):

    summary = report["summary"]

    lines = [
        "# DS11 Reference Benchmark Report",
        "",
        f"Status: {report['overall_status']}",
        "",
        "## Dataset Summary",
        "",
        "| Metric | Result |",
        "|---|---|",
    ]

    for key in (
        "participant_count",
        "observation_count",
        "label_count",
        "eligible_observation_count",
        "excluded_all_missing_count",
        "eligible_positive_rate",
    ):

        lines.append(
            f"| {key} | {summary[key]} |"
        )

    lines.extend([
        "",
        "## Class Distribution",
        "",
        "| Class | All observations | Eligible |",
        "|---|---|---|",
    ])

    for label in ("0", "1"):

        lines.append(
            f"| {label} | "
            f"{summary['class_counts'].get(label, 0)} | "
            f"{summary['eligible_class_counts'].get(label, 0)} |"
        )

    lines.extend([
        "",
        "## Feature Diagnostics",
        "",
        "| Feature | Available | Missing | Correlation |",
        "|---|---|---|---|",
    ])

    for name, stats in summary[
        "feature_statistics"
    ].items():

        correlation = stats["target_correlation"]

        formatted = (
            "N/A"
            if correlation is None
            else f"{correlation:.4f}"
        )

        lines.append(
            f"| {name} | "
            f"{stats['available_count']} | "
            f"{stats['missing_count']} | "
            f"{formatted} |"
        )

    lines.extend([
        "",
        "## Shortcut Warnings",
        "",
    ])

    warnings = summary["shortcut_warnings"]

    if warnings:

        lines.extend(
            f"- {warning}"
            for warning in warnings
        )

    else:

        lines.append(
            "No warnings under the configured diagnostics."
        )

    lines.extend([
        "",
        "## Research Boundaries",
        "",
        "Features and labels share an artificial latent state.",
        "",
        "Marginal diagnostics do not prove absence of leakage.",
        "",
        "No model training or clinical assessment was performed.",
        "",
        "Participant splitting and preprocessing remain pending.",
    ])

    return "\n".join(lines) + "\n"


def write_reports(report, output_dir=REPORT_DIR):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_json(
        output_dir / "reference_benchmark_report.json",
        report,
    )

    (
        output_dir / "reference_benchmark_report.md"
    ).write_text(
        render_markdown(report),
        encoding="utf-8",
    )


def main():

    print("=" * 65)
    print("C4 - DS11 BENCHMARK SUITABILITY")
    print("=" * 65)

    try:

        before = snapshot_existing_assets()

        report = assess_benchmark()

        after = snapshot_existing_assets()

        require(
            before == after,
            "Existing dataset assets changed.",
        )

        write_reports(report)

        print("Manifest integrity: PASSED")
        print("Record integrity: PASSED")
        print("Feature-label alignment: PASSED")
        print("Deterministic regeneration: PASSED")
        print("Direct feature allowlist: PASSED")
        print("Existing asset preservation: PASSED")

        summary = report["summary"]

        for key, value in summary.items():

            if key == "feature_statistics":

                continue

            print(f"{key}: {value}")

        print("\nFeature target correlations:")

        for name, stats in summary[
            "feature_statistics"
        ].items():

            print(
                name,
                stats["target_correlation"],
            )

        print(
            "\nOverall status:",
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
