
import sys

from copy import deepcopy
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts/modeling"),
)

from generate_reference_benchmark import (
    generate_benchmark,
    write_benchmark,
)

from reference_split import (
    load_config,
    validate_config,
    build_participant_assignments,
    build_observation_assignments,
    generate_assignments,
    write_split,
    stable_digest,
    snapshot_benchmark,
)

from validate_reference_split import (
    assess_assignments,
    assess_split,
    render_markdown,
)


@pytest.fixture(scope="module")
def config():

    return load_config()


@pytest.fixture(scope="module")
def records():

    return generate_benchmark()


@pytest.fixture(scope="module")
def assignments(records, config):

    return generate_assignments(records, config)


@pytest.fixture(scope="module")
def summary(records, assignments, config):

    return assess_assignments(
        records,
        assignments,
        config,
    )


@pytest.fixture(scope="module")
def persisted_split(tmp_path_factory):

    root = tmp_path_factory.mktemp("reference_split")

    benchmark = root / "benchmark"

    split = root / "partitions"

    write_benchmark(benchmark)

    before = snapshot_benchmark(benchmark)

    write_split(split, benchmark)

    assert before == snapshot_benchmark(benchmark)

    return split, benchmark


@pytest.fixture(scope="module")
def report(persisted_split):

    split, benchmark = persisted_split

    return assess_split(split, benchmark)


def test_valid_configuration(config):

    assert validate_config(config) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("random_seed", 99),
        ("dataset_id", "DS10"),
        ("split_unit", "observation"),
        ("stratification_field", "target"),
        ("require_zero_participant_overlap", False),
        ("require_zero_observation_overlap", False),
        ("allow_test_partition_for_model_selection", True),
        ("allow_test_partition_for_preprocessing_fit", True),
        ("is_clinical_assessment", True),
    ],
)
def test_invalid_configuration(config, field, value):

    invalid = deepcopy(config)

    invalid[field] = value

    assert validate_config(invalid)


def test_participant_assignment_count(assignments):

    assert len(
        assignments["participant_assignments.jsonl"]
    ) == 300


def test_observation_assignment_count(assignments):

    assert len(
        assignments["observation_assignments.jsonl"]
    ) == 3600


@pytest.mark.parametrize(
    "partition,participants,windows",
    [
        ("train", 210, 2520),
        ("validation", 45, 540),
        ("test", 45, 540),
    ],
)
def test_partition_sizes(
    summary,
    partition,
    participants,
    windows,
):

    stats = summary["partitions"][partition]

    assert stats["participant_count"] == participants

    assert stats["observation_count"] == windows


@pytest.mark.parametrize(
    "partition,expected",
    [
        ("train", 70),
        ("validation", 15),
        ("test", 15),
    ],
)
def test_language_stratification(
    summary,
    partition,
    expected,
):

    assert summary["partitions"][partition][
        "language_counts"
    ] == {
        "en": expected,
        "si": expected,
        "ta": expected,
    }


def test_zero_participant_overlap(summary):

    assert not any(
        summary["participant_overlap"].values()
    )


def test_zero_observation_overlap(summary):

    assert not any(
        summary["observation_overlap"].values()
    )


def test_eligible_observation_count(summary):

    assert sum(
        stats["eligible_count"]
        for stats in summary["partitions"].values()
    ) == 3502


def test_excluded_observation_count(summary):

    assert sum(
        stats["excluded_count"]
        for stats in summary["partitions"].values()
    ) == 98


@pytest.mark.parametrize(
    "partition",
    ["train", "validation", "test"],
)
def test_both_classes_present(summary, partition):

    assert set(
        summary["partitions"][partition][
            "eligible_class_counts"
        ]
    ) == {"0", "1"}


def test_total_class_distribution(summary):

    negative = sum(
        stats["eligible_class_counts"]["0"]
        for stats in summary["partitions"].values()
    )

    positive = sum(
        stats["eligible_class_counts"]["1"]
        for stats in summary["partitions"].values()
    )

    assert negative == 2090

    assert positive == 1412


def test_deterministic_assignment(
    records,
    assignments,
    config,
):

    assert generate_assignments(
        records,
        config,
    ) == assignments


def test_input_order_independence(
    records,
    assignments,
    config,
):

    reversed_records = {
        name: list(reversed(collection))
        for name, collection in records.items()
    }

    assert generate_assignments(
        reversed_records,
        config,
    ) == assignments


def test_source_record_preservation(
    records,
    config,
):

    before = stable_digest(records)

    generate_assignments(records, config)

    assert stable_digest(records) == before


def test_label_independent_assignment(
    records,
    assignments,
    config,
):

    modified = deepcopy(records)

    for label in modified["label_records.jsonl"]:

        label["label_value"] = (
            1 - label["label_value"]
        )

    # Assignment generation does not inspect labels.
    # This intentionally invalid label fixture is not
    # passed to the benchmark suitability validator.

    assert generate_assignments(
        modified,
        config,
    ) == assignments


def test_duplicate_participant_rejected(records):

    invalid = deepcopy(
        records["participants.jsonl"]
    )

    invalid[1] = deepcopy(invalid[0])

    with pytest.raises(ValueError):

        build_participant_assignments(invalid)


def test_invalid_language_rejected(records):

    invalid = deepcopy(
        records["participants.jsonl"]
    )

    invalid[0]["language"] = "unknown"

    with pytest.raises(ValueError):

        build_participant_assignments(invalid)


def test_duplicate_observation_rejected(
    records,
    assignments,
):

    invalid = deepcopy(
        records["feature_records.jsonl"]
    )

    invalid[1] = deepcopy(invalid[0])

    with pytest.raises(ValueError):

        build_observation_assignments(
            invalid,
            assignments[
                "participant_assignments.jsonl"
            ],
        )


def test_unknown_participant_rejected(
    records,
    assignments,
):

    invalid = deepcopy(
        records["feature_records.jsonl"]
    )

    invalid[0]["participant_id"] = "UNKNOWN"

    with pytest.raises(ValueError):

        build_observation_assignments(
            invalid,
            assignments[
                "participant_assignments.jsonl"
            ],
        )


@pytest.mark.parametrize(
    "change",
    [
        "participant_partition",
        "observation_partition",
        "missing_observation",
        "incorrect_eligibility",
        "clinical_claim",
        "unexpected_target_field",
    ],
)
def test_invalid_assignment_rejected(
    records,
    assignments,
    change,
):

    invalid = deepcopy(assignments)

    participants = invalid[
        "participant_assignments.jsonl"
    ]

    observations = invalid[
        "observation_assignments.jsonl"
    ]

    if change == "participant_partition":

        participants[0]["partition"] = "invalid"

    elif change == "observation_partition":

        current = observations[0]["partition"]

        observations[0]["partition"] = (
            "test" if current != "test" else "train"
        )

    elif change == "missing_observation":

        observations.pop()

    elif change == "incorrect_eligibility":

        observations[0]["supervised_eligible"] = (
            not observations[0]["supervised_eligible"]
        )

    elif change == "clinical_claim":

        observations[0]["is_clinical_assessment"] = True

    elif change == "unexpected_target_field":

        observations[0]["label_value"] = 1

    with pytest.raises(ValueError):

        assess_assignments(records, invalid)


def test_cross_partition_vector_detection(
    records,
    assignments,
):

    modified = deepcopy(records)

    assignment_index = {
        item["observation_id"]: item
        for item in assignments[
            "observation_assignments.jsonl"
        ]
    }

    train_record = next(
        item
        for item in modified["feature_records.jsonl"]
        if assignment_index[
            item["observation_id"]
        ]["partition"] == "train"
        and item["input_status"] == "available"
    )

    test_record = next(
        item
        for item in modified["feature_records.jsonl"]
        if assignment_index[
            item["observation_id"]
        ]["partition"] == "test"
        and item["input_status"] == "available"
    )

    for field in (
        "feature_values",
        "availability_mask",
        "available_modalities",
        "input_status",
    ):

        test_record[field] = deepcopy(
            train_record[field]
        )

    result = assess_assignments(
        modified,
        assignments,
    )

    assert result[
        "cross_partition_exact_vector_groups"
    ] >= 1

    assert result["warnings"]


def test_manifest_integrity(report):

    assert report["manifest_integrity"] == "PASS"


def test_source_benchmark_preservation(report):

    assert report[
        "source_benchmark_preservation"
    ] == "PASS"


def test_report_digest(report):

    body = deepcopy(report)

    digest = body.pop("report_digest")

    assert stable_digest(body) == digest


def test_research_boundaries(report):

    boundaries = report["verification_boundaries"]

    assert boundaries["clinical_assessment"] is False

    assert boundaries[
        "model_training_performed"
    ] is False

    assert boundaries[
        "actual_content_leakage"
    ] == "NOT_EVALUATED"


def test_markdown_report(report):

    text = render_markdown(report)

    assert "Partition Summary" in text

    assert "Leakage Diagnostics" in text


def test_existing_split_not_overwritten(
    persisted_split,
):

    split, benchmark = persisted_split

    with pytest.raises(FileExistsError):

        write_split(split, benchmark)


def test_modified_assignment_file_rejected(
    persisted_split,
    tmp_path,
):

    import shutil

    split, benchmark = persisted_split

    destination = tmp_path / "modified"

    shutil.copytree(split, destination)

    path = destination / "observation_assignments.jsonl"

    with path.open("a", encoding="utf-8") as handle:

        handle.write('{"invalid": true}\n')

    with pytest.raises(ValueError):

        assess_split(destination, benchmark)
