
import json
import sys

from copy import deepcopy
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts/modeling"),
)

import reference_features as rf
import reference_target as rt

from generate_reference_benchmark import (
    load_config,
    validate_config,
    generate_benchmark,
    write_benchmark,
    stable_digest,
    canonical_json,
    clip,
)

from validate_reference_benchmark import (
    assess_benchmark,
    validate_records,
    unique_index,
    render_markdown,
)


@pytest.fixture(scope="module")
def config():

    return load_config()


@pytest.fixture(scope="module")
def feature_config():

    return rf.load_config()


@pytest.fixture(scope="module")
def target_config():

    return rt.load_config()


@pytest.fixture(scope="module")
def records(config, feature_config, target_config):

    return generate_benchmark(
        config,
        feature_config,
        target_config,
    )


@pytest.fixture(scope="module")
def benchmark_directory(tmp_path_factory):

    path = (
        tmp_path_factory.mktemp("ds11")
        / "benchmark"
    )

    write_benchmark(path)

    return path


@pytest.fixture(scope="module")
def report(benchmark_directory):

    return assess_benchmark(
        benchmark_directory
    )


def test_valid_configuration(config):

    assert validate_config(config) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("random_seed", 99),
        ("participant_count", 0),
        ("windows_per_participant", 1),
        ("dataset_id", "DS10"),
        ("data_origin", "external"),
        ("is_clinical_assessment", True),
        ("target_id", "UNKNOWN"),
    ],
)
def test_invalid_configuration(
    config,
    field,
    value,
):

    invalid = deepcopy(config)

    invalid[field] = value

    assert validate_config(invalid)


@pytest.mark.parametrize(
    "value,expected",
    [
        (-1.0, 0.0),
        (0.0, 0.0),
        (0.5, 0.5),
        (1.0, 1.0),
        (2.0, 1.0),
    ],
)
def test_clip(value, expected):

    assert clip(value) == expected


def test_participant_count(records):

    assert len(
        records["participants.jsonl"]
    ) == 300


def test_feature_record_count(records):

    assert len(
        records["feature_records.jsonl"]
    ) == 3600


def test_label_record_count(records):

    assert len(
        records["label_records.jsonl"]
    ) == 3600


def test_unique_participants(records):

    index = unique_index(
        records["participants.jsonl"],
        "participant_id",
    )

    assert len(index) == 300


def test_unique_observations(records):

    index = unique_index(
        records["feature_records.jsonl"],
        "observation_id",
    )

    assert len(index) == 3600


def test_feature_label_alignment(records):

    feature_ids = {
        item["observation_id"]
        for item in records["feature_records.jsonl"]
    }

    label_ids = {
        item["observation_id"]
        for item in records["label_records.jsonl"]
    }

    assert feature_ids == label_ids


def test_language_distribution(records):

    participants = records["participants.jsonl"]

    for language in ("en", "si", "ta"):

        assert sum(
            item["language"] == language
            for item in participants
        ) == 100


def test_deterministic_generation(
    records,
    config,
    feature_config,
    target_config,
):

    regenerated = generate_benchmark(
        config,
        feature_config,
        target_config,
    )

    assert stable_digest(records) == stable_digest(
        regenerated
    )


def test_configuration_preservation(
    config,
    feature_config,
    target_config,
):

    before = canonical_json([
        config,
        feature_config,
        target_config,
    ])

    generate_benchmark(
        config,
        feature_config,
        target_config,
    )

    assert canonical_json([
        config,
        feature_config,
        target_config,
    ]) == before


def test_feature_allowlist(
    records,
    feature_config,
):

    expected = set(
        rf.get_feature_order(feature_config)
    )

    for record in records["feature_records.jsonl"]:

        assert set(
            record["feature_values"]
        ) == expected


def test_all_missing_observations_exist(records):

    assert any(
        item["input_status"]
        == "insufficient_input"
        for item in records["feature_records.jsonl"]
    )


def test_both_classes_exist(records):

    assert {
        item["label_value"]
        for item in records["label_records.jsonl"]
    } == {0, 1}


def test_label_rule_consistency(records):

    for record in records["label_records.jsonl"]:

        state = record[
            "label_provenance"
        ]["reference_state"]

        assert record["label_value"] == int(
            state >= 0.60
        )


def test_no_split_assignments(records):

    for collection in records.values():

        for record in collection:

            assert "split" not in record


def test_synthetic_boundaries(records):

    for collection in records.values():

        for record in collection:

            assert record["data_origin"] == "synthetic"

            assert record[
                "is_clinical_assessment"
            ] is False


def test_manifest_validation(report):

    assert report["manifest_integrity"] == "PASS"


def test_record_validation(report):

    assert report["record_integrity"] == "PASS"


def test_reproducibility_validation(report):

    assert report[
        "deterministic_regeneration"
    ] == "PASS"


def test_eligible_count_accounting(report):

    summary = report["summary"]

    assert (
        summary["eligible_observation_count"]
        + summary["excluded_all_missing_count"]
    ) == 3600


def test_feature_statistics(report):

    assert len(
        report["summary"]["feature_statistics"]
    ) == 12


def test_research_boundaries(report):

    boundaries = report[
        "verification_boundaries"
    ]

    assert boundaries[
        "clinical_assessment"
    ] is False

    assert boundaries[
        "model_training_performed"
    ] is False

    assert boundaries[
        "complete_target_leakage_prevention"
    ] == "NOT_ESTABLISHED"


def test_report_digest(report):

    body = deepcopy(report)

    digest = body.pop("report_digest")

    assert stable_digest(body) == digest


def test_markdown_report(report):

    text = render_markdown(report)

    assert "DS11 Reference Benchmark Report" in text

    assert "Research Boundaries" in text


def test_existing_output_not_overwritten(
    benchmark_directory,
):

    with pytest.raises(FileExistsError):

        write_benchmark(
            benchmark_directory
        )


@pytest.mark.parametrize(
    "change",
    [
        "duplicate_participant",
        "duplicate_observation",
        "missing_label",
        "participant_mismatch",
        "invalid_feature",
        "target_feature",
        "incorrect_mask",
        "incorrect_label",
        "clinical_claim",
        "incorrect_window",
        "incorrect_provenance",
    ],
)
def test_invalid_records_rejected(
    records,
    config,
    feature_config,
    target_config,
    change,
):

    invalid = deepcopy(records)

    participants = invalid["participants.jsonl"]

    features = invalid["feature_records.jsonl"]

    labels = invalid["label_records.jsonl"]

    if change == "duplicate_participant":

        participants[1] = deepcopy(
            participants[0]
        )

    elif change == "duplicate_observation":

        features[1] = deepcopy(features[0])

    elif change == "missing_label":

        labels.pop()

    elif change == "participant_mismatch":

        labels[0]["participant_id"] = "UNKNOWN"

    elif change == "invalid_feature":

        features[0]["feature_values"][
            "text_sentiment_score"
        ] = 99

    elif change == "target_feature":

        features[0]["feature_values"][
            "label_value"
        ] = 1

    elif change == "incorrect_mask":

        features[0]["availability_mask"] = [2] * 12

    elif change == "incorrect_label":

        labels[0]["label_value"] = (
            1 - labels[0]["label_value"]
        )

    elif change == "clinical_claim":

        features[0]["is_clinical_assessment"] = True

    elif change == "incorrect_window":

        features[0]["window_end"] = (
            features[0]["window_start"]
        )

    elif change == "incorrect_provenance":

        labels[0]["label_provenance"][
            "source_record_id"
        ] = "UNKNOWN"

    with pytest.raises(ValueError):

        validate_records(
            invalid,
            config,
            feature_config,
            target_config,
        )


def test_modified_dataset_rejected(
    tmp_path,
    benchmark_directory,
):

    import shutil

    destination = tmp_path / "modified"

    shutil.copytree(
        benchmark_directory,
        destination,
    )

    path = destination / "participants.jsonl"

    with path.open(
        "a",
        encoding="utf-8",
    ) as handle:

        handle.write(
            json.dumps({"invalid": True}) + "\n"
        )

    with pytest.raises(ValueError):

        assess_benchmark(destination)
