
import sys

from copy import deepcopy
from pathlib import Path
from collections import Counter

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts" / "dataset")
)

from generate_synthetic_expansion import (
    load_config,
    build_dataset,
    build_manifest,
    validate_config
)

from validate_synthetic_expansion import (
    validate_schema,
    validate_structure,
    validate_splits,
    validate_windows,
    validate_reproducibility
)


@pytest.fixture(scope="module")
def config():

    return load_config()


@pytest.fixture(scope="module")
def dataset(config):

    return build_dataset(config)


# =========================================================
# POSITIVE TESTS
# =========================================================

def test_participant_count(dataset):

    assert len(
        dataset["participants.jsonl"]
    ) == 300


def test_window_count(dataset):

    assert len(
        dataset["temporal_windows.jsonl"]
    ) == 3600


def test_assignment_count(dataset):

    assert len(
        dataset["split_assignments.jsonl"]
    ) == 300


def test_schema_valid(dataset):

    assert validate_schema(dataset) == []


def test_structure_valid(dataset, config):

    assert validate_structure(
        dataset,
        config
    ) == []


def test_splits_valid(dataset, config):

    assert validate_splits(
        dataset,
        config
    ) == []


def test_temporal_windows_valid(dataset, config):

    assert validate_windows(
        dataset,
        config
    ) == []


def test_reproducibility(dataset, config):

    assert validate_reproducibility(
        dataset,
        config
    ) == []


def test_language_balance(dataset):

    counts = Counter(
        row["language"]
        for row in dataset["participants.jsonl"]
    )

    assert dict(counts) == {
        "en": 100,
        "si": 100,
        "ta": 100
    }


def test_scenario_balance(dataset):

    counts = Counter(
        row["scenario_name"]
        for row in dataset["participants.jsonl"]
    )

    assert len(counts) == 6

    assert set(counts.values()) == {50}


def test_split_counts(dataset):

    counts = Counter(
        row["split"]
        for row in dataset["participants.jsonl"]
    )

    assert dict(counts) == {
        "train": 210,
        "validation": 45,
        "test": 45
    }


def test_manifest_reproducibility(dataset, config):

    first = build_manifest(
        config,
        dataset
    )

    second = build_manifest(
        config,
        build_dataset(config)
    )

    assert first == second


def test_forced_missing_windows(dataset):

    rows = [
        row
        for row in dataset["temporal_windows.jsonl"]
        if row["scenario_name"]
        == "fluctuating_with_missing_windows"
        and row["sequence_index"] in [3, 8]
    ]

    assert len(rows) == 100

    for row in rows:

        assert row["simulated_score"] is None

        assert row["available_modality_count"] == 0


# =========================================================
# NEGATIVE TESTS
# =========================================================

def test_duplicate_participant(dataset, config):

    modified = deepcopy(dataset)

    modified["participants.jsonl"].append(
        modified["participants.jsonl"][0]
    )

    assert validate_structure(
        modified,
        config
    )


def test_missing_window(dataset, config):

    modified = deepcopy(dataset)

    modified["temporal_windows.jsonl"].pop()

    assert validate_structure(
        modified,
        config
    )


def test_cross_split_leakage(dataset, config):

    modified = deepcopy(dataset)

    row = modified["temporal_windows.jsonl"][0]

    row["split"] = (
        "test"
        if row["split"] != "test"
        else "train"
    )

    errors = validate_splits(
        modified,
        config
    )

    assert any(
        "leakage" in error.lower()
        for error in errors
    )


def test_invalid_modality_count(dataset, config):

    modified = deepcopy(dataset)

    modified["temporal_windows.jsonl"][0][
        "available_modality_count"
    ] = 99

    assert validate_windows(
        modified,
        config
    )


def test_wrong_previous_reference(dataset, config):

    modified = deepcopy(dataset)

    modified["temporal_windows.jsonl"][0][
        "previous_valid_window_id"
    ] = "XWIN999999"

    assert validate_windows(
        modified,
        config
    )


def test_fabricated_evidence(dataset):

    modified = deepcopy(dataset)

    modified["temporal_windows.jsonl"][0][
        "actual_evidence_available"
    ] = True

    assert validate_schema(modified)


def test_fabricated_model_claim(dataset):

    modified = deepcopy(dataset)

    modified["temporal_windows.jsonl"][0][
        "is_trained_model"
    ] = True

    assert validate_schema(modified)


def test_missing_score_replaced_with_zero(dataset):

    modified = deepcopy(dataset)

    row = next(
        row
        for row in modified["temporal_windows.jsonl"]
        if row["simulation_status"]
        == "insufficient_input"
    )

    row["simulated_score"] = 0.0

    assert validate_schema(modified)


def test_modified_score_detected(dataset, config):

    modified = deepcopy(dataset)

    row = next(
        row
        for row in modified["temporal_windows.jsonl"]
        if row["simulated_score"] is not None
    )

    row["simulated_score"] = (
        0.99
        if row["simulated_score"] != 0.99
        else 0.01
    )

    assert validate_reproducibility(
        modified,
        config
    )


def test_invalid_config(config):

    modified = deepcopy(config)

    modified["participant_count"] = 0

    with pytest.raises(ValueError):

        validate_config(modified)


def test_different_seed_changes_dataset(config):

    modified = deepcopy(config)

    modified["random_seed"] += 1

    assert build_dataset(config) != (
        build_dataset(modified)
    )
