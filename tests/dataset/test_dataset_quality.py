
import sys

from copy import deepcopy
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts" / "dataset")
)

from validate_dataset_quality import (
    SYNTHETIC_DIR,
    audit_inventory,
    audit_required_files,
    audit_exact_duplicates,
    audit_participant_references,
    audit_split_isolation,
    audit_temporal_windows,
    audit_prediction_timing,
    audit_synthetic_provenance,
    audit_scenario_overlap,
    audit_result,
    build_report,
    pending_evaluations,
    read_records
)


@pytest.fixture(scope="module")
def datasets():

    result, inventory, records = (
        audit_inventory()
    )

    assert result["status"] == "PASS"

    return records


# ============================================================
# INVENTORY TESTS
# ============================================================

def test_dataset_inventory():

    result, inventory, datasets = (
        audit_inventory()
    )

    assert result["status"] == "PASS"

    assert len(inventory) == 13

    assert len(datasets) == 13


def test_required_files():

    result = audit_required_files()

    assert result["status"] == "PASS"


def test_dataset_hashes():

    result, inventory, datasets = (
        audit_inventory()
    )

    for info in inventory.values():

        assert len(info["sha256"]) == 64


# ============================================================
# DUPLICATE TESTS
# ============================================================

def test_no_exact_duplicates(datasets):

    result = audit_exact_duplicates(
        datasets
    )

    assert result["status"] == "PASS"


def test_duplicate_detection():

    records = {
        "TEST": [
            {"id": "A"},
            {"id": "A"}
        ]
    }

    result = audit_exact_duplicates(
        records
    )

    assert result["status"] == "FAIL"

    assert result["details"]["TEST"] == 1


# ============================================================
# REFERENTIAL INTEGRITY TESTS
# ============================================================

def test_participant_references(datasets):

    result = audit_participant_references(
        datasets
    )

    assert result["status"] == "PASS"


def test_unknown_participant(datasets):

    modified = deepcopy(datasets)

    modified["DS06"][0][
        "participant_id"
    ] = "UNKNOWN_PARTICIPANT"

    result = audit_participant_references(
        modified
    )

    assert result["status"] == "FAIL"


# ============================================================
# SPLIT ISOLATION TESTS
# ============================================================

def test_split_isolation(datasets):

    result = audit_split_isolation(
        datasets["DS10-P"],
        datasets["DS10-W"],
        datasets["DS10-S"]
    )

    assert result["status"] == "PASS"


def test_cross_split_leakage(datasets):

    windows = deepcopy(
        datasets["DS10-W"]
    )

    original = windows[0]["split"]

    windows[0]["split"] = (
        "test"
        if original != "test"
        else "train"
    )

    result = audit_split_isolation(
        datasets["DS10-P"],
        windows,
        datasets["DS10-S"]
    )

    assert result["status"] == "FAIL"


def test_missing_split_assignment(datasets):

    assignments = deepcopy(
        datasets["DS10-S"]
    )

    assignments.pop()

    result = audit_split_isolation(
        datasets["DS10-P"],
        datasets["DS10-W"],
        assignments
    )

    assert result["status"] == "FAIL"


# ============================================================
# TEMPORAL INTEGRITY TESTS
# ============================================================

def test_temporal_integrity(datasets):

    result = audit_temporal_windows(
        datasets["DS10-W"]
    )

    assert result["status"] == "PASS"


def test_invalid_window_duration(datasets):

    windows = deepcopy(
        datasets["DS10-W"]
    )

    windows[0]["window_end"] = (
        windows[0]["window_start"]
    )

    result = audit_temporal_windows(
        windows
    )

    assert result["status"] == "FAIL"


def test_future_history_reference(datasets):

    windows = deepcopy(
        datasets["DS10-W"]
    )

    first = windows[0]

    future = next(
        row
        for row in windows

        if (
            row["participant_id"]
            == first["participant_id"]

            and row["sequence_index"]
            > first["sequence_index"]
        )
    )

    first["previous_valid_window_id"] = (
        future["window_id"]
    )

    result = audit_temporal_windows(
        windows
    )

    assert result["status"] == "FAIL"


def test_unknown_previous_window(datasets):

    windows = deepcopy(
        datasets["DS10-W"]
    )

    windows[0][
        "previous_valid_window_id"
    ] = "UNKNOWN_WINDOW"

    result = audit_temporal_windows(
        windows
    )

    assert result["status"] == "FAIL"


def test_prediction_chronology(datasets):

    result = audit_prediction_timing(
        datasets["DS06"]
    )

    assert result["status"] == "PASS"


def test_invalid_prediction_cutoff(datasets):

    predictions = deepcopy(
        datasets["DS06"]
    )

    predictions[0]["prediction_cutoff"] = (
        "2000-01-01T00:00:00+00:00"
    )

    result = audit_prediction_timing(
        predictions
    )

    assert result["status"] == "FAIL"


# ============================================================
# PROVENANCE TESTS
# ============================================================

def test_synthetic_provenance(datasets):

    result = audit_synthetic_provenance(
        datasets["DS10-W"]
    )

    assert result["status"] == "PASS"


def test_fabricated_model_claim(datasets):

    windows = deepcopy(
        datasets["DS10-W"]
    )

    windows[0]["is_trained_model"] = True

    result = audit_synthetic_provenance(
        windows
    )

    assert result["status"] == "FAIL"


def test_fabricated_evidence_claim(datasets):

    windows = deepcopy(
        datasets["DS10-W"]
    )

    windows[0][
        "actual_evidence_available"
    ] = True

    result = audit_synthetic_provenance(
        windows
    )

    assert result["status"] == "FAIL"


def test_fabricated_clinical_claim(datasets):

    windows = deepcopy(
        datasets["DS10-W"]
    )

    windows[0][
        "is_clinical_assessment"
    ] = True

    result = audit_synthetic_provenance(
        windows
    )

    assert result["status"] == "FAIL"


def test_missing_score_integrity(datasets):

    windows = deepcopy(
        datasets["DS10-W"]
    )

    missing = next(

        row for row in windows

        if row["simulation_status"]
        == "insufficient_input"
    )

    missing["simulated_score"] = 0.0

    result = audit_synthetic_provenance(
        windows
    )

    assert result["status"] == "FAIL"


# ============================================================
# LIMITATION REPORTING TESTS
# ============================================================

def test_scenario_overlap(datasets):

    result = audit_scenario_overlap(
        datasets["DS10-P"]
    )

    assert result["status"] == "WARNING"


def test_pending_evaluations():

    results = pending_evaluations()

    assert len(results) == 6

    assert all(

        result["status"] == "NOT_EVALUATED"

        for result in results
    )


# ============================================================
# REPORT TESTS
# ============================================================

def test_successful_report():

    results = [

        audit_result(
            "TEST001",
            "Example check",
            "PASS",
            []
        )
    ]

    report = build_report(
        {},
        results
    )

    assert report["overall_status"] == "PASS"


def test_report_with_limitations():

    results = [

        audit_result(
            "TEST001",
            "Example check",
            "PASS",
            []
        ),

        audit_result(
            "TEST002",
            "Pending evaluation",
            "NOT_EVALUATED",
            []
        )
    ]

    report = build_report(
        {},
        results
    )

    assert (
        report["overall_status"]
        == "PASS_WITH_LIMITATIONS"
    )


def test_failed_report():

    results = [

        audit_result(
            "TEST001",
            "Example check",
            "FAIL",
            ["Example failure"]
        )
    ]

    report = build_report(
        {},
        results
    )

    assert report["overall_status"] == "FAIL"


def test_no_unsupported_validation_claims():

    report = build_report(
        {},
        pending_evaluations()
    )

    assert (
        report["clinical_validity_established"]
        is False
    )

    assert (
        report[
            "actual_upstream_integration_verified"
        ]
        is False
    )



# ============================================================
# PREDICTION CHRONOLOGY REGRESSION TESTS
# ============================================================

def test_unavailable_prediction_null_timestamp(datasets):

    predictions = deepcopy(
        datasets["DS06"]
    )

    unavailable = [

        row for row in predictions

        if row["prediction_status"]
        == "insufficient_input"
    ]

    assert len(unavailable) == 2

    assert all(

        row["prediction_generated_at"] is None

        for row in unavailable
    )

    result = audit_prediction_timing(
        unavailable
    )

    assert result["status"] == "PASS"


def test_generated_prediction_missing_timestamp(datasets):

    predictions = deepcopy(
        datasets["DS06"]
    )

    generated = next(

        row for row in predictions

        if row["prediction_status"]
        == "generated"
    )

    generated["prediction_generated_at"] = None

    result = audit_prediction_timing(
        predictions
    )

    assert result["status"] == "FAIL"


def test_unavailable_prediction_with_timestamp(datasets):

    predictions = deepcopy(
        datasets["DS06"]
    )

    unavailable = next(

        row for row in predictions

        if row["prediction_status"]
        == "insufficient_input"
    )

    unavailable["prediction_generated_at"] = (
        unavailable["prediction_cutoff"]
    )

    result = audit_prediction_timing(
        predictions
    )

    assert result["status"] == "FAIL"


def test_prediction_generated_before_cutoff(datasets):

    predictions = deepcopy(
        datasets["DS06"]
    )

    generated = next(

        row for row in predictions

        if row["prediction_status"]
        == "generated"
    )

    generated["prediction_generated_at"] = (
        generated["window_start"]
    )

    result = audit_prediction_timing(
        predictions
    )

    assert result["status"] == "FAIL"


def test_unavailable_prediction_invalid_cutoff(datasets):

    predictions = deepcopy(
        datasets["DS06"]
    )

    unavailable = next(

        row for row in predictions

        if row["prediction_status"]
        == "insufficient_input"
    )

    unavailable["prediction_cutoff"] = (
        "2000-01-01T00:00:00+00:00"
    )

    result = audit_prediction_timing(
        predictions
    )

    assert result["status"] == "FAIL"
