from __future__ import annotations

import sys

from copy import deepcopy
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts" / "modeling"),
)

from validate_phase2_closure import (
    ClosureValidationError,
    EXPECTED_AUDIT_STATUS,
    MINIMUM_REGRESSION_BASELINE,
    sha256_file,
    stable_digest,
    snapshot_sources,
    inspect_regression,
    validate_regression,
    inspect_dataset_audit,
    validate_dataset_audit,
    check_case_pair,
)


@pytest.fixture
def regression_summary():

    return {
        "total": MINIMUM_REGRESSION_BASELINE,
        "passed": MINIMUM_REGRESSION_BASELINE,
        "failed": 0,
        "errors": 0,
        "skipped": 0,
        "module_counts": {
            "test_reference_inference": 150,
            "test_model_registry": 49,
            "test_reference_prediction_provider": 1,
            "test_phase2_closure": 1,
        },
    }


@pytest.fixture
def audit_text():

    lines = [
        f"[{status}] {check_id} - validation"
        for check_id, status
        in EXPECTED_AUDIT_STATUS.items()
    ]

    lines.append(
        "Overall status: PASS_WITH_LIMITATIONS"
    )

    return "\n".join(lines)


def build_case_pair(
    available=12,
    executed=True,
):

    status = (
        "generated"
        if executed
        else "insufficient_input"
    )

    probability = (
        0.45
        if executed
        else None
    )

    numerical = {
        "prediction_status": status,
        "trained_model_executed": executed,
        "probability": probability,

        "availability_mask": (
            [1] * available
            + [0] * (12 - available)
        ),
    }

    canonical = {
        "prediction_status": status,
        "trained_model_executed": executed,
        "probability": probability,
        "available_feature_count": available,
        "missing_feature_count": 12 - available,
        "fallback_used": False,
        "explanation_methods_declared": 0,
        "status": "PASS",
    }

    return numerical, canonical


def test_sha256_file(tmp_path):

    path = tmp_path / "sample.txt"

    path.write_bytes(b"abc")

    assert sha256_file(path) == (
        "ba7816bf8f01cfea414140de5dae2223"
        "b00361a396177a9cb410ff61f20015ad"
    )


def test_stable_digest_order_independence():

    assert stable_digest({
        "a": 1,
        "b": 2,
    }) == stable_digest({
        "b": 2,
        "a": 1,
    })


def test_source_change_detection(tmp_path):

    directory = (
        tmp_path / "scripts" / "modeling"
    )

    directory.mkdir(parents=True)

    source = directory / "example.py"

    source.write_text(
        "value = 1\n",
        encoding="utf-8",
    )

    before = snapshot_sources(tmp_path)

    source.write_text(
        "value = 2\n",
        encoding="utf-8",
    )

    after = snapshot_sources(tmp_path)

    assert before != after


def test_empty_source_inventory(tmp_path):

    with pytest.raises(
        ClosureValidationError
    ):

        snapshot_sources(tmp_path)


def test_junit_parsing(tmp_path):

    path = tmp_path / "regression.xml"

    path.write_text(
        """
        <testsuites>
            <testsuite>
                <testcase
                    classname="tests.modeling.test_reference_inference"
                    name="test_complete"
                />
                <testcase
                    classname="tests.modeling.test_reference_inference"
                    name="test_failed"
                >
                    <failure message="failure" />
                </testcase>
                <testcase
                    classname="tests.modeling.test_example"
                    name="test_skipped"
                >
                    <skipped />
                </testcase>
                <testcase
                    classname="tests.modeling.test_example"
                    name="test_error"
                >
                    <error message="error" />
                </testcase>
            </testsuite>
        </testsuites>
        """,
        encoding="utf-8",
    )

    summary = inspect_regression(path)

    assert summary["total"] == 4

    assert summary["passed"] == 1

    assert summary["failed"] == 1

    assert summary["errors"] == 1

    assert summary["skipped"] == 1

    assert summary["module_counts"][
        "test_reference_inference"
    ] == 2


def test_empty_junit_rejection(tmp_path):

    path = tmp_path / "empty.xml"

    path.write_text(
        "<testsuites />",
        encoding="utf-8",
    )

    with pytest.raises(
        ClosureValidationError
    ):

        inspect_regression(path)


def test_valid_regression_summary(
    regression_summary,
):

    validate_regression(regression_summary)


@pytest.mark.parametrize(
    "field",
    ["failed", "errors", "skipped"],
)
def test_regression_issue_rejection(
    regression_summary,
    field,
):

    regression_summary[field] = 1

    regression_summary["passed"] -= 1

    with pytest.raises(
        ClosureValidationError
    ):

        validate_regression(
            regression_summary
        )


def test_reduced_regression_inventory(
    regression_summary,
):

    regression_summary["total"] -= 1

    regression_summary["passed"] -= 1

    with pytest.raises(
        ClosureValidationError
    ):

        validate_regression(
            regression_summary
        )


@pytest.mark.parametrize(
    "module, reduced_count",
    [
        ("test_reference_inference", 149),
        ("test_model_registry", 48),
        ("test_reference_prediction_provider", 0),
        ("test_phase2_closure", 0),
    ],
)
def test_missing_regression_modules(
    regression_summary,
    module,
    reduced_count,
):

    regression_summary["module_counts"][
        module
    ] = reduced_count

    with pytest.raises(
        ClosureValidationError
    ):

        validate_regression(
            regression_summary
        )


def test_dataset_audit_parsing(audit_text):

    summary = inspect_dataset_audit(
        audit_text
    )

    assert summary["total_checks"] == 16

    assert summary["passed"] == 9

    assert summary["failed"] == 0

    assert summary["warnings"] == 1

    assert summary["not_evaluated"] == 6

    validate_dataset_audit(
        summary
    )


def test_dataset_audit_failure_rejection(
    audit_text,
):

    modified = audit_text.replace(
        "[PASS] DQ001",
        "[FAIL] DQ001",
    )

    summary = inspect_dataset_audit(
        modified
    )

    with pytest.raises(
        ClosureValidationError
    ):

        validate_dataset_audit(
            summary
        )


def test_dataset_audit_status_drift(
    audit_text,
):

    modified = audit_text.replace(
        "[WARNING] DQ010",
        "[PASS] DQ010",
    )

    summary = inspect_dataset_audit(
        modified
    )

    with pytest.raises(
        ClosureValidationError
    ):

        validate_dataset_audit(
            summary
        )


def test_duplicate_dataset_check(
    audit_text,
):

    modified = (
        audit_text
        + "\n[PASS] DQ001 - duplicate"
    )

    with pytest.raises(
        ClosureValidationError
    ):

        inspect_dataset_audit(
            modified
        )


def test_missing_dataset_audit():

    with pytest.raises(
        ClosureValidationError
    ):

        inspect_dataset_audit("")


@pytest.mark.parametrize(
    "available, executed",
    [
        (12, True),
        (9, True),
        (0, False),
    ],
)
def test_valid_reference_cases(
    available,
    executed,
):

    numerical, canonical = build_case_pair(
        available,
        executed,
    )

    check_case_pair(
        numerical,
        canonical,
        available,
        executed,
    )


def test_numerical_probability_mismatch():

    numerical, canonical = build_case_pair()

    canonical["probability"] = 0.46

    with pytest.raises(
        ClosureValidationError
    ):

        check_case_pair(
            numerical,
            canonical,
            12,
            True,
        )


@pytest.mark.parametrize(
    "value",
    [
        -0.1,
        1.1,
        True,
        None,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_probability(value):

    numerical, canonical = build_case_pair()

    numerical["probability"] = value

    canonical["probability"] = value

    with pytest.raises(
        ClosureValidationError
    ):

        check_case_pair(
            numerical,
            canonical,
            12,
            True,
        )


def test_all_missing_probability_rejection():

    numerical, canonical = build_case_pair(
        available=0,
        executed=False,
    )

    canonical["probability"] = 0.5

    with pytest.raises(
        ClosureValidationError
    ):

        check_case_pair(
            numerical,
            canonical,
            0,
            False,
        )


def test_availability_mask_mismatch():

    numerical, canonical = build_case_pair(
        available=9,
    )

    numerical["availability_mask"] = (
        [1] * 12
    )

    with pytest.raises(
        ClosureValidationError
    ):

        check_case_pair(
            numerical,
            canonical,
            9,
            True,
        )


def test_model_execution_state_mismatch():

    numerical, canonical = build_case_pair()

    canonical["trained_model_executed"] = False

    with pytest.raises(
        ClosureValidationError
    ):

        check_case_pair(
            numerical,
            canonical,
            12,
            True,
        )


def test_fallback_rejection():

    numerical, canonical = build_case_pair()

    canonical["fallback_used"] = True

    with pytest.raises(
        ClosureValidationError
    ):

        check_case_pair(
            numerical,
            canonical,
            12,
            True,
        )


def test_unverified_explanation_rejection():

    numerical, canonical = build_case_pair()

    canonical["explanation_methods_declared"] = 1

    with pytest.raises(
        ClosureValidationError
    ):

        check_case_pair(
            numerical,
            canonical,
            12,
            True,
        )


def test_case_preservation():

    numerical, canonical = build_case_pair()

    original = deepcopy(
        (numerical, canonical)
    )

    check_case_pair(
        numerical,
        canonical,
        12,
        True,
    )

    assert (numerical, canonical) == original