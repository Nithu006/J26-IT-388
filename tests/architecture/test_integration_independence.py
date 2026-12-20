
import json
import sys

from copy import deepcopy
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts" / "architecture"),
)


import integration_independence as module

from integration_independence import (
    INTERFACE_VERSION,
    REPORT_VERSION,
    SCENARIOS,
    ScenarioResult,
    require,
    expect_exception,
    stable_digest,
    snapshot_dataset_assets,
    compare_asset_manifests,
    execute_scenario,
    run_independence_suite,
    render_markdown_report,
    write_reports,
)


@pytest.fixture(scope="module")
def report():

    return run_independence_suite()


@pytest.fixture
def asset_root(tmp_path):

    directories = (
        "data/synthetic",
        "data/schemas",
        "data/configs",
        "contracts/schemas",
        "contracts/examples",
    )

    for directory in directories:

        path = tmp_path / directory

        path.mkdir(
            parents=True,
            exist_ok=True,
        )

        (path / "example.json").write_text(
            '{"fixture": true}',
            encoding="utf-8",
        )

    return tmp_path


# ==================================================
# 1. Interface and scenario registry
# ==================================================

def test_interface_version():

    assert INTERFACE_VERSION == (
        "integration-independence-v1.0.0"
    )


def test_report_version():

    assert REPORT_VERSION == "1.0.0"


def test_scenario_count():

    assert len(SCENARIOS) == 18


def test_unique_scenario_ids():

    identifiers = [
        item[0]
        for item in SCENARIOS
    ]

    assert len(set(identifiers)) == 18


def test_sequential_scenario_ids():

    assert [
        item[0]
        for item in SCENARIOS
    ] == [
        f"IIT{index:03d}"
        for index in range(1, 19)
    ]


def test_scenario_operations_callable():

    assert all(
        callable(item[3])
        for item in SCENARIOS
    )


def test_scenario_metadata():

    assert all(
        isinstance(item[1], str)
        and bool(item[1])
        and isinstance(item[2], str)
        and bool(item[2])
        for item in SCENARIOS
    )


# ==================================================
# 2. Individual system-level scenarios
# ==================================================

@pytest.mark.parametrize(
    "scenario_id,name,category,operation",
    SCENARIOS,
    ids=[
        item[0]
        for item in SCENARIOS
    ],
)
def test_independence_scenario(
    scenario_id,
    name,
    category,
    operation,
):

    result = execute_scenario(
        scenario_id,
        name,
        category,
        operation,
    )

    assert isinstance(
        result,
        ScenarioResult,
    )

    assert result.status == "PASS", result.error

    assert result.error is None

    assert isinstance(result.details, dict)


# ==================================================
# 3. Scenario runner behavior
# ==================================================

def test_successful_scenario():

    result = execute_scenario(
        "TEST001",
        "Successful scenario",
        "test",
        lambda: {"value": 0},
    )

    assert result.status == "PASS"

    assert result.details == {
        "value": 0
    }


def test_failed_scenario():

    def fail():

        raise ValueError(
            "Hypothetical scenario failure."
        )

    result = execute_scenario(
        "TEST002",
        "Failed scenario",
        "test",
        fail,
    )

    assert result.status == "FAIL"

    assert "ValueError" in result.error

    assert result.details == {}


@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        "invalid",
        123,
        True,
    ],
)
def test_invalid_scenario_details(value):

    result = execute_scenario(
        "TEST003",
        "Invalid details",
        "test",
        lambda: value,
    )

    assert result.status == "FAIL"


def test_non_serializable_details():

    result = execute_scenario(
        "TEST004",
        "Invalid serialization",
        "test",
        lambda: {
            "invalid": object()
        },
    )

    assert result.status == "FAIL"


def test_non_finite_details():

    result = execute_scenario(
        "TEST005",
        "Invalid numeric value",
        "test",
        lambda: {
            "value": float("nan")
        },
    )

    assert result.status == "FAIL"


def test_require_success():

    require(
        True,
        "Unexpected failure.",
    )


def test_require_failure():

    with pytest.raises(AssertionError):

        require(
            False,
            "Expected failure.",
        )


def test_expected_exception():

    def operation():

        raise ValueError("Expected.")

    error = expect_exception(
        ValueError,
        operation,
    )

    assert isinstance(error, ValueError)


def test_missing_expected_exception():

    with pytest.raises(AssertionError):

        expect_exception(
            ValueError,
            lambda: None,
        )


def test_wrong_exception_type():

    def operation():

        raise TypeError("Wrong type.")

    with pytest.raises(AssertionError):

        expect_exception(
            ValueError,
            operation,
        )


# ==================================================
# 4. Asset integrity
# ==================================================

def test_asset_manifest(asset_root):

    manifest = snapshot_dataset_assets(
        asset_root
    )

    assert len(manifest) == 5

    assert all(
        len(value) == 64
        for value in manifest.values()
    )


def test_asset_manifest_determinism(
    asset_root,
):

    assert snapshot_dataset_assets(
        asset_root
    ) == snapshot_dataset_assets(
        asset_root
    )


def test_unchanged_asset_manifest(
    asset_root,
):

    before = snapshot_dataset_assets(
        asset_root
    )

    after = snapshot_dataset_assets(
        asset_root
    )

    assert compare_asset_manifests(
        before,
        after,
    ) == {
        "added": [],
        "removed": [],
        "modified": [],
    }


def test_modified_asset_detection(
    asset_root,
):

    before = snapshot_dataset_assets(
        asset_root
    )

    path = (
        asset_root
        / "data/synthetic/example.json"
    )

    path.write_text(
        '{"fixture": false}',
        encoding="utf-8",
    )

    after = snapshot_dataset_assets(
        asset_root
    )

    changes = compare_asset_manifests(
        before,
        after,
    )

    assert changes["modified"] == [
        "data/synthetic/example.json"
    ]


def test_added_asset_detection(
    asset_root,
):

    before = snapshot_dataset_assets(
        asset_root
    )

    path = (
        asset_root
        / "data/synthetic/new.json"
    )

    path.write_text(
        "{}",
        encoding="utf-8",
    )

    after = snapshot_dataset_assets(
        asset_root
    )

    changes = compare_asset_manifests(
        before,
        after,
    )

    assert changes["added"] == [
        "data/synthetic/new.json"
    ]


def test_removed_asset_detection(
    asset_root,
):

    before = snapshot_dataset_assets(
        asset_root
    )

    (
        asset_root
        / "data/synthetic/example.json"
    ).unlink()

    after = snapshot_dataset_assets(
        asset_root
    )

    changes = compare_asset_manifests(
        before,
        after,
    )

    assert changes["removed"] == [
        "data/synthetic/example.json"
    ]


def test_missing_required_directory(
    tmp_path,
):

    with pytest.raises(AssertionError):

        snapshot_dataset_assets(
            tmp_path
        )


def test_binary_asset_support(
    asset_root,
):

    path = (
        asset_root
        / "data/synthetic/example.bin"
    )

    path.write_bytes(
        bytes([0, 1, 2, 255])
    )

    manifest = snapshot_dataset_assets(
        asset_root
    )

    assert (
        "data/synthetic/example.bin"
        in manifest
    )


def test_digest_key_order():

    assert stable_digest(
        {"a": 1, "b": 2}
    ) == stable_digest(
        {"b": 2, "a": 1}
    )


def test_digest_content_change():

    assert stable_digest(
        {"value": 1}
    ) != stable_digest(
        {"value": 2}
    )


# ==================================================
# 5. Complete suite
# ==================================================

def test_complete_suite_status(report):

    assert report["overall_status"] == (
        "PASS_WITH_LIMITATIONS"
    )


def test_complete_suite_summary(report):

    summary = report["summary"]

    assert summary["total_scenarios"] == 18

    assert summary["passed"] == 18

    assert summary["failed"] == 0


def test_complete_suite_asset_preservation(
    report,
):

    assert report["summary"][
        "asset_preservation"
    ] is True

    assert report["asset_integrity"][
        "before_digest"
    ] == report["asset_integrity"][
        "after_digest"
    ]


def test_complete_suite_scenario_order(
    report,
):

    assert [
        item["scenario_id"]
        for item in report["scenarios"]
    ] == [
        item[0]
        for item in SCENARIOS
    ]


def test_previous_regression_baseline(
    report,
):

    assert report[
        "previous_regression_baseline"
    ] == 905


def test_report_digest(report):

    content = deepcopy(report)

    digest = content.pop(
        "report_digest"
    )

    assert digest == stable_digest(content)


def test_report_digest_detects_change(
    report,
):

    content = deepcopy(report)

    digest = content.pop(
        "report_digest"
    )

    content["summary"]["passed"] = 0

    assert stable_digest(content) != digest


def test_report_research_boundaries(
    report,
):

    boundaries = report[
        "verification_boundaries"
    ]

    assert boundaries[
        "actual_upstream_compatibility"
    ] == "NOT_VERIFIED"

    assert boundaries[
        "actual_trained_model_execution"
    ] is False

    assert boundaries[
        "actual_explanation_generation"
    ] is False

    assert boundaries[
        "clinical_assessment"
    ] is False

    assert boundaries[
        "external_readiness_fixture_only"
    ] is True


def test_report_contains_limitations(
    report,
):

    assert report["limitations"]

    assert all(
        isinstance(item, str)
        for item in report["limitations"]
    )


# ==================================================
# 6. Failure propagation
# ==================================================

def test_suite_detects_failed_scenario(
    monkeypatch,
):

    def fail():

        raise ValueError(
            "Intentional failure."
        )

    monkeypatch.setattr(
        module,
        "SCENARIOS",
        (
            (
                "TEST001",
                "Failure",
                "test",
                fail,
            ),
        ),
    )

    result = run_independence_suite()

    assert result["overall_status"] == "FAIL"

    assert result["summary"]["failed"] == 1


def test_suite_continues_after_failure(
    monkeypatch,
):

    calls = []

    def fail():

        raise ValueError("Intentional failure.")

    def succeed():

        calls.append("executed")

        return {"success": True}

    monkeypatch.setattr(
        module,
        "SCENARIOS",
        (
            (
                "TEST001",
                "Failure",
                "test",
                fail,
            ),
            (
                "TEST002",
                "Success",
                "test",
                succeed,
            ),
        ),
    )

    result = run_independence_suite()

    assert calls == ["executed"]

    assert result["summary"]["passed"] == 1

    assert result["summary"]["failed"] == 1

    assert result["overall_status"] == "FAIL"


def test_suite_detects_asset_mutation(
    monkeypatch,
    asset_root,
):

    def snapshot():

        return snapshot_dataset_assets(
            asset_root
        )

    def mutate():

        path = (
            asset_root
            / "data/synthetic/example.json"
        )

        path.write_text(
            '{"changed": true}',
            encoding="utf-8",
        )

        return {"executed": True}

    monkeypatch.setattr(
        module,
        "snapshot_dataset_assets",
        snapshot,
    )

    monkeypatch.setattr(
        module,
        "SCENARIOS",
        (
            (
                "TEST001",
                "Asset mutation",
                "test",
                mutate,
            ),
        ),
    )

    result = run_independence_suite()

    assert result["summary"]["passed"] == 1

    assert result["summary"][
        "asset_preservation"
    ] is False

    assert result["overall_status"] == "FAIL"

    assert result["asset_integrity"][
        "changes"
    ]["modified"] == [
        "data/synthetic/example.json"
    ]


# ==================================================
# 7. Report generation
# ==================================================

def test_markdown_report(report):

    content = render_markdown_report(
        report
    )

    assert (
        "# Component 4 - Integration Independence Report"
        in content
    )

    assert "PASS_WITH_LIMITATIONS" in content

    assert "## Scenario Results" in content

    assert "## Asset Integrity" in content

    assert "## Verification Boundaries" in content

    assert "## Limitations" in content


@pytest.mark.parametrize(
    "scenario_id",
    [
        item[0]
        for item in SCENARIOS
    ],
)
def test_markdown_contains_scenario(
    report,
    scenario_id,
):

    assert scenario_id in (
        render_markdown_report(report)
    )


def test_write_reports(
    report,
    tmp_path,
):

    output = tmp_path / "reports"

    json_path, markdown_path = (
        write_reports(
            report,
            output_dir=output,
        )
    )

    assert json_path.is_file()

    assert markdown_path.is_file()

    restored = json.loads(
        json_path.read_text(
            encoding="utf-8"
        )
    )

    assert restored == report


def test_report_generation_determinism(
    report,
    tmp_path,
):

    first_json, first_md = write_reports(
        report,
        tmp_path / "first",
    )

    second_json, second_md = write_reports(
        report,
        tmp_path / "second",
    )

    assert first_json.read_bytes() == (
        second_json.read_bytes()
    )

    assert first_md.read_bytes() == (
        second_md.read_bytes()
    )


def test_report_generation_preserves_input(
    report,
    tmp_path,
):

    original = deepcopy(report)

    write_reports(
        report,
        tmp_path,
    )

    assert report == original
