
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


from phase1_readiness import (
    CONFIG_PATH,
    COMPONENT_COUNTS,
    CONTRACT_FILES,
    EXPECTED_CONTRACTS,
    load_json,
    validate_requirements,
    validate_contract_inventory,
    validate_independence_report,
    validate_regression_result,
    assess_phase1_readiness,
    render_markdown,
    write_reports,
)

from integration_independence import stable_digest

from validate_phase1_readiness import (
    parse_regression_xml,
)


@pytest.fixture
def config():

    return load_json(CONFIG_PATH)


@pytest.fixture
def manifest():

    return {
        "data/synthetic/test.json": "a" * 64
    }


def sign_report(report):

    report.pop("report_digest", None)

    report["report_digest"] = stable_digest(report)

    return report


@pytest.fixture
def independence_report(manifest):

    digest = stable_digest(manifest)

    return sign_report({
        "report_version": "1.0.0",
        "interface_version": "integration-independence-v1.0.0",
        "project_id": "J26-IT-388",
        "component_id": "C4",
        "phase": "1.2",
        "step": 12,
        "previous_regression_baseline": 905,
        "overall_status": "PASS_WITH_LIMITATIONS",
        "summary": {
            "total_scenarios": 18,
            "passed": 18,
            "failed": 0,
            "asset_preservation": True,
            "assets_before": 1,
            "assets_after": 1,
        },
        "scenarios": [
            {
                "scenario_id": f"IIT{index:03d}",
                "status": "PASS",
                "error": None,
            }
            for index in range(1, 19)
        ],
        "asset_integrity": {
            "before_digest": digest,
            "after_digest": digest,
            "changes": {
                "added": [],
                "removed": [],
                "modified": [],
            },
        },
        "verification_boundaries": {
            "actual_upstream_compatibility": "NOT_VERIFIED",
            "actual_trained_model_execution": False,
            "actual_explanation_generation": False,
            "clinical_assessment": False,
            "external_readiness_fixture_only": True,
            "real_world_generalization": "NOT_EVALUATED",
        },
    })


@pytest.fixture
def regression():

    return {
        "exit_code": 0,
        "passed": 988,
        "failed": 0,
        "errors": 0,
        "skipped": 0,
        "xfailed": 0,
        "xpassed": 0,
    }


@pytest.fixture
def validator_codes():

    return {
        "execution_mode_manager": 0,
        "integration_gateway": 0,
        "dataset_quality": 0,
    }


@pytest.fixture
def inputs(
    config,
    independence_report,
    regression,
    manifest,
    validator_codes,
):

    return {
        "config": config,
        "independence_report": independence_report,
        "regression_result": regression,
        "current_manifest": manifest,
        "contract_errors": [],
        "validator_exit_codes": validator_codes,
    }


# Configuration tests

def test_valid_requirements(config):

    assert validate_requirements(config) == []


def test_requirement_count(config):

    assert sum(
        len(item["requirements"])
        for item in config["components"].values()
    ) == 30


@pytest.mark.parametrize(
    "component,count",
    list(COMPONENT_COUNTS.items()),
)
def test_component_requirements(
    config,
    component,
    count,
):

    assert len(
        config["components"][component]["requirements"]
    ) == count


@pytest.mark.parametrize(
    "key,value",
    [
        ("requirements_version", "invalid"),
        ("project_id", "invalid"),
        ("component_id", "C3"),
        ("development_strategy", "external_only"),
        ("silent_fallback_allowed", True),
        ("silent_fallback_allowed", 0),
        ("canonical_contracts", {}),
        ("acceptance_gates", []),
        ("phase2_prerequisites", {}),
        ("research_boundaries", {}),
    ],
)
def test_invalid_configuration(config, key, value):

    config[key] = value

    assert validate_requirements(config)


@pytest.mark.parametrize("component", ["C1", "C2", "C3"])
def test_unverified_component_claim(config, component):

    config["components"][component][
        "verification_status"
    ] = "verified"

    assert validate_requirements(config)


def test_missing_requirement(config):

    del config["components"]["C3"][
        "requirements"
    ]["C3-REQ008"]

    assert validate_requirements(config)


def test_empty_requirement(config):

    config["components"]["C1"][
        "requirements"
    ]["C1-REQ001"] = " "

    assert validate_requirements(config)


def test_wrong_dependency_type(config):

    config["components"]["C3"][
        "dependency_type"
    ] = "indirect"

    assert validate_requirements(config)


def test_unknown_config_field(config):

    config["unexpected"] = True

    assert validate_requirements(config)


# Contract inventory tests

def test_existing_contract_inventory():

    assert validate_contract_inventory() == []


def test_missing_contract_inventory(tmp_path):

    assert len(
        validate_contract_inventory(tmp_path)
    ) == 5


def test_contract_version_mismatch(tmp_path):

    directory = tmp_path / "contracts" / "schemas"

    directory.mkdir(parents=True)

    for name, filename in CONTRACT_FILES.items():

        version = EXPECTED_CONTRACTS[name]

        if name == "prediction":

            version = "invalid"

        (directory / filename).write_text(
            json.dumps({
                "properties": {
                    "contract_version": {
                        "const": version
                    }
                }
            }),
            encoding="utf-8",
        )

    errors = validate_contract_inventory(tmp_path)

    assert len(errors) == 1

    assert "prediction" in errors[0]


# Independence report tests

def test_valid_independence_report(
    independence_report,
    manifest,
):

    assert validate_independence_report(
        independence_report,
        manifest,
    ) == []


def test_report_digest_mismatch(
    independence_report,
    manifest,
):

    independence_report["summary"]["passed"] = 17

    assert "Report digest mismatch." in (
        validate_independence_report(
            independence_report,
            manifest,
        )
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("total_scenarios", 17),
        ("passed", 17),
        ("failed", 1),
        ("asset_preservation", False),
        ("assets_before", 0),
        ("assets_after", 2),
    ],
)
def test_invalid_summary(
    independence_report,
    manifest,
    key,
    value,
):

    independence_report["summary"][key] = value

    sign_report(independence_report)

    assert validate_independence_report(
        independence_report,
        manifest,
    )


def test_failed_scenario(
    independence_report,
    manifest,
):

    independence_report["scenarios"][0][
        "status"
    ] = "FAIL"

    sign_report(independence_report)

    assert validate_independence_report(
        independence_report,
        manifest,
    )


def test_duplicate_scenario(
    independence_report,
    manifest,
):

    independence_report["scenarios"][1][
        "scenario_id"
    ] = "IIT001"

    sign_report(independence_report)

    assert validate_independence_report(
        independence_report,
        manifest,
    )


def test_stale_asset_manifest(
    independence_report,
    manifest,
):

    manifest["data/synthetic/test.json"] = "b" * 64

    assert validate_independence_report(
        independence_report,
        manifest,
    )


def test_unsupported_research_claim(
    independence_report,
    manifest,
):

    independence_report["verification_boundaries"][
        "actual_trained_model_execution"
    ] = True

    sign_report(independence_report)

    assert validate_independence_report(
        independence_report,
        manifest,
    )


# Regression result tests

def test_valid_regression(regression):

    assert validate_regression_result(regression) == []


def test_increased_regression_baseline(regression):

    regression["passed"] = 1050

    assert validate_regression_result(regression) == []


@pytest.mark.parametrize(
    "key,value",
    [
        ("exit_code", 1),
        ("passed", 987),
        ("passed", True),
        ("passed", -1),
        ("failed", 1),
        ("errors", 1),
        ("skipped", 1),
        ("xfailed", 1),
        ("xpassed", 1),
    ],
)
def test_invalid_regression(regression, key, value):

    regression[key] = value

    assert validate_regression_result(regression)


def test_missing_regression_metric(regression):

    del regression["passed"]

    assert validate_regression_result(regression)


# Readiness assessment tests

def test_ready_with_limitations(inputs):

    report = assess_phase1_readiness(**inputs)

    assert report["overall_status"] == (
        "READY_WITH_LIMITATIONS"
    )

    assert report[
        "phase1_technical_foundation_complete"
    ] is True

    assert report[
        "phase2_independent_development_ready"
    ] is True


def test_external_integration_remains_unverified(inputs):

    report = assess_phase1_readiness(**inputs)

    assert report[
        "actual_external_integration_ready"
    ] is False

    assert report[
        "clinical_deployment_ready"
    ] is False


def test_failed_regression_blocks_readiness(inputs):

    inputs["regression_result"]["failed"] = 1

    report = assess_phase1_readiness(**inputs)

    assert report["overall_status"] == "NOT_READY"

    assert report[
        "phase2_independent_development_ready"
    ] is False


def test_contract_error_blocks_readiness(inputs):

    inputs["contract_errors"] = [
        "Hypothetical contract error."
    ]

    report = assess_phase1_readiness(**inputs)

    assert report["overall_status"] == "NOT_READY"


@pytest.mark.parametrize(
    "validator",
    [
        "execution_mode_manager",
        "integration_gateway",
        "dataset_quality",
    ],
)
def test_validator_failure_blocks_readiness(
    inputs,
    validator,
):

    inputs["validator_exit_codes"][validator] = 1

    report = assess_phase1_readiness(**inputs)

    assert report["overall_status"] == "NOT_READY"


def test_missing_validator_blocks_readiness(inputs):

    del inputs["validator_exit_codes"]["dataset_quality"]

    report = assess_phase1_readiness(**inputs)

    assert report["overall_status"] == "NOT_READY"


def test_stale_assets_block_readiness(inputs):

    inputs["current_manifest"][
        "data/synthetic/test.json"
    ] = "b" * 64

    report = assess_phase1_readiness(**inputs)

    assert report["overall_status"] == "NOT_READY"


def test_readiness_preserves_inputs(inputs):

    before = deepcopy(inputs)

    assess_phase1_readiness(**inputs)

    assert inputs == before


def test_readiness_determinism(inputs):

    assert assess_phase1_readiness(
        **inputs
    ) == assess_phase1_readiness(
        **inputs
    )


def test_readiness_report_digest(inputs):

    report = assess_phase1_readiness(**inputs)

    digest = report.pop("report_digest")

    assert digest == stable_digest(report)


# Regression XML parsing tests

def test_regression_xml_parsing(tmp_path):

    path = tmp_path / "regression.xml"

    path.write_text(
        """
        <testsuites>
          <testsuite>
            <testcase name="passed"/>
            <testcase name="failed"><failure/></testcase>
            <testcase name="error"><error/></testcase>
            <testcase name="skipped"><skipped/></testcase>
            <testcase name="xfail">
              <skipped type="pytest.xfail"/>
            </testcase>
          </testsuite>
        </testsuites>
        """,
        encoding="utf-8",
    )

    result = parse_regression_xml(path, 1)

    assert result["passed"] == 1

    assert result["failed"] == 1

    assert result["errors"] == 1

    assert result["skipped"] == 1

    assert result["xfailed"] == 1

    assert result["exit_code"] == 1


# Report generation tests

def test_markdown_report(inputs):

    report = assess_phase1_readiness(**inputs)

    markdown = render_markdown(report)

    assert "READY_WITH_LIMITATIONS" in markdown

    assert "Phase 1 Readiness Report" in markdown

    assert "## Limitations" in markdown


def test_write_reports(inputs, tmp_path):

    report = assess_phase1_readiness(**inputs)

    json_path, markdown_path = write_reports(
        report,
        tmp_path,
    )

    assert json_path.is_file()

    assert markdown_path.is_file()

    assert load_json(json_path) == report


def test_failed_report_contains_errors(inputs):

    inputs["regression_result"]["failed"] = 1

    report = assess_phase1_readiness(**inputs)

    markdown = render_markdown(report)

    assert "NOT_READY" in markdown

    assert "Unexpected regression outcome: failed" in markdown
