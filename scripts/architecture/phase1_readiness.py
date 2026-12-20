
from __future__ import annotations

import json

from copy import deepcopy
from pathlib import Path

from integration_independence import (
    stable_digest,
    snapshot_dataset_assets,
)


ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    ROOT_DIR / "configs" / "architecture"
    / "minimum_integration_requirements.json"
)

INDEPENDENCE_REPORT_PATH = (
    ROOT_DIR / "reports" / "architecture"
    / "integration_independence_report.json"
)

REPORT_DIR = ROOT_DIR / "reports" / "architecture"

INTERFACE_VERSION = "phase1-readiness-v1.0.0"

REQUIREMENTS_VERSION = "minimum-integration-v1.0.0"

COMPONENT_COUNTS = {
    "C1": 8,
    "C2": 8,
    "C3": 14,
}

CONTRACT_FILES = {
    "observation": "observation.schema.json",
    "feature_set": "feature.schema.json",
    "prediction": "prediction.schema.json",
    "model_capability": "model_capability.schema.json",
    "explanation": "explanation.schema.json",
}

EXPECTED_CONTRACTS = {
    "observation": "observation-v1.0.0",
    "feature_set": "feature-v1.0.0",
    "prediction": "prediction-v1.0.0",
    "model_capability": "model-capability-v1.0.0",
    "explanation": "explanation-v1.0.0",
}

EXPECTED_GATES = [
    "data_contract_acceptance",
    "feature_alignment",
    "prediction_reproducibility",
    "explainability_compatibility",
    "research_evaluation",
]

EXPECTED_PREREQUISITES = {
    "minimum_regression_baseline": 988,
    "expected_independence_scenarios": 18,
    "require_asset_preservation": True,
    "require_zero_scenario_failures": True,
    "require_zero_regression_failures": True,
    "require_verified_external_dependencies": False,
}

EXPECTED_BOUNDARIES = {
    "actual_upstream_compatibility": "NOT_VERIFIED",
    "actual_trained_model_execution": False,
    "actual_explanation_generation": False,
    "clinical_assessment": False,
    "synthetic_data_is_clinical_ground_truth": False,
}


def load_json(path):

    with Path(path).open(
        "r",
        encoding="utf-8-sig",
    ) as handle:

        return json.load(handle)


def exact_equal(first, second):

    # Canonical JSON comparison distinguishes
    # boolean values from integer values.

    return stable_digest(first) == stable_digest(second)


def validate_requirements(config):

    errors = []

    if not isinstance(config, dict):

        return ["Requirements must be an object."]

    expected_fields = {
        "requirements_version",
        "project_id",
        "component_id",
        "development_strategy",
        "silent_fallback_allowed",
        "components",
        "canonical_contracts",
        "acceptance_gates",
        "phase2_prerequisites",
        "research_boundaries",
    }

    if set(config) != expected_fields:

        errors.append("Unexpected configuration fields.")

    expected_values = {
        "requirements_version": REQUIREMENTS_VERSION,
        "project_id": "J26-IT-388",
        "component_id": "C4",
        "development_strategy": "standalone_first",
        "silent_fallback_allowed": False,
        "canonical_contracts": EXPECTED_CONTRACTS,
        "acceptance_gates": EXPECTED_GATES,
        "phase2_prerequisites": EXPECTED_PREREQUISITES,
        "research_boundaries": EXPECTED_BOUNDARIES,
    }

    for key, expected in expected_values.items():

        if not exact_equal(config.get(key), expected):

            errors.append(f"Invalid configuration: {key}")

    components = config.get("components")

    if not isinstance(components, dict):

        errors.append("Components must be an object.")

        return errors

    if set(components) != set(COMPONENT_COUNTS):

        errors.append("Unexpected component identifiers.")

    for component, count in COMPONENT_COUNTS.items():

        item = components.get(component)

        if not isinstance(item, dict):

            errors.append(f"Invalid component: {component}")

            continue

        if set(item) != {
            "dependency_type",
            "verification_status",
            "requirements",
        }:

            errors.append(
                f"Unexpected component fields: {component}"
            )

        expected_type = (
            "direct" if component == "C3"
            else "indirect"
        )

        if item.get("dependency_type") != expected_type:

            errors.append(
                f"Incorrect dependency type: {component}"
            )

        if item.get("verification_status") != "unverified":

            errors.append(
                f"Unsupported verification claim: {component}"
            )

        requirements = item.get("requirements")

        if not isinstance(requirements, dict):

            errors.append(
                f"Invalid requirements: {component}"
            )

            continue

        expected_ids = {
            f"{component}-REQ{index:03d}"
            for index in range(1, count + 1)
        }

        if set(requirements) != expected_ids:

            errors.append(
                f"Incorrect requirement identifiers: {component}"
            )

        for identifier, description in requirements.items():

            if (
                not isinstance(description, str)
                or not description.strip()
            ):

                errors.append(
                    f"Empty requirement: {identifier}"
                )

    return errors


def validate_contract_inventory(root=ROOT_DIR):

    errors = []

    root = Path(root)

    for name, filename in CONTRACT_FILES.items():

        path = root / "contracts" / "schemas" / filename

        if not path.is_file():

            errors.append(f"Missing contract: {name}")

            continue

        try:

            schema = load_json(path)

            version = schema["properties"][
                "contract_version"
            ]["const"]

            if version != EXPECTED_CONTRACTS[name]:

                errors.append(
                    f"Contract version mismatch: {name}"
                )

        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
        ) as error:

            errors.append(
                f"Invalid contract {name}: {error}"
            )

    return errors


def validate_independence_report(
    report,
    current_manifest,
):

    errors = []

    if not isinstance(report, dict):

        return ["Independence report must be an object."]

    content = deepcopy(report)

    digest = content.pop("report_digest", None)

    try:

        if digest != stable_digest(content):

            errors.append("Report digest mismatch.")

    except (TypeError, ValueError):

        errors.append("Report is not valid JSON data.")

        return errors

    expected_values = {
        "report_version": "1.0.0",
        "interface_version": "integration-independence-v1.0.0",
        "project_id": "J26-IT-388",
        "component_id": "C4",
        "phase": "1.2",
        "step": 12,
        "overall_status": "PASS_WITH_LIMITATIONS",
        "previous_regression_baseline": 905,
    }

    for key, expected in expected_values.items():

        if not exact_equal(report.get(key), expected):

            errors.append(
                f"Invalid independence report field: {key}"
            )

    summary = report.get("summary")

    if not isinstance(summary, dict):

        return errors + ["Missing report summary."]

    expected_summary = {
        "total_scenarios": 18,
        "passed": 18,
        "failed": 0,
        "asset_preservation": True,
        "assets_before": len(current_manifest),
        "assets_after": len(current_manifest),
    }

    for key, expected in expected_summary.items():

        if not exact_equal(summary.get(key), expected):

            errors.append(
                f"Invalid independence summary: {key}"
            )

    scenarios = report.get("scenarios")

    if not isinstance(scenarios, list):

        return errors + ["Missing scenario results."]

    expected_ids = [
        f"IIT{index:03d}"
        for index in range(1, 19)
    ]

    actual_ids = []

    for item in scenarios:

        if not isinstance(item, dict):

            errors.append("Invalid scenario result.")

            continue

        actual_ids.append(item.get("scenario_id"))

        if (
            item.get("status") != "PASS"
            or item.get("error") is not None
        ):

            errors.append(
                f"Scenario not passed: {item.get('scenario_id')}"
            )

    if actual_ids != expected_ids:

        errors.append("Incorrect scenario inventory.")

    integrity = report.get("asset_integrity")

    if not isinstance(integrity, dict):

        return errors + ["Missing asset integrity evidence."]

    expected_digest = stable_digest(current_manifest)

    if integrity.get("before_digest") != expected_digest:

        errors.append("Before-manifest digest mismatch.")

    if integrity.get("after_digest") != expected_digest:

        errors.append("Current assets differ from report.")

    if integrity.get("changes") != {
        "added": [],
        "removed": [],
        "modified": [],
    }:

        errors.append("Asset changes detected.")

    boundaries = report.get("verification_boundaries")

    expected_boundaries = {
        "actual_upstream_compatibility": "NOT_VERIFIED",
        "actual_trained_model_execution": False,
        "actual_explanation_generation": False,
        "clinical_assessment": False,
        "external_readiness_fixture_only": True,
        "real_world_generalization": "NOT_EVALUATED",
    }

    if not exact_equal(boundaries, expected_boundaries):

        errors.append("Invalid research verification boundaries.")

    return errors


def validate_regression_result(result):

    errors = []

    if not isinstance(result, dict):

        return ["Regression result must be an object."]

    expected_fields = {
        "exit_code",
        "passed",
        "failed",
        "errors",
        "skipped",
        "xfailed",
        "xpassed",
    }

    if set(result) != expected_fields:

        errors.append("Unexpected regression result fields.")

    for key in expected_fields:

        value = result.get(key)

        if type(value) is not int or value < 0:

            errors.append(
                f"Invalid regression metric: {key}"
            )

    if errors:

        return errors

    if result["exit_code"] != 0:

        errors.append("Regression execution failed.")

    if result["passed"] < 988:

        errors.append("Regression baseline not retained.")

    for key in (
        "failed",
        "errors",
        "skipped",
        "xfailed",
        "xpassed",
    ):

        if result[key] != 0:

            errors.append(
                f"Unexpected regression outcome: {key}"
            )

    return errors


def assess_phase1_readiness(
    config,
    independence_report,
    regression_result,
    current_manifest,
    contract_errors,
    validator_exit_codes,
):

    checks = {
        "integration_requirements": validate_requirements(
            config
        ),
        "canonical_contract_inventory": list(
            contract_errors
        ),
        "independence_report": validate_independence_report(
            independence_report,
            current_manifest,
        ),
        "regression_suite": validate_regression_result(
            regression_result
        ),
        "existing_validators": [],
    }

    expected_validators = {
        "execution_mode_manager",
        "integration_gateway",
        "dataset_quality",
    }

    if (
        not isinstance(validator_exit_codes, dict)
        or set(validator_exit_codes) != expected_validators
    ):

        checks["existing_validators"].append(
            "Incorrect validator inventory."
        )

    else:

        for name, code in validator_exit_codes.items():

            if type(code) is not int or code != 0:

                checks["existing_validators"].append(
                    f"Validator failed: {name}"
                )

    ready = not any(checks.values())

    report = {
        "interface_version": INTERFACE_VERSION,
        "project_id": "J26-IT-388",
        "component_id": "C4",
        "phase": "1.2",
        "step": 13,
        "overall_status": (
            "READY_WITH_LIMITATIONS"
            if ready else "NOT_READY"
        ),
        "phase1_technical_foundation_complete": ready,
        "phase2_independent_development_ready": ready,
        "actual_external_integration_ready": False,
        "clinical_deployment_ready": False,
        "requirements_count": sum(
            COMPONENT_COUNTS.values()
        ),
        "requirements_by_component": deepcopy(
            COMPONENT_COUNTS
        ),
        "checks": [
            {
                "check": name,
                "status": "PASS" if not errors else "FAIL",
                "errors": errors,
            }
            for name, errors in checks.items()
        ],
        "regression": deepcopy(regression_result),
        "validator_exit_codes": deepcopy(
            validator_exit_codes
        ),
        "monitored_assets": len(current_manifest),
        "asset_manifest_digest": stable_digest(
            current_manifest
        ),
        "verification_boundaries": deepcopy(
            EXPECTED_BOUNDARIES
        ),
        "next_phase": (
            "Phase 2 - Independent Reference Model"
        ),
        "limitations": [
            "External component compatibility is unverified.",
            "Regression results establish tested software behavior.",
            "Synthetic data is not clinical ground truth.",
            "Actual model training and explanation evaluation remain pending.",
            "Report digests are not authenticated signatures.",
            "Phase 2 readiness does not imply research or ethics approval."
        ],
    }

    report["report_digest"] = stable_digest(report)

    return report


def render_markdown(report):

    lines = [
        "# Component 4 - Phase 1 Readiness Report",
        "",
        f"Status: {report['overall_status']}",
        "",
        "## Readiness Decisions",
        "",
        "| Decision | Result |",
        "|---|---|",
    ]

    for key in (
        "phase1_technical_foundation_complete",
        "phase2_independent_development_ready",
        "actual_external_integration_ready",
        "clinical_deployment_ready",
    ):

        lines.append(f"| {key} | {report[key]} |")

    lines.extend([
        "",
        "## Validation Gates",
        "",
        "| Gate | Status |",
        "|---|---|",
    ])

    for item in report["checks"]:

        lines.append(
            f"| {item['check']} | {item['status']} |"
        )

    lines.extend([
        "",
        "## Regression Results",
        "",
        "```json",
        json.dumps(report["regression"], indent=2),
        "```",
        "",
        "## Integration Requirements",
        "",
    ])

    for component, count in report[
        "requirements_by_component"
    ].items():

        lines.append(f"- {component}: {count}")

    lines.extend([
        "",
        "## Validation Errors",
        "",
    ])

    for item in report["checks"]:

        for error in item["errors"]:

            lines.append(
                f"- {item['check']}: {error}"
            )

    lines.extend([
        "",
        "## Limitations",
        "",
    ])

    for limitation in report["limitations"]:

        lines.append(f"- {limitation}")

    lines.extend([
        "",
        "## Next Phase",
        "",
        report["next_phase"],
        "",
        "## Report Integrity",
        "",
        f"SHA-256: {report['report_digest']}",
        "",
    ])

    return "\n".join(lines)


def write_reports(report, output_dir=REPORT_DIR):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = (
        output_dir / "phase1_readiness_report.json"
    )

    markdown_path = (
        output_dir / "phase1_readiness_report.md"
    )

    json_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    markdown_path.write_text(
        render_markdown(report),
        encoding="utf-8",
    )

    return json_path, markdown_path
