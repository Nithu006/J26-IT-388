
from __future__ import annotations

import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

from pathlib import Path

from phase1_readiness import (
    ROOT_DIR,
    CONFIG_PATH,
    INDEPENDENCE_REPORT_PATH,
    load_json,
    validate_contract_inventory,
    assess_phase1_readiness,
    write_reports,
)

from integration_independence import (
    snapshot_dataset_assets,
    stable_digest,
)


def run_command(arguments):

    result = subprocess.run(
        [sys.executable, *arguments],
        cwd=ROOT_DIR,
        check=False,
    )

    return result.returncode


def parse_regression_xml(path, exit_code):

    root = ET.parse(path).getroot()

    result = {
        "exit_code": exit_code,
        "passed": 0,
        "failed": 0,
        "errors": 0,
        "skipped": 0,
        "xfailed": 0,
        "xpassed": 0,
    }

    cases = list(root.iter("testcase"))

    for case in cases:

        if case.find("error") is not None:

            result["errors"] += 1

        elif case.find("failure") is not None:

            result["failed"] += 1

        elif case.find("skipped") is not None:

            skipped = case.find("skipped")

            if skipped.get("type") == "pytest.xfail":

                result["xfailed"] += 1

            else:

                result["skipped"] += 1

        else:

            result["passed"] += 1

    # JUnit XML may represent non-strict XPASS as
    # a passing test. The runner therefore enables
    # strict xfail handling during pytest execution.

    return result


def run_regression():

    with tempfile.TemporaryDirectory() as directory:

        xml_path = Path(directory) / "regression.xml"

        exit_code = run_command([
            "-m",
            "pytest",
            "tests/dataset",
            "tests/architecture",
            "-q",
            "-o",
            "xfail_strict=true",
            f"--junitxml={xml_path}",
        ])

        if not xml_path.is_file():

            return {
                "exit_code": exit_code or 1,
                "passed": 0,
                "failed": 0,
                "errors": 1,
                "skipped": 0,
                "xfailed": 0,
                "xpassed": 0,
            }

        return parse_regression_xml(
            xml_path,
            exit_code,
        )


def main():

    print("=" * 65, flush=True)

    print(
        "C4 - PHASE 1 READINESS VALIDATION",
        flush=True,
    )

    print("=" * 65, flush=True)

    try:

        config = load_json(CONFIG_PATH)

        initial_manifest = snapshot_dataset_assets()

        independence_exit = run_command([
            "scripts/architecture/"
            "validate_integration_independence.py"
        ])

        if independence_exit != 0:

            print(
                "Independence validation failed.",
                flush=True,
            )

            return 1

        independence_report = load_json(
            INDEPENDENCE_REPORT_PATH
        )

        validator_paths = {
            "execution_mode_manager": (
                "scripts/architecture/"
                "validate_execution_mode_manager.py"
            ),
            "integration_gateway": (
                "scripts/architecture/"
                "validate_integration_gateway.py"
            ),
            "dataset_quality": (
                "scripts/dataset/"
                "validate_dataset_quality.py"
            ),
        }

        validator_exit_codes = {
            name: run_command([path])
            for name, path in validator_paths.items()
        }

        regression = run_regression()

        current_manifest = snapshot_dataset_assets()

        contract_errors = validate_contract_inventory()

        if initial_manifest != current_manifest:

            contract_errors.append(
                "Monitored assets changed during readiness validation."
            )

        report = assess_phase1_readiness(
            config=config,
            independence_report=independence_report,
            regression_result=regression,
            current_manifest=current_manifest,
            contract_errors=contract_errors,
            validator_exit_codes=validator_exit_codes,
        )

        json_path, markdown_path = write_reports(report)

        print("\n" + "=" * 65)

        print("PHASE 1 READINESS SUMMARY")

        print("=" * 65)

        for check in report["checks"]:

            print(
                f"[{check['status']}] {check['check']}"
            )

            for error in check["errors"]:

                print(f"    {error}")

        print(
            "\nIntegration requirements:",
            report["requirements_count"],
        )

        print(
            "Regression tests passed:",
            regression["passed"],
        )

        print(
            "Monitored assets:",
            report["monitored_assets"],
        )

        print(
            "Phase 1 technical foundation complete:",
            report["phase1_technical_foundation_complete"],
        )

        print(
            "Phase 2 independent development ready:",
            report["phase2_independent_development_ready"],
        )

        print(
            "Actual external integration ready: false"
        )

        print(
            "Clinical deployment ready: false"
        )

        print(
            "Overall status:",
            report["overall_status"],
        )

        print("\nJSON report:", json_path)

        print("Markdown report:", markdown_path)

        return (
            0
            if report["phase2_independent_development_ready"]
            else 1
        )

    except Exception as error:

        print(
            f"READINESS VALIDATION FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())
