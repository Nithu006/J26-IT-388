from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from model_registry import (
    verify_registry,
    verify_runtime,
    resolve_selected_model,
)

from reference_inference import (
    EXPECTED_REGISTRY_DIGEST,
    MODEL_SPECS,
    RELEASE_DIR,
)

from validate_reference_inference import (
    snapshot_release,
)


ROOT_DIR = Path(__file__).resolve().parents[2]

CLOSURE_VERSION = "phase2-closure-v1.0.0"

REPORT_ROOT = (
    ROOT_DIR
    / "reports"
    / "modeling"
    / "phase2_closure"
)

MINIMUM_REGRESSION_BASELINE = 1875

MODEL_IDS = tuple(MODEL_SPECS)

EXPECTED_AUDIT_STATUS = {
    f"DQ{index:03}": (
        "PASS"
        if index <= 9
        else "WARNING"
        if index == 10
        else "NOT_EVALUATED"
    )
    for index in range(1, 17)
}

SCENARIO_MAP = {
    "complete": (
        "complete_input",
        12,
        True,
    ),
    "partial": (
        "partial_input",
        9,
        True,
    ),
    "all_missing": (
        "all_missing_input",
        0,
        False,
    ),
}

SOURCE_DIRECTORIES = (
    "scripts/dataset",
    "scripts/architecture",
    "scripts/modeling",
    "tests/dataset",
    "tests/architecture",
    "tests/modeling",
    "configs",
    "contracts",
)

SOURCE_SUFFIXES = {
    ".py",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
}


class ClosureValidationError(ValueError):
    """Phase 2 closure requirements were not satisfied."""


def require(condition, message):

    if not condition:

        raise ClosureValidationError(message)


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def stable_digest(value):

    payload = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(
        payload
    ).hexdigest()


def snapshot_sources(root=ROOT_DIR):

    root = Path(root)

    files = {}

    for directory in SOURCE_DIRECTORIES:

        location = root / directory

        for path in sorted(
            location.rglob("*")
        ):

            if (
                path.is_file()
                and path.suffix in SOURCE_SUFFIXES
                and "__pycache__" not in path.parts
            ):

                relative = path.relative_to(
                    root
                ).as_posix()

                files[relative] = sha256_file(
                    path
                )

    for relative in (
        "requirements.txt",
        "requirements-lock.txt",
    ):

        path = root / relative

        if path.is_file():

            files[relative] = sha256_file(path)

    require(
        bool(files),
        "Source inventory is empty.",
    )

    return files


def run_command(
    name,
    arguments,
    run_dir,
    steps,
):

    log_path = run_dir / f"{name}.log"

    command = [
        sys.executable,
        *map(str, arguments),
    ]

    print(
        f"\n{'=' * 65}\n"
        f"RUNNING: {name}\n"
        f"{'=' * 65}",
        flush=True,
    )

    environment = os.environ.copy()

    environment["PYTHONUTF8"] = "1"

    environment["PYTHONIOENCODING"] = "utf-8"

    with log_path.open(
        "w",
        encoding="utf-8",
    ) as log:

        process = subprocess.Popen(
            command,
            cwd=ROOT_DIR,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        try:

            for line in process.stdout:

                print(
                    line,
                    end="",
                    flush=True,
                )

                log.write(line)

                log.flush()

            return_code = process.wait()

        except BaseException:

            if process.poll() is None:

                process.terminate()

                process.wait()

            raise

        finally:

            process.stdout.close()

    step = {
        "name": name,
        "return_code": return_code,
        "log_file": log_path.name,
        "log_sha256": sha256_file(log_path),
        "status": (
            "PASS"
            if return_code == 0
            else "FAIL"
        ),
    }

    steps.append(step)

    require(
        return_code == 0,
        f"Validation command failed: {name}",
    )

    return log_path


def inspect_regression(path):

    root = ET.parse(path).getroot()

    cases = list(
        root.iter("testcase")
    )

    require(
        bool(cases),
        "JUnit report contains no test cases.",
    )

    failures = sum(
        case.find("failure") is not None
        for case in cases
    )

    errors = sum(
        case.find("error") is not None
        for case in cases
    )

    skipped = sum(
        case.find("skipped") is not None
        for case in cases
    )

    passed = (
        len(cases)
        - failures
        - errors
        - skipped
    )

    module_counts = {}

    for module in (
        "test_reference_inference",
        "test_model_registry",
        "test_reference_prediction_provider",
        "test_phase2_closure",
    ):

        module_counts[module] = sum(
            module in case.get(
                "classname",
                "",
            ).split(".")
            for case in cases
        )

    return {
        "total": len(cases),
        "passed": passed,
        "failed": failures,
        "errors": errors,
        "skipped": skipped,
        "module_counts": module_counts,
    }


def validate_regression(summary):

    require(
        summary["total"]
        >= MINIMUM_REGRESSION_BASELINE,
        "Regression inventory dropped below baseline.",
    )

    require(
        summary["failed"] == 0,
        "Regression failures detected.",
    )

    require(
        summary["errors"] == 0,
        "Regression errors detected.",
    )

    require(
        summary["skipped"] == 0,
        "Unexpected skipped regression tests.",
    )

    require(
        summary["passed"] == summary["total"],
        "Not all collected tests passed.",
    )

    counts = summary["module_counts"]

    require(
        counts["test_reference_inference"] >= 150,
        "Inference test inventory decreased.",
    )

    require(
        counts["test_model_registry"] >= 49,
        "Registry test inventory decreased.",
    )

    require(
        counts["test_reference_prediction_provider"] > 0,
        "Provider integration tests are missing.",
    )

    require(
        counts["test_phase2_closure"] > 0,
        "Closure validation tests are missing.",
    )


def inspect_dataset_audit(text):

    matches = re.findall(
        r"^\[(PASS|FAIL|WARNING|NOT_EVALUATED)\]"
        r"\s+(DQ\d{3})\s+-\s+(.+)$",
        text,
        flags=re.MULTILINE,
    )

    require(
        bool(matches),
        "Dataset audit results are missing.",
    )

    checks = {}

    for status, check_id, description in matches:

        require(
            check_id not in checks,
            f"Duplicate dataset audit check: {check_id}",
        )

        checks[check_id] = {
            "status": status,
            "description": description.strip(),
        }

    counts = Counter(
        check["status"]
        for check in checks.values()
    )

    return {
        "total_checks": len(checks),
        "passed": counts["PASS"],
        "failed": counts["FAIL"],
        "warnings": counts["WARNING"],
        "not_evaluated": counts["NOT_EVALUATED"],
        "checks": checks,
        "overall_status_confirmed": (
            "Overall status: PASS_WITH_LIMITATIONS"
            in text
        ),
    }


def validate_dataset_audit(summary):

    require(
        summary["total_checks"] == 16,
        "Unexpected dataset audit inventory.",
    )

    require(
        summary["failed"] == 0,
        "Dataset quality audit failed.",
    )

    actual_status = {
        check_id: check["status"]
        for check_id, check
        in summary["checks"].items()
    }

    require(
        actual_status == EXPECTED_AUDIT_STATUS,
        "Dataset audit status differs from "
        "the established research baseline. "
        "Review the changed checks before closure.",
    )

    require(
        summary["overall_status_confirmed"],
        "Dataset audit overall status unavailable.",
    )


def check_case_pair(
    numerical,
    canonical,
    available_count,
    trained_executed,
):

    expected_status = (
        "generated"
        if trained_executed
        else "insufficient_input"
    )

    require(
        numerical["prediction_status"] == expected_status
        and canonical["prediction_status"] == expected_status,
        "Prediction status mismatch.",
    )

    require(
        numerical["trained_model_executed"]
        is trained_executed
        and canonical["trained_model_executed"]
        is trained_executed,
        "Trained-model execution mismatch.",
    )

    mask = numerical["availability_mask"]

    require(
        len(mask) == 12
        and all(
            type(value) is int
            and value in (0, 1)
            for value in mask
        )
        and sum(mask) == available_count,
        "Numerical availability mask mismatch.",
    )

    require(
        canonical["available_feature_count"]
        == available_count
        and canonical["missing_feature_count"]
        == 12 - available_count,
        "Canonical feature availability mismatch.",
    )

    first = numerical["probability"]

    second = canonical["probability"]

    if trained_executed:

        require(
            type(first) in (int, float)
            and type(second) in (int, float)
            and math.isfinite(first)
            and math.isfinite(second)
            and 0 <= first <= 1
            and 0 <= second <= 1,
            "Invalid probability.",
        )

        require(
            math.isclose(
                first,
                second,
                rel_tol=1e-10,
                abs_tol=1e-12,
            ),
            "Numerical and canonical probabilities differ.",
        )

    else:

        require(
            first is None
            and second is None,
            "All-missing input contains a probability.",
        )

    require(
        canonical["fallback_used"] is False,
        "Unexpected model fallback.",
    )

    require(
        canonical["explanation_methods_declared"] == 0,
        "Unexpected explanation capability declaration.",
    )

    require(
        canonical["status"] == "PASS",
        "Canonical case validation failed.",
    )


def validate_reference_evidence(
    inference,
    provider,
):

    for report in (inference, provider):

        require(
            report["registry_digest"]
            == EXPECTED_REGISTRY_DIGEST,
            "Report registry digest mismatch.",
        )

        require(
            report["overall_status"]
            == "PASS_WITH_LIMITATIONS",
            "Reference validation did not pass.",
        )

        for field in (
            "automatic_fallback",
            "model_training_performed",
            "test_predictive_evaluation",
            "actual_explanation_generation",
            "is_clinical_assessment",
        ):

            require(
                report[field] is False,
                f"Unexpected report boundary: {field}",
            )

        require(
            report["registry_preservation"] is True,
            "Registry preservation not established.",
        )

    require(
        inference["selected_model_id"]
        == "c4-reference-logistic"
        and inference["selected_model_status"]
        == "PROVISIONAL",
        "Provisional model selection changed.",
    )

    require(
        inference["registered_model_count"] == 4,
        "Unexpected numerical model inventory.",
    )

    require(
        provider["registered_provider_count"] == 5
        and provider["reference_provider_count"] == 4
        and provider["mock_provider_count"] == 1,
        "Unexpected canonical provider inventory.",
    )

    require(
        provider["reference_cases_validated"] == 12
        and provider["canonical_trained_model_executions"] == 8
        and provider["insufficient_input_results"] == 4,
        "Canonical execution inventory mismatch.",
    )

    for field in (
        "canonical_validation",
        "numerical_equivalence",
        "receipt_linkage",
        "dependency_state_preservation",
        "mock_provider_preservation",
    ):

        require(
            provider[field] is True,
            f"Provider validation failed: {field}",
        )

    require(
        provider["default_execution_mode"]
        == "standalone",
        "Standalone architecture was not preserved.",
    )

    require(
        provider["automatic_retry"] is False
        and provider[
            "actual_upstream_readiness_verified"
        ] is False,
        "Unexpected provider execution claim.",
    )

    numerical_models = {
        item["model_id"]: item
        for item in inference["models"]
    }

    canonical_models = {
        item["model_id"]: item
        for item in provider["models"]
    }

    require(
        len(inference["models"]) == 4
        and len(provider["models"]) == 4
        and set(numerical_models) == set(MODEL_IDS)
        and set(canonical_models) == set(MODEL_IDS),
        "Reference model identities do not match.",
    )

    verified_cases = 0

    for model_id in MODEL_IDS:

        numerical = numerical_models[model_id]

        canonical = canonical_models[model_id]

        require(
            numerical["status"] == "PASS"
            and canonical["status"] == "PASS",
            "Model validation failed.",
        )

        require(
            canonical["provider_id"]
            == f"{model_id}-provider",
            "Unexpected model provider identity.",
        )

        require(
            canonical["provider_requests"] == 3
            and canonical["trained_model_executions"] == 2,
            "Unexpected provider execution accounting.",
        )

        cases = {
            item["condition"]: item
            for item in canonical["cases"]
        }

        require(
            len(canonical["cases"]) == 3
            and set(cases) == set(SCENARIO_MAP),
            "Unexpected canonical scenario inventory.",
        )

        for condition, specification in SCENARIO_MAP.items():

            key, available, executed = specification

            numerical_case = numerical[key]

            canonical_case = cases[condition]

            require(
                numerical_case["model_id"] == model_id
                and canonical_case["model_id"] == model_id,
                "Inference model identity mismatch.",
            )

            check_case_pair(
                numerical_case,
                canonical_case,
                available,
                executed,
            )

            verified_cases += 1

    return {
        "registered_models": len(MODEL_IDS),
        "canonical_providers": 5,
        "compared_reference_cases": verified_cases,
        "canonical_trained_model_executions": 8,
        "insufficient_input_results": 4,
        "cross_report_consistency": True,
    }


def write_reports(report, run_dir):

    json_path = (
        run_dir / "phase2_closure_report.json"
    )

    json_path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# C4 Phase 2 Closure Report",
        "",
        f"- Run ID: {report['run_id']}",
        f"- Version: {CLOSURE_VERSION}",
        f"- Status: {report['overall_status']}",
        "",
        "## Validation commands",
        "",
        "| Validation | Status |",
        "|---|---|",
    ]

    for step in report["steps"]:

        lines.append(
            f"| {step['name']} | {step['status']} |"
        )

    if report["overall_status"] == "PASS_WITH_LIMITATIONS":

        regression = report["regression"]

        audit = report["dataset_audit"]

        lines.extend([
            "",
            "## Regression results",
            "",
            f"- Total tests: {regression['total']}",
            f"- Passed: {regression['passed']}",
            f"- Failed: {regression['failed']}",
            f"- Errors: {regression['errors']}",
            f"- Skipped: {regression['skipped']}",
            "",
            "## Dataset quality audit",
            "",
            f"- Total checks: {audit['total_checks']}",
            f"- Passed: {audit['passed']}",
            f"- Failed: {audit['failed']}",
            f"- Warnings: {audit['warnings']}",
            f"- Not evaluated: {audit['not_evaluated']}",
            "",
            "## Reference modeling",
            "",
            "- Registered models: 4",
            "- Canonical providers: 5",
            "- Cross-validated reference cases: 12",
            "- Canonical trained-model executions: 8",
            "- Insufficient-input results: 4",
            "- Selected model: c4-reference-logistic",
            "- Selection status: PROVISIONAL",
            "- Registry preservation: PASS",
            "- Source preservation: PASS",
            f"- Registry digest: `{report['registry_digest']}`",
            f"- Source digest: `{report['source_digest']}`",
            "",
            "## Research limitations",
            "",
            "- Synthetic research data only.",
            "- No clinical validation or assessment.",
            "- No held-out predictive test evaluation.",
            "- No actual upstream compatibility claim.",
            "- No runtime explanation verification.",
            "- No real-world generalization claim.",
            "",
            "## Next phase",
            "",
            "Phase 3: synthetic explainability research.",
            "",
            "Phase 2 is closed with documented limitations.",
        ])

    else:

        lines.extend([
            "",
            "## Closure blocker",
            "",
            f"- {report.get('failure_reason', 'Unknown error')}",
            "",
            "Phase 2 closure has not been established.",
        ])

    lines.extend([
        "",
        "## Evidence integrity",
        "",
        "| File | SHA-256 |",
        "|---|---|",
    ])

    for name, digest in report.get(
        "evidence_files",
        {},
    ).items():

        lines.append(
            f"| {name} | `{digest}` |"
        )

    markdown_path = (
        run_dir / "phase2_closure_report.md"
    )

    markdown_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main():

    run_id = (
        datetime.now(timezone.utc)
        .strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid4().hex[:8]
    )

    run_dir = REPORT_ROOT / run_id

    run_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    report = {
        "run_id": run_id,
        "closure_version": CLOSURE_VERSION,
        "overall_status": "FAIL",
        "phase2_closed": False,
        "steps": [],
    }

    try:

        print("=" * 65)
        print("C4 - PHASE 2 CLOSURE VALIDATION")
        print("=" * 65)

        registry = verify_registry(
            RELEASE_DIR,
            expected_registry_digest=(
                EXPECTED_REGISTRY_DIGEST
            ),
        )

        verify_runtime(registry)

        selected = resolve_selected_model(
            RELEASE_DIR,
            expected_registry_digest=(
                EXPECTED_REGISTRY_DIGEST
            ),
        )

        require(
            selected["model_id"]
            == "c4-reference-logistic",
            "Selected registry model changed.",
        )

        registry_before = snapshot_release()

        sources_before = snapshot_sources()

        report["registry_digest"] = (
            EXPECTED_REGISTRY_DIGEST
        )

        report["source_file_count"] = len(
            sources_before
        )

        report["source_digest"] = stable_digest(
            sources_before
        )

        print("Registry integrity: PASS")
        print("Runtime compatibility: PASS")
        print("Initial source inventory: PASS")

        run_command(
            "reference_inference",
            [
                "scripts/modeling/"
                "validate_reference_inference.py"
            ],
            run_dir,
            report["steps"],
        )

        run_command(
            "reference_provider",
            [
                "scripts/architecture/"
                "validate_reference_prediction_provider.py"
            ],
            run_dir,
            report["steps"],
        )

        inference_path = (
            run_dir
            / "reference_inference_report.json"
        )

        provider_path = (
            run_dir
            / "reference_prediction_provider_report.json"
        )

        shutil.copyfile(
            ROOT_DIR
            / "reports/modeling/"
            "reference_inference_report.json",
            inference_path,
        )

        shutil.copyfile(
            ROOT_DIR
            / "reports/architecture/"
            "reference_prediction_provider_report.json",
            provider_path,
        )

        report["reference_evidence"] = (
            validate_reference_evidence(
                read_json(inference_path),
                read_json(provider_path),
            )
        )

        print(
            "\nCross-report probability "
            "consistency: PASS"
        )

        regression_path = (
            run_dir / "regression.xml"
        )

        run_command(
            "regression",
            [
                "-m",
                "pytest",
                "tests/dataset",
                "tests/architecture",
                "tests/modeling",
                "-q",
                f"--junitxml={regression_path}",
            ],
            run_dir,
            report["steps"],
        )

        report["regression"] = inspect_regression(
            regression_path
        )

        validate_regression(
            report["regression"]
        )

        dataset_log = run_command(
            "dataset_quality",
            [
                "scripts/dataset/"
                "validate_dataset_quality.py"
            ],
            run_dir,
            report["steps"],
        )

        report["dataset_audit"] = (
            inspect_dataset_audit(
                dataset_log.read_text(
                    encoding="utf-8"
                )
            )
        )

        validate_dataset_audit(
            report["dataset_audit"]
        )

        verify_registry(
            RELEASE_DIR,
            expected_registry_digest=(
                EXPECTED_REGISTRY_DIGEST
            ),
        )

        require(
            snapshot_release() == registry_before,
            "Registry artifacts changed during validation.",
        )

        require(
            snapshot_sources() == sources_before,
            "Source files changed during validation.",
        )

        report.update({
            "model_registry_verified": True,
            "runtime_compatibility_verified": True,

            "registry_preservation": True,
            "source_preservation": True,

            "selected_model_id":
                selected["model_id"],

            "selection_status": "PROVISIONAL",
            "data_origin": "synthetic",

            "model_training_performed": False,
            "test_predictive_evaluation": False,
            "actual_upstream_readiness_verified": False,
            "actual_explanation_generation": False,
            "is_clinical_assessment": False,

            "phase2_closed": True,
            "overall_status": "PASS_WITH_LIMITATIONS",
        })

    except Exception as error:

        report["failure_reason"] = (
            f"{type(error).__name__}: {error}"
        )

        print(
            "\nCLOSURE FAILED:",
            report["failure_reason"],
        )

    report["evidence_files"] = {
        path.name: sha256_file(path)
        for path in sorted(run_dir.iterdir())
        if path.is_file()
    }

    write_reports(
        report,
        run_dir,
    )

    print("\n" + "=" * 65)

    print("PHASE 2 CLOSURE SUMMARY")

    print("=" * 65)

    if report["phase2_closed"]:

        print(
            "Regression tests passed:",
            report["regression"]["passed"],
        )

        print("Registered models: 4")
        print("Canonical providers: 5")
        print("Cross-report reference cases: 12")
        print("Registry preservation: PASS")
        print("Source preservation: PASS")
        print("Selected model: c4-reference-logistic")
        print("Selection status: PROVISIONAL")
        print("Held-out predictive evaluation: false")
        print("Actual explanation generation: false")
        print("Clinical assessment: false")
        print("Phase 2 closure: COMPLETE")

    else:

        print("Phase 2 closure: NOT COMPLETE")

    print(
        "Overall status:",
        report["overall_status"],
    )

    print("\nEvidence directory:", run_dir)

    return (
        0
        if report["phase2_closed"]
        else 1
    )


if __name__ == "__main__":

    sys.exit(main())