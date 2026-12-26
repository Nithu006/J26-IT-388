from __future__ import annotations

import argparse
import sys

from pathlib import Path

import model_registry as registry


REPORT_DIR = (
    registry.ROOT_DIR / "reports/modeling"
)


def assess_registry(
    release_dir,
    expected_registry_digest=None,
):

    release_dir = Path(release_dir)

    verified = registry.verify_registry(
        release_dir,
        expected_registry_digest,
    )

    registry.verify_runtime(verified)

    selected = registry.resolve_selected_model(
        release_dir,
        verified["registry_digest"],
    )

    models = {}

    for model_id, entry in verified["models"].items():

        resolved = registry.resolved_entry(
            release_dir,
            verified,
            model_id,
            entry["model_version"],
        )

        models[model_id] = {
            "model_version": resolved["model_version"],
            "format": resolved["format"],
            "preprocessing_profile": (
                resolved["preprocessing_profile"]
            ),
            "model_digest": resolved["model_digest"],
            "resolution_status": "PASS",
        }

    repeated = registry.verify_registry(
        release_dir,
        verified["registry_digest"],
    )

    registry.require(
        verified == repeated,
        "Registry changed during validation.",
    )

    report = {
        "report_version": "1.0.0",
        "registry_schema_version": (
            verified["registry_schema_version"]
        ),
        "release_version": (
            verified["release_version"]
        ),
        "registry_digest": verified["registry_digest"],
        "dataset_id": "DS11",
        "overall_status": "PASS_WITH_LIMITATIONS",
        "registered_model_count": len(models),
        "registered_file_count": len(
            verified["files"]
        ),
        "registered_file_bytes": sum(
            record["size_bytes"]
            for record in verified["files"].values()
        ),
        "registry_integrity": "PASS",
        "artifact_integrity": "PASS",
        "provenance_linkage": "PASS",
        "runtime_compatibility": "PASS",
        "explicit_model_resolution": "PASS",
        "registry_preservation": "PASS",
        "offline_resolution": "PASS",
        "models": models,
        "selected_model_id": selected["model_id"],
        "selected_model_version": selected["model_version"],
        "selection_status": "PROVISIONAL",
        "verification_boundaries": {
            "data_origin": "synthetic",
            "automatic_model_fallback": False,
            "new_model_training_performed": False,
            "prediction_execution_performed": False,
            "test_predictive_evaluation_performed": False,
            "clinical_assessment": False,
            "model_deserialization_performed": False,
            "external_authenticity_verified": False,
        },
    }

    report["report_digest"] = registry.canonical_digest(
        report
    )

    return report


def render_markdown(report):

    lines = [
        "# C4 Reference Model Registry Validation",
        "",
        f"- Release: {report['release_version']}",
        f"- Dataset: {report['dataset_id']}",
        f"- Status: {report['overall_status']}",
        (
            "- Registry digest: "
            f"`{report['registry_digest']}`"
        ),
        "",
        "## Validation results",
        "",
        "| Check | Status |",
        "|---|---|",
    ]

    for field in (
        "registry_integrity",
        "artifact_integrity",
        "provenance_linkage",
        "runtime_compatibility",
        "explicit_model_resolution",
        "registry_preservation",
        "offline_resolution",
    ):

        lines.append(
            f"| {field} | {report[field]} |"
        )

    lines.extend([
        "",
        "## Model inventory",
        "",
        "| Model | Version | Format | Profile | Resolution |",
        "|---|---|---|---|---|",
    ])

    for model_id, entry in report["models"].items():

        lines.append(
            f"| {model_id} | "
            f"{entry['model_version']} | "
            f"{entry['format']} | "
            f"{entry['preprocessing_profile']} | "
            f"{entry['resolution_status']} |"
        )

    lines.extend([
        "",
        "## Artifact inventory",
        "",
        (
            "- Registered models: "
            f"{report['registered_model_count']}"
        ),
        (
            "- Registered files: "
            f"{report['registered_file_count']}"
        ),
        (
            "- Registered file bytes: "
            f"{report['registered_file_bytes']}"
        ),
        "",
        "## Provisional selection",
        "",
        (
            "- Model: "
            f"{report['selected_model_id']}"
        ),
        (
            "- Model version: "
            f"{report['selected_model_version']}"
        ),
        "- Selection status: PROVISIONAL",
        "",
        "## Research and security boundaries",
        "",
        "- Synthetic reference models only.",
        "- Automatic model fallback disabled.",
        "- No model training or prediction execution.",
        "- No test predictive evaluation.",
        "- No clinical assessment.",
        "- No model deserialization during registry validation.",
        "- Integrity hashes do not establish external authenticity.",
        "- Joblib files must originate from a trusted local source.",
        "",
        "## Report integrity",
        "",
        f"- Report digest: `{report['report_digest']}`",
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
        output_dir / "reference_registry_report.json"
    )

    markdown_path = (
        output_dir / "reference_registry_report.md"
    )

    registry.write_json(json_path, report)

    markdown_path.write_text(
        render_markdown(report),
        encoding="utf-8",
    )

    return json_path, markdown_path


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--expected-digest",
        default=None,
        help="Optional separately trusted registry digest.",
    )

    args = parser.parse_args()

    print("=" * 65)
    print("C4 - REFERENCE MODEL REGISTRY VALIDATION")
    print("=" * 65)

    try:

        config = registry.load_config()

        release_dir = (
            registry.REGISTRY_ROOT
            / f"v{config['release_version']}"
        )

        report = assess_registry(
            release_dir,
            args.expected_digest,
        )

        json_path, markdown_path = write_reports(report)

        print("Registry integrity: PASSED")
        print("Artifact integrity: PASSED")
        print("Provenance linkage: PASSED")
        print("Runtime compatibility: PASSED")
        print("Explicit model resolution: PASSED")
        print("Offline artifact resolution: PASSED")
        print("Registry preservation: PASSED")

        print(
            "\nRegistered models:",
            report["registered_model_count"],
        )

        print(
            "Registered files:",
            report["registered_file_count"],
        )

        print(
            "Registered file bytes:",
            report["registered_file_bytes"],
        )

        print(
            "Selected reference model:",
            report["selected_model_id"],
        )

        print(
            "Registry digest:",
            report["registry_digest"],
        )

        print("Automatic fallback: disabled")
        print("Model deserialization: false")
        print("Test predictive evaluation: false")
        print("Clinical assessment: false")
        print("Overall status: PASS_WITH_LIMITATIONS")

        print("\nJSON report:", json_path)
        print("Markdown report:", markdown_path)

        return 0

    except Exception as error:

        print(
            f"VALIDATION FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())