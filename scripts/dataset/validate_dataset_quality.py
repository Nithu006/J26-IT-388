
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
SCHEMA_DIR = DATA_DIR / "schemas"

REPORT_DIR = ROOT_DIR / "reports" / "dataset"

AUDIT_VERSION = "1.0.1"

DATASET_FILES = {
    "DS01": "participants.csv",
    "DS01-B": "observations.csv",
    "DS02": "multilingual_text.jsonl",
    "DS03": "screenshot_metadata.jsonl",
    "DS04": "behavioral_features.jsonl",
    "DS05": "multimodal_fusion.jsonl",
    "DS06": "longitudinal_predictions.jsonl",
    "DS07": "explainability_references.jsonl",
    "DS08": "explanation_evaluations.jsonl",
    "DS09": "decision_support_evaluations.jsonl",
    "DS10-P": "expanded/participants.jsonl",
    "DS10-W": "expanded/temporal_windows.jsonl",
    "DS10-S": "expanded/split_assignments.jsonl",
}

EXPECTED_SCHEMAS = [
    "participants.schema.json",
    "observations.schema.json",
    "multilingual_text.schema.json",
    "screenshot_metadata.schema.json",
    "behavioral_features.schema.json",
    "multimodal_fusion.schema.json",
    "longitudinal_predictions.schema.json",
    "explainability_references.schema.json",
    "explanation_evaluations.schema.json",
    "decision_support_evaluations.schema.json",
    "synthetic_expansion.schema.json",
]

EXPECTED_IMAGES = [
    "images/screenshots/IMG001.png",
    "images/screenshots/IMG002.png",
    "images/screenshots/IMG003.png",
    "images/visual/IMG004.png",
]


# ============================================================
# 2. COMMON UTILITIES
# ============================================================

def read_records(path):

    if path.suffix == ".csv":

        with path.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            return list(csv.DictReader(file))

    if path.suffix == ".jsonl":

        records = []

        with path.open(
            "r",
            encoding="utf-8-sig"
        ) as file:

            for line_number, line in enumerate(
                file,
                start=1
            ):

                if not line.strip():
                    continue

                record = json.loads(line)

                if not isinstance(record, dict):

                    raise ValueError(
                        f"{path.name}:{line_number} "
                        "must contain a JSON object"
                    )

                records.append(record)

        return records

    raise ValueError(
        f"Unsupported file type: {path.suffix}"
    )


def calculate_sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def parse_datetime(value):

    if not isinstance(value, str):

        raise ValueError(
            "Timestamp must be a string"
        )

    result = datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )

    if result.tzinfo is None:

        raise ValueError(
            "Timestamp must include timezone"
        )

    return result


def audit_result(
    check_id,
    name,
    status,
    details
):

    return {
        "check_id": check_id,
        "name": name,
        "status": status,
        "details": details
    }


# ============================================================
# 3. DATASET INVENTORY
# ============================================================

def audit_inventory():

    inventory = {}
    datasets = {}
    errors = []

    for dataset_id, relative_path in (
        DATASET_FILES.items()
    ):

        path = SYNTHETIC_DIR / relative_path

        if not path.is_file():

            errors.append(
                f"Missing dataset: {relative_path}"
            )

            continue

        try:

            records = read_records(path)

            datasets[dataset_id] = records

            inventory[dataset_id] = {
                "path": path.relative_to(
                    ROOT_DIR
                ).as_posix(),

                "record_count": len(records),

                "size_bytes": path.stat().st_size,

                "sha256": calculate_sha256(path)
            }

            if not records:

                errors.append(
                    f"Empty dataset: {dataset_id}"
                )

        except Exception as error:

            errors.append(
                f"{dataset_id}: {error}"
            )

    result = audit_result(
        "DQ001",
        "Dataset inventory and readability",
        "FAIL" if errors else "PASS",
        errors or [
            "All expected dataset files "
            "are readable and non-empty."
        ]
    )

    return result, inventory, datasets


# ============================================================
# 4. SCHEMA AND ASSET INVENTORY
# ============================================================

def audit_required_files():

    errors = []

    for filename in EXPECTED_SCHEMAS:

        path = SCHEMA_DIR / filename

        if not path.is_file():

            errors.append(
                f"Missing schema: {filename}"
            )

            continue

        try:

            json.loads(
                path.read_text(
                    encoding="utf-8-sig"
                )
            )

        except Exception as error:

            errors.append(
                f"Invalid schema JSON: "
                f"{filename}: {error}"
            )

    for filename in EXPECTED_IMAGES:

        path = SYNTHETIC_DIR / filename

        if not path.is_file():

            errors.append(
                f"Missing image: {filename}"
            )

        elif path.stat().st_size == 0:

            errors.append(
                f"Empty image: {filename}"
            )

    required_metadata = [
        DATA_DIR / "metadata"
        / "label_taxonomy.json",

        DATA_DIR / "configs"
        / "synthetic_expansion_config.json",

        SYNTHETIC_DIR / "expanded"
        / "generation_manifest.json",
    ]

    for path in required_metadata:

        try:

            json.loads(
                path.read_text(
                    encoding="utf-8-sig"
                )
            )

        except Exception as error:

            errors.append(
                f"{path.name}: {error}"
            )

    return audit_result(
        "DQ002",
        "Required schemas and assets",
        "FAIL" if errors else "PASS",
        errors or [
            "Expected schemas, metadata "
            "and image assets are present."
        ]
    )


# ============================================================
# 5. EXISTING CUMULATIVE VALIDATION
# ============================================================

def audit_cumulative_validation():

    script = (
        ROOT_DIR
        / "scripts"
        / "dataset"
        / "validate_synthetic_expansion.py"
    )

    try:

        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env={
                **__import__("os").environ,
                "PYTHONIOENCODING": "utf-8"
            }
        )

        return audit_result(
            "DQ003",
            "Existing cumulative validation",
            (
                "PASS"
                if result.returncode == 0
                else "FAIL"
            ),
            {
                "return_code": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr
            }
        )

    except Exception as error:

        return audit_result(
            "DQ003",
            "Existing cumulative validation",
            "FAIL",
            [str(error)]
        )


# ============================================================
# 6. EXACT RECORD DUPLICATES
# ============================================================

def audit_exact_duplicates(datasets):

    duplicates = {}

    for dataset_id, records in datasets.items():

        signatures = Counter(

            json.dumps(
                record,
                sort_keys=True,
                ensure_ascii=False
            )

            for record in records
        )

        duplicate_count = sum(
            count - 1
            for count in signatures.values()
            if count > 1
        )

        if duplicate_count:

            duplicates[dataset_id] = (
                duplicate_count
            )

    return audit_result(
        "DQ004",
        "Exact record duplicate detection",
        "FAIL" if duplicates else "PASS",
        duplicates or [
            "No exact duplicate records detected."
        ]
    )


# ============================================================
# 7. PARTICIPANT REFERENTIAL INTEGRITY
# ============================================================

def audit_participant_references(datasets):

    required = {
        "DS01",
        "DS01-B",
        "DS04",
        "DS05",
        "DS06"
    }

    if not required.issubset(datasets):

        return audit_result(
            "DQ005",
            "Participant referential integrity",
            "FAIL",
            ["Required datasets are unavailable."]
        )

    participant_ids = {
        row["participant_id"]
        for row in datasets["DS01"]
    }

    errors = []
    checked_records = 0

    for dataset_id, records in datasets.items():

        if dataset_id == "DS01":
            continue

        if dataset_id.startswith("DS10"):
            continue

        for index, record in enumerate(
            records,
            start=1
        ):

            if "participant_id" not in record:
                continue

            checked_records += 1

            participant_id = record[
                "participant_id"
            ]

            if participant_id not in participant_ids:

                errors.append(
                    f"{dataset_id} record {index}: "
                    f"Unknown participant "
                    f"{participant_id}"
                )

    return audit_result(
        "DQ005",
        "Participant referential integrity",
        "FAIL" if errors else "PASS",
        {
            "checked_records": checked_records,
            "errors": errors
        }
    )


# ============================================================
# 8. DS10 PARTICIPANT SPLIT ISOLATION
# ============================================================

def audit_split_isolation(
    participants,
    windows,
    assignments
):

    errors = []
    participant_splits = defaultdict(set)

    for collection in [
        participants,
        windows,
        assignments
    ]:

        for record in collection:

            participant_splits[
                record["participant_id"]
            ].add(
                record["split"]
            )

    for participant_id, splits in (
        participant_splits.items()
    ):

        if len(splits) != 1:

            errors.append(
                f"{participant_id} occurs "
                f"in multiple splits: "
                f"{sorted(splits)}"
            )

        if not splits.issubset({
            "train",
            "validation",
            "test"
        }):

            errors.append(
                f"{participant_id}: invalid split"
            )

    registry_ids = {
        row["participant_id"]
        for row in participants
    }

    assignment_ids = {
        row["participant_id"]
        for row in assignments
    }

    window_ids = {
        row["participant_id"]
        for row in windows
    }

    if not (
        registry_ids
        == assignment_ids
        == window_ids
    ):

        errors.append(
            "Participant membership differs "
            "across DS10 files."
        )

    if len(registry_ids) != len(participants):

        errors.append(
            "Duplicate DS10 participant IDs."
        )

    if len(assignment_ids) != len(assignments):

        errors.append(
            "Duplicate DS10 split assignments."
        )

    return audit_result(
        "DQ006",
        "DS10 participant split isolation",
        "FAIL" if errors else "PASS",
        {
            "participant_split_counts": dict(
                Counter(
                    row["split"]
                    for row in participants
                )
            ),
            "window_split_counts": dict(
                Counter(
                    row["split"]
                    for row in windows
                )
            ),
            "errors": errors
        }
    )


# ============================================================
# 9. TEMPORAL INTEGRITY
# ============================================================

def audit_temporal_windows(windows):

    errors = []

    index = {
        row["window_id"]: row
        for row in windows
    }

    if len(index) != len(windows):

        errors.append(
            "Duplicate temporal window IDs."
        )

    for row in windows:

        window_id = row["window_id"]

        try:

            start = parse_datetime(
                row["window_start"]
            )

            end = parse_datetime(
                row["window_end"]
            )

            if start >= end:

                errors.append(
                    f"{window_id}: "
                    "Invalid window duration"
                )

            previous_id = row.get(
                "previous_valid_window_id"
            )

            if previous_id is None:
                continue

            previous = index.get(previous_id)

            if previous is None:

                errors.append(
                    f"{window_id}: "
                    "Unknown previous window"
                )

                continue

            if (
                previous["participant_id"]
                != row["participant_id"]
            ):

                errors.append(
                    f"{window_id}: "
                    "Cross-participant history"
                )

            if (
                previous["split"]
                != row["split"]
            ):

                errors.append(
                    f"{window_id}: "
                    "Cross-split history"
                )

            if parse_datetime(
                previous["window_end"]
            ) > start:

                errors.append(
                    f"{window_id}: "
                    "Future or overlapping "
                    "history reference"
                )

            if previous.get(
                "simulated_score"
            ) is None:

                errors.append(
                    f"{window_id}: "
                    "Previous window has no score"
                )

        except Exception as error:

            errors.append(
                f"{window_id}: {error}"
            )

    return audit_result(
        "DQ007",
        "DS10 temporal integrity",
        "FAIL" if errors else "PASS",
        {
            "checked_windows": len(windows),
            "errors": errors
        }
    )


# ============================================================
# 10. LONGITUDINAL PREDICTION TIMING
# ============================================================


def audit_prediction_timing(predictions):

    errors = []

    status_counts = Counter()

    for row in predictions:

        prediction_id = row["prediction_id"]

        try:

            status = row["prediction_status"]

            status_counts[status] += 1

            start = parse_datetime(
                row["window_start"]
            )

            end = parse_datetime(
                row["window_end"]
            )

            cutoff = parse_datetime(
                row["prediction_cutoff"]
            )

            # Validate common temporal fields
            # for every prediction record.

            if not (
                start < end <= cutoff
            ):

                errors.append(
                    f"{prediction_id}: "
                    "Invalid window or cutoff chronology"
                )

            # Generation timestamp handling
            # depends on prediction status.

            generated_at = row[
                "prediction_generated_at"
            ]

            if status == "generated":

                if generated_at is None:

                    errors.append(
                        f"{prediction_id}: "
                        "Generated prediction has "
                        "no generation timestamp"
                    )

                    continue

                generated = parse_datetime(
                    generated_at
                )

                if generated < cutoff:

                    errors.append(
                        f"{prediction_id}: "
                        "Prediction generated "
                        "before cutoff"
                    )

            elif status == "insufficient_input":

                if generated_at is not None:

                    errors.append(
                        f"{prediction_id}: "
                        "Unavailable prediction has "
                        "a generation timestamp"
                    )

            else:

                errors.append(
                    f"{prediction_id}: "
                    f"Unsupported prediction status: "
                    f"{status}"
                )

        except Exception as error:

            errors.append(
                f"{prediction_id}: {error}"
            )

    return audit_result(
        "DQ008",
        "DS06 prediction chronology",
        "FAIL" if errors else "PASS",
        {
            "checked_predictions": len(predictions),
            "prediction_status_counts": dict(
                status_counts
            ),
            "errors": errors
        }
    )



# ============================================================
# 11. SYNTHETIC PROVENANCE
# ============================================================

def audit_synthetic_provenance(windows):

    errors = []

    for row in windows:

        window_id = row["window_id"]

        if row.get("data_origin") != "synthetic":

            errors.append(
                f"{window_id}: "
                "Invalid data origin"
            )

        for field in [
            "actual_evidence_available",
            "is_trained_model",
            "is_clinical_assessment"
        ]:

            if row.get(field) is not False:

                errors.append(
                    f"{window_id}: "
                    f"Invalid {field} claim"
                )

        if (
            row.get("simulation_status")
            == "insufficient_input"
            and row.get("simulated_score")
            is not None
        ):

            errors.append(
                f"{window_id}: "
                "Unavailable prediction "
                "contains a score"
            )

    return audit_result(
        "DQ009",
        "DS10 synthetic provenance",
        "FAIL" if errors else "PASS",
        {
            "checked_windows": len(windows),
            "errors": errors
        }
    )


# ============================================================
# 12. SCENARIO OVERLAP
# ============================================================

def audit_scenario_overlap(participants):

    scenario_splits = defaultdict(set)

    for row in participants:

        scenario_splits[
            row["scenario_name"]
        ].add(
            row["split"]
        )

    shared = {

        scenario: sorted(splits)

        for scenario, splits
        in scenario_splits.items()

        if len(splits) > 1
    }

    return audit_result(
        "DQ010",
        "Synthetic scenario overlap",
        "WARNING" if shared else "PASS",
        {
            "shared_scenarios": shared,

            "interpretation": (
                "Shared scenario templates are "
                "not proof of participant leakage. "
                "They limit independent "
                "generalization claims."
            )
        }
    )


# ============================================================
# 13. FUTURE VALIDATION REQUIREMENTS
# ============================================================

def pending_evaluations():

    requirements = [

        (
            "DQ011",
            "Model preprocessing leakage",
            "Requires a trained model pipeline."
        ),

        (
            "DQ012",
            "Model target leakage",
            "Requires finalized model features "
            "and experimental labels."
        ),

        (
            "DQ013",
            "Cross-split content leakage",
            "Requires split-assigned actual "
            "text and image evidence."
        ),

        (
            "DQ014",
            "Actual upstream compatibility",
            "Requires external component "
            "interfaces and model information."
        ),

        (
            "DQ015",
            "Clinical and expert validation",
            "Requires appropriate approved "
            "evaluation procedures."
        ),

        (
            "DQ016",
            "Real-world generalization",
            "Requires independent suitable "
            "evaluation data."
        ),
    ]

    return [

        audit_result(
            check_id,
            name,
            "NOT_EVALUATED",
            [reason]
        )

        for check_id, name, reason
        in requirements
    ]


# ============================================================
# 14. REPORT GENERATION
# ============================================================

def build_report(inventory, results):

    counts = Counter(
        result["status"]
        for result in results
    )

    return {
        "project_id": "J26-IT-388",

        "component": "Component 4",

        "audit_version": AUDIT_VERSION,

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "scope": "DS01-DS10",

        "development_mode": "standalone",

        "overall_status": (
            "FAIL"
            if counts["FAIL"]
            else "PASS_WITH_LIMITATIONS"
            if (
                counts["WARNING"]
                or counts["NOT_EVALUATED"]
            )
            else "PASS"
        ),

        "summary": {
            "total_checks": len(results),
            "passed": counts["PASS"],
            "failed": counts["FAIL"],
            "warnings": counts["WARNING"],
            "not_evaluated": counts[
                "NOT_EVALUATED"
            ]
        },

        "dataset_inventory": inventory,

        "audit_results": results,

        "clinical_validity_established": False,

        "actual_upstream_integration_verified": False
    }


def save_report(report):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    json_path = (
        REPORT_DIR
        / "dataset_quality_report.json"
    )

    json_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ) + "\n",
        encoding="utf-8"
    )

    markdown_path = (
        REPORT_DIR
        / "dataset_quality_report.md"
    )

    lines = [
        "# Dataset Quality Report",
        "",
        f"Project: {report['project_id']}",
        "",
        f"Status: {report['overall_status']}",
        "",
        "## Dataset Inventory",
        "",
        "| Dataset | Records |",
        "|---|---:|"
    ]

    for dataset_id, info in (
        report["dataset_inventory"].items()
    ):

        lines.append(
            f"| {dataset_id} | "
            f"{info['record_count']} |"
        )

    lines.extend([
        "",
        "## Audit Results",
        "",
        "| Check | Description | Status |",
        "|---|---|---|"
    ])

    for result in report["audit_results"]:

        lines.append(
            f"| {result['check_id']} | "
            f"{result['name']} | "
            f"{result['status']} |"
        )

    lines.extend([
        "",
        "## Limitations",
        "",
        "This report evaluates the synthetic "
        "development dataset foundation.",
        "",
        "It does not establish clinical validity "
        "or actual upstream model compatibility.",
        "",
        "See the JSON report for detailed results."
    ])

    markdown_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )


# ============================================================
# 15. MAIN AUDIT PIPELINE
# ============================================================

def main():

    print("=" * 65)
    print("COMPONENT 4 DATASET QUALITY AUDIT")
    print("=" * 65)

    inventory_result, inventory, datasets = (
        audit_inventory()
    )

    results = [
        inventory_result,
        audit_required_files(),
        audit_cumulative_validation(),
        audit_exact_duplicates(datasets)
    ]

    checks = [

        (
            "DQ005",
            "Participant referential integrity",
            lambda: audit_participant_references(
                datasets
            )
        ),

        (
            "DQ006",
            "DS10 participant split isolation",
            lambda: audit_split_isolation(
                datasets["DS10-P"],
                datasets["DS10-W"],
                datasets["DS10-S"]
            )
        ),

        (
            "DQ007",
            "DS10 temporal integrity",
            lambda: audit_temporal_windows(
                datasets["DS10-W"]
            )
        ),

        (
            "DQ008",
            "DS06 prediction chronology",
            lambda: audit_prediction_timing(
                datasets["DS06"]
            )
        ),

        (
            "DQ009",
            "DS10 synthetic provenance",
            lambda: audit_synthetic_provenance(
                datasets["DS10-W"]
            )
        ),

        (
            "DQ010",
            "Synthetic scenario overlap",
            lambda: audit_scenario_overlap(
                datasets["DS10-P"]
            )
        )
    ]

    for check_id, name, function in checks:

        try:

            results.append(function())

        except Exception as error:

            results.append(
                audit_result(
                    check_id,
                    name,
                    "FAIL",
                    [str(error)]
                )
            )

    results.extend(
        pending_evaluations()
    )

    report = build_report(
        inventory,
        results
    )

    save_report(report)

    for result in results:

        print(
            f"[{result['status']}] "
            f"{result['check_id']} - "
            f"{result['name']}"
        )

    print("\n" + "=" * 65)
    print("AUDIT SUMMARY")
    print("=" * 65)

    for key, value in report["summary"].items():

        print(f"{key}: {value}")

    print(
        "\nOverall status:",
        report["overall_status"]
    )

    print(
        "\nReports saved to:",
        REPORT_DIR
    )

    return (
        1
        if report["overall_status"] == "FAIL"
        else 0
    )


if __name__ == "__main__":

    sys.exit(main())
