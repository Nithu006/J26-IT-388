
from __future__ import annotations

import json
import sys

from collections import Counter
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]

REGISTER_PATH = (
    ROOT_DIR
    / "configs"
    / "architecture"
    / "dependency_register.json"
)

EXPECTED_MODES = {
    "standalone",
    "hybrid",
    "integrated"
}

EXPECTED_DEPENDENCIES = {
    "DEP001": "C1",
    "DEP002": "C2",
    "DEP003": "C3",
    "DEP004": "C3",
    "DEP005": "C4",
    "DEP006": "EXTERNAL_REVIEW"
}

ALLOWED_DEPENDENCY_TYPES = {
    "direct",
    "indirect",
    "internal",
    "evaluation"
}

ALLOWED_INTEGRATION_STATUSES = {
    "unverified",
    "available",
    "pending_approval"
}

REQUIRED_DEPENDENCY_FIELDS = {
    "dependency_id",
    "source_component",
    "name",
    "expected_outputs",
    "dependency_type",
    "required_for_standalone",
    "integration_status",
    "standalone_alternative"
}

EXPECTED_CONSTRAINTS = {
    "synthetic_data_is_clinical_ground_truth": False,
    "simulated_predictions_are_trained_model_outputs": False,
    "reference_explanations_are_actual_attributions": False,
    "clinical_validity_established": False,
    "external_integration_verified": False,
    "output_provenance_required": True
}


def load_register(path=REGISTER_PATH):

    with Path(path).open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        return json.load(file)


def validate_register(register):

    errors = []

    if not isinstance(register, dict):

        return [
            "Dependency register must be a JSON object."
        ]

    if register.get("project_id") != "J26-IT-388":

        errors.append("Invalid project ID.")

    if register.get("component_id") != "C4":

        errors.append("Invalid component ID.")

    if register.get("register_version") != "1.0.0":

        errors.append("Unsupported register version.")

    if (
        register.get("development_strategy")
        != "standalone_first"
    ):

        errors.append(
            "Invalid development strategy."
        )

    modes = register.get(
        "supported_execution_modes"
    )

    if (
        not isinstance(modes, list)
        or not all(
            isinstance(mode, str)
            for mode in modes
        )
        or len(modes) != 3
        or set(modes) != EXPECTED_MODES
    ):

        errors.append(
            "Invalid supported execution modes."
        )

    if (
        register.get("default_execution_mode")
        != "standalone"
    ):

        errors.append(
            "Default mode must be standalone."
        )

    if (
        register.get("silent_fallback_allowed")
        is not False
    ):

        errors.append(
            "Silent fallback must be disabled."
        )

    if (
        register.get("scope_approval_status")
        != "pending_confirmation"
    ):

        errors.append(
            "Scope approval is not yet confirmed."
        )

    dependencies = register.get("dependencies")

    if not isinstance(dependencies, list):

        errors.append(
            "Dependencies must be a list."
        )

        return errors

    dependency_ids = []

    for index, dependency in enumerate(
        dependencies,
        start=1
    ):

        if not isinstance(dependency, dict):

            errors.append(
                f"Dependency {index} must be an object."
            )

            continue

        missing_fields = (
            REQUIRED_DEPENDENCY_FIELDS
            - dependency.keys()
        )

        if missing_fields:

            errors.append(
                f"Dependency {index}: missing fields "
                f"{sorted(missing_fields)}"
            )

            continue

        dependency_id = dependency["dependency_id"]

        if not isinstance(dependency_id, str):

            errors.append(
                f"Dependency {index}: invalid ID."
            )

            continue

        dependency_ids.append(dependency_id)

        source = dependency["source_component"]

        if (
            dependency_id not in EXPECTED_DEPENDENCIES
            or source != EXPECTED_DEPENDENCIES.get(
                dependency_id
            )
        ):

            errors.append(
                f"{dependency_id}: invalid source."
            )

        name = dependency["name"]

        if (
            not isinstance(name, str)
            or not name.strip()
        ):

            errors.append(
                f"{dependency_id}: invalid name."
            )

        dependency_type = dependency[
            "dependency_type"
        ]

        if (
            not isinstance(dependency_type, str)
            or dependency_type
            not in ALLOWED_DEPENDENCY_TYPES
        ):

            errors.append(
                f"{dependency_id}: invalid dependency type."
            )

        outputs = dependency["expected_outputs"]

        if (
            not isinstance(outputs, list)
            or not outputs
            or not all(
                isinstance(output, str)
                and output.strip()
                for output in outputs
            )
        ):

            errors.append(
                f"{dependency_id}: invalid expected outputs."
            )

        status = dependency["integration_status"]

        if (
            not isinstance(status, str)
            or status
            not in ALLOWED_INTEGRATION_STATUSES
        ):

            errors.append(
                f"{dependency_id}: invalid integration status."
            )

        required = dependency[
            "required_for_standalone"
        ]

        alternative = dependency[
            "standalone_alternative"
        ]

        if not isinstance(required, bool):

            errors.append(
                f"{dependency_id}: invalid standalone flag."
            )

        if source == "C4":

            if required is not True:

                errors.append(
                    f"{dependency_id}: internal foundation "
                    "must be required."
                )

            if status != "available":

                errors.append(
                    f"{dependency_id}: internal foundation "
                    "must be available."
                )

            if alternative is not None:

                errors.append(
                    f"{dependency_id}: unexpected alternative."
                )

        else:

            if required is not False:

                errors.append(
                    f"{dependency_id}: external dependency "
                    "must not block standalone development."
                )

            if (
                not isinstance(alternative, str)
                or not alternative.strip()
            ):

                errors.append(
                    f"{dependency_id}: missing standalone "
                    "alternative."
                )

        if source in ("C1", "C2", "C3"):

            if status != "unverified":

                errors.append(
                    f"{dependency_id}: external integration "
                    "has not been verified."
                )

        if source == "EXTERNAL_REVIEW":

            if status != "pending_approval":

                errors.append(
                    f"{dependency_id}: evaluation approval "
                    "has not been confirmed."
                )

    if len(dependency_ids) != len(
        set(dependency_ids)
    ):

        errors.append(
            "Duplicate dependency IDs detected."
        )

    if set(dependency_ids) != set(
        EXPECTED_DEPENDENCIES
    ):

        errors.append(
            "Required dependency inventory mismatch."
        )

    constraints = register.get(
        "research_constraints"
    )

    if not isinstance(constraints, dict):

        errors.append(
            "Missing research constraints."
        )

    else:

        for field, expected in (
            EXPECTED_CONSTRAINTS.items()
        ):

            if constraints.get(field) is not expected:

                errors.append(
                    f"Invalid research constraint: {field}"
                )

    return errors


def main():

    print("=" * 60)
    print("C4 - DEPENDENCY REGISTER VALIDATION")
    print("=" * 60)

    try:

        register = load_register()

        errors = validate_register(register)

    except Exception as error:

        print(f"\nVALIDATION FAILED: {error}")

        return 1

    if errors:

        print("\nVALIDATION FAILED")

        for error in errors:

            print(f"  - {error}")

        return 1

    dependencies = register["dependencies"]

    type_counts = Counter(

        dependency["dependency_type"]

        for dependency in dependencies
    )

    status_counts = Counter(

        dependency["integration_status"]

        for dependency in dependencies
    )

    external_blockers = [

        dependency

        for dependency in dependencies

        if (
            dependency["source_component"] != "C4"
            and dependency["required_for_standalone"]
        )
    ]

    print("\nVALIDATION PASSED")

    print("\nDEPENDENCY SUMMARY")

    print(
        f"Total dependencies: {len(dependencies)}"
    )

    print("\nDependency types:")

    for name, count in sorted(type_counts.items()):

        print(f"  {name}: {count}")

    print("\nIntegration statuses:")

    for name, count in sorted(status_counts.items()):

        print(f"  {name}: {count}")

    print(
        "\nDefault execution mode:",
        register["default_execution_mode"]
    )

    print(
        "External standalone blockers:",
        len(external_blockers)
    )

    print("Silent fallback allowed: false")

    print("Output provenance required: true")

    print("Actual external integration: unverified")

    print("Scope approval: pending confirmation")

    return 0


if __name__ == "__main__":

    sys.exit(main())
