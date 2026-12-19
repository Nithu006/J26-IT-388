
import sys

from copy import deepcopy
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts" / "architecture")
)

from validate_dependency_register import (
    load_register,
    validate_register
)


@pytest.fixture
def register():

    return load_register()


def test_valid_dependency_register(register):

    assert validate_register(register) == []


def test_expected_dependency_count(register):

    assert len(register["dependencies"]) == 6


def test_default_standalone_mode(register):

    assert (
        register["default_execution_mode"]
        == "standalone"
    )


def test_supported_execution_modes(register):

    assert set(
        register["supported_execution_modes"]
    ) == {
        "standalone",
        "hybrid",
        "integrated"
    }


def test_no_external_standalone_blockers(register):

    external_dependencies = [

        dependency

        for dependency in register["dependencies"]

        if dependency["source_component"] != "C4"
    ]

    assert all(

        dependency["required_for_standalone"]
        is False

        for dependency in external_dependencies
    )


def test_external_dependency_blocker_rejected(register):

    modified = deepcopy(register)

    modified["dependencies"][0][
        "required_for_standalone"
    ] = True

    assert validate_register(modified)


def test_missing_alternative_rejected(register):

    modified = deepcopy(register)

    modified["dependencies"][0][
        "standalone_alternative"
    ] = None

    assert validate_register(modified)


def test_silent_fallback_rejected(register):

    modified = deepcopy(register)

    modified["silent_fallback_allowed"] = True

    assert validate_register(modified)


def test_duplicate_dependency_rejected(register):

    modified = deepcopy(register)

    modified["dependencies"].append(
        deepcopy(modified["dependencies"][0])
    )

    assert validate_register(modified)


def test_missing_dependency_rejected(register):

    modified = deepcopy(register)

    modified["dependencies"].pop()

    assert validate_register(modified)


def test_invalid_source_component_rejected(register):

    modified = deepcopy(register)

    modified["dependencies"][0][
        "source_component"
    ] = "UNKNOWN"

    assert validate_register(modified)


def test_unverified_integration_claim_rejected(register):

    modified = deepcopy(register)

    modified["dependencies"][0][
        "integration_status"
    ] = "available"

    assert validate_register(modified)


def test_internal_foundation_required(register):

    modified = deepcopy(register)

    internal = next(

        dependency

        for dependency in modified["dependencies"]

        if dependency["source_component"] == "C4"
    )

    internal["required_for_standalone"] = False

    assert validate_register(modified)


def test_unsupported_execution_mode_rejected(register):

    modified = deepcopy(register)

    modified["supported_execution_modes"].append(
        "unknown"
    )

    assert validate_register(modified)


def test_missing_expected_outputs_rejected(register):

    modified = deepcopy(register)

    modified["dependencies"][0][
        "expected_outputs"
    ] = []

    assert validate_register(modified)


def test_clinical_validity_claim_rejected(register):

    modified = deepcopy(register)

    modified["research_constraints"][
        "clinical_validity_established"
    ] = True

    assert validate_register(modified)


def test_synthetic_ground_truth_claim_rejected(register):

    modified = deepcopy(register)

    modified["research_constraints"][
        "synthetic_data_is_clinical_ground_truth"
    ] = True

    assert validate_register(modified)


def test_missing_provenance_rejected(register):

    modified = deepcopy(register)

    modified["research_constraints"][
        "output_provenance_required"
    ] = False

    assert validate_register(modified)


def test_unconfirmed_scope_approval_rejected(register):

    modified = deepcopy(register)

    modified["scope_approval_status"] = "approved"

    assert validate_register(modified)


def test_malformed_dependency_rejected(register):

    modified = deepcopy(register)

    modified["dependencies"][0] = None

    assert validate_register(modified)
