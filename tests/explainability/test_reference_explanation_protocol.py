from __future__ import annotations

import json
import sys

from copy import deepcopy
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(
        ROOT_DIR
        / "scripts"
        / "explainability"
    ),
)


from validate_reference_explanation_protocol import (
    CONFIG_PATH,
    EXPECTED_REGISTRY_DIGEST,
    REQUIRED_CLOSURE_EVIDENCE,
    ProtocolValidationError,
    read_json,
    sha256_file,
    stable_digest,
    validate_protocol,
    resolve_closure_directory,
    validate_closure_evidence,
)


@pytest.fixture
def protocol():

    return read_json(CONFIG_PATH)


@pytest.fixture
def closure_fixture(tmp_path):

    # Validation-only archive fixture.
    # This does not represent actual execution evidence.

    directory = (
        tmp_path
        / "20261227T000000Z-test"
    )

    directory.mkdir()

    evidence = {}

    for filename in REQUIRED_CLOSURE_EVIDENCE:

        path = directory / filename

        path.write_text(
            "Synthetic archive validation fixture\n",
            encoding="utf-8",
        )

        evidence[filename] = sha256_file(
            path
        )

    report = {
        "run_id": directory.name,

        "closure_version":
            "phase2-closure-v1.0.0",

        "overall_status":
            "PASS_WITH_LIMITATIONS",

        "phase2_closed": True,

        "registry_digest":
            EXPECTED_REGISTRY_DIGEST,

        "model_registry_verified": True,
        "runtime_compatibility_verified": True,
        "registry_preservation": True,
        "source_preservation": True,

        "selected_model_id":
            "c4-reference-logistic",

        "selection_status": "PROVISIONAL",

        "data_origin": "synthetic",

        "model_training_performed": False,
        "test_predictive_evaluation": False,
        "actual_upstream_readiness_verified": False,
        "actual_explanation_generation": False,
        "is_clinical_assessment": False,

        "regression": {
            "total": 2000,
            "passed": 2000,
            "failed": 0,
            "errors": 0,
            "skipped": 0,
        },

        "dataset_audit": {
            "total_checks": 16,
            "passed": 9,
            "failed": 0,
            "warnings": 1,
            "not_evaluated": 6,
        },

        "reference_evidence": {
            "registered_models": 4,
            "canonical_providers": 5,
            "compared_reference_cases": 12,
            "canonical_trained_model_executions": 8,
            "insufficient_input_results": 4,
            "cross_report_consistency": True,
        },

        "evidence_files": evidence,
    }

    write_closure_fixture(
        directory,
        report,
    )

    return directory


def write_closure_fixture(
    directory,
    report,
):

    path = (
        directory
        / "phase2_closure_report.json"
    )

    path.write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )


def load_closure_fixture(directory):

    return read_json(
        directory / "phase2_closure_report.json"
    )


def test_valid_protocol(protocol):

    validate_protocol(protocol)


def test_protocol_preservation(protocol):

    original = deepcopy(
        protocol
    )

    validate_protocol(protocol)

    assert protocol == original


def test_deterministic_protocol_digest(protocol):

    assert stable_digest(protocol) == stable_digest(
        deepcopy(protocol)
    )


@pytest.mark.parametrize(
    "field, invalid",
    [
        ("protocol_version", "invalid"),
        ("protocol_status", "RUNTIME_VERIFIED"),
        ("research_component", "C3"),
        ("dataset_id", "DS10"),
        ("registry_release", "2.0.0"),
        ("registry_digest", "invalid-digest"),
        ("feature_schema_id", "c4-demo-features"),
        ("feature_schema_version", "2.0.0"),
        ("feature_count", 6),
        ("target_id", "DEMO-TARGET001"),
        ("positive_class", 0),
        ("execution_mode", "integrated"),
        ("data_origin", "external"),
    ],
)
def test_invalid_protocol_identity(
    protocol,
    field,
    invalid,
):

    protocol[field] = invalid

    with pytest.raises(
        ProtocolValidationError
    ):

        validate_protocol(protocol)


def test_unknown_protocol_field(protocol):

    protocol["unexpected_field"] = True

    with pytest.raises(
        ProtocolValidationError
    ):

        validate_protocol(protocol)


@pytest.mark.parametrize(
    "section, field, invalid",
    [
        (
            "background_sampling",
            "partition",
            "validation",
        ),
        (
            "background_sampling",
            "partition",
            "test",
        ),
        (
            "background_sampling",
            "sample_size",
            32,
        ),
        (
            "background_sampling",
            "unit",
            "observation",
        ),
        (
            "background_sampling",
            "maximum_observations_per_participant",
            2,
        ),
        (
            "background_sampling",
            "use_target_labels_for_selection",
            True,
        ),
        (
            "background_sampling",
            "allow_replacement",
            True,
        ),
        (
            "evaluation_sampling",
            "partition",
            "test",
        ),
        (
            "evaluation_sampling",
            "minimum_available_features",
            0,
        ),
        (
            "evaluation_sampling",
            "sample_size",
            64,
        ),
    ],
)
def test_sampling_policy_enforcement(
    protocol,
    section,
    field,
    invalid,
):

    protocol[section][field] = invalid

    with pytest.raises(
        ProtocolValidationError
    ):

        validate_protocol(protocol)


def test_model_specific_inventory(protocol):

    assert len(
        protocol["model_specific_methods"]
    ) == 4


def test_missing_model_rejection(protocol):

    protocol[
        "model_specific_methods"
    ].pop("c4-reference-mlp")

    with pytest.raises(
        ProtocolValidationError
    ):

        validate_protocol(protocol)


@pytest.mark.parametrize(
    "model_id, wrong_space",
    [
        (
            "c4-reference-logistic",
            "probability",
        ),
        (
            "c4-reference-random-forest",
            "raw_margin",
        ),
        (
            "c4-reference-xgboost",
            "probability",
        ),
        (
            "c4-reference-mlp",
            "log_odds",
        ),
    ],
)
def test_model_output_space_enforcement(
    protocol,
    model_id,
    wrong_space,
):

    protocol["model_specific_methods"][
        model_id
    ]["output_space"] = wrong_space

    with pytest.raises(
        ProtocolValidationError
    ):

        validate_protocol(protocol)


def test_unapproved_method_rejection(protocol):

    protocol["model_specific_methods"][
        "c4-reference-mlp"
    ]["method_id"] = "unknown_method"

    with pytest.raises(
        ProtocolValidationError
    ):

        validate_protocol(protocol)


def test_shap_background_enforcement(protocol):

    protocol["comparative_methods"][
        "shap_model_agnostic"
    ]["background_size"] = 100

    with pytest.raises(
        ProtocolValidationError
    ):

        validate_protocol(protocol)


def test_lime_configuration_enforcement(protocol):

    protocol["comparative_methods"][
        "lime_tabular"
    ]["discretize_continuous"] = True

    with pytest.raises(
        ProtocolValidationError
    ):

        validate_protocol(protocol)


def test_stability_seed_enforcement(protocol):

    protocol["stability"]["seeds"] = [
        42,
        42,
        42,
        42,
        42,
    ]

    with pytest.raises(
        ProtocolValidationError
    ):

        validate_protocol(protocol)


def test_all_missing_explanation_rejection(protocol):

    protocol["missing_feature_policy"][
        "allow_all_missing_explanation"
    ] = True

    with pytest.raises(
        ProtocolValidationError
    ):

        validate_protocol(protocol)


def test_imputed_evidence_rejection(protocol):

    protocol["missing_feature_policy"][
        "treat_imputed_values_as_observed_evidence"
    ] = True

    with pytest.raises(
        ProtocolValidationError
    ):

        validate_protocol(protocol)


def test_incompatible_attribution_comparison(
    protocol,
):

    protocol["aggregation_policy"][
        "allow_cross_output_space_magnitude_comparison"
    ] = True

    with pytest.raises(
        ProtocolValidationError
    ):

        validate_protocol(protocol)


def test_causal_interpretation_rejection(protocol):

    protocol["aggregation_policy"][
        "allow_causal_interpretation"
    ] = True

    with pytest.raises(
        ProtocolValidationError
    ):

        validate_protocol(protocol)


@pytest.mark.parametrize(
    "field",
    [
        "allow_new_model_training",
        "allow_preprocessing_refit",
        "allow_test_partition_access",
        "allow_automatic_model_fallback",
        "allow_automatic_explanation_fallback",
        "allow_automatic_retry",
        "allow_unverified_capability_declaration",
        "allow_real_person_assessment",
        "is_clinical_assessment",
    ],
)
def test_research_boundary_enforcement(
    protocol,
    field,
):

    protocol["research_boundaries"][field] = True

    with pytest.raises(
        ProtocolValidationError
    ):

        validate_protocol(protocol)


def test_strict_boolean_type(protocol):

    protocol["research_boundaries"][
        "is_clinical_assessment"
    ] = 0

    with pytest.raises(
        ProtocolValidationError
    ):

        validate_protocol(protocol)


def test_valid_closure_evidence(closure_fixture):

    result = validate_closure_evidence(
        closure_fixture
    )

    assert result["overall_status"] == (
        "PASS_WITH_LIMITATIONS"
    )

    assert result["verified_evidence_files"] == len(
        REQUIRED_CLOSURE_EVIDENCE
    )


def test_failed_closure_rejection(closure_fixture):

    report = load_closure_fixture(
        closure_fixture
    )

    report["overall_status"] = "FAIL"

    report["phase2_closed"] = False

    write_closure_fixture(
        closure_fixture,
        report,
    )

    with pytest.raises(
        ProtocolValidationError
    ):

        validate_closure_evidence(
            closure_fixture
        )


def test_archived_evidence_tampering(
    closure_fixture,
):

    path = (
        closure_fixture
        / "regression.log"
    )

    path.write_text(
        "Modified evidence",
        encoding="utf-8",
    )

    with pytest.raises(
        ProtocolValidationError
    ):

        validate_closure_evidence(
            closure_fixture
        )


def test_missing_archived_evidence(
    closure_fixture,
):

    path = (
        closure_fixture
        / "regression.xml"
    )

    path.unlink()

    with pytest.raises(
        ProtocolValidationError
    ):

        validate_closure_evidence(
            closure_fixture
        )


def test_closure_registry_mismatch(
    closure_fixture,
):

    report = load_closure_fixture(
        closure_fixture
    )

    report["registry_digest"] = "changed-digest"

    write_closure_fixture(
        closure_fixture,
        report,
    )

    with pytest.raises(
        ProtocolValidationError
    ):

        validate_closure_evidence(
            closure_fixture
        )


def test_unsafe_evidence_path_rejection(
    closure_fixture,
):

    report = load_closure_fixture(
        closure_fixture
    )

    report["evidence_files"][
        "../outside.txt"
    ] = "a" * 64

    write_closure_fixture(
        closure_fixture,
        report,
    )

    with pytest.raises(
        ProtocolValidationError
    ):

        validate_closure_evidence(
            closure_fixture
        )


def test_latest_closure_selection(
    closure_fixture,
    tmp_path,
):

    latest = (
        tmp_path
        / "20261228T000000Z-incomplete"
    )

    latest.mkdir()

    selected = resolve_closure_directory(
        closure_root=tmp_path
    )

    assert selected == latest.resolve()

    # Do not substitute the earlier completed archive.
    with pytest.raises(
        ProtocolValidationError
    ):

        validate_closure_evidence(selected)


def test_closure_directory_boundary(tmp_path):

    closure_root = (
        tmp_path / "closure"
    )

    outside = (
        tmp_path / "outside"
    )

    closure_root.mkdir()

    outside.mkdir()

    with pytest.raises(
        ProtocolValidationError
    ):

        resolve_closure_directory(
            closure_dir=outside,
            closure_root=closure_root,
        )