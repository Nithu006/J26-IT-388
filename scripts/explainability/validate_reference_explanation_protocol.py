from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]

MODELING_DIR = (
    ROOT_DIR / "scripts" / "modeling"
)

if str(MODELING_DIR) not in sys.path:

    sys.path.insert(
        0,
        str(MODELING_DIR),
    )


from model_registry import (
    verify_registry,
    verify_runtime,
)

from reference_inference import (
    EXPECTED_REGISTRY_DIGEST,
    MODEL_SPECS,
    RELEASE_DIR,
)


PROTOCOL_VERSION = (
    "reference-explanation-protocol-v1.0.0"
)

CONFIG_PATH = (
    ROOT_DIR
    / "configs"
    / "explainability"
    / "reference_explanation_protocol.json"
)

CLOSURE_ROOT = (
    ROOT_DIR
    / "reports"
    / "modeling"
    / "phase2_closure"
)

REPORT_DIR = (
    ROOT_DIR
    / "reports"
    / "explainability"
)

JSON_REPORT_PATH = (
    REPORT_DIR
    / "reference_explanation_protocol_report.json"
)

MARKDOWN_REPORT_PATH = (
    REPORT_DIR
    / "reference_explanation_protocol_report.md"
)

MODEL_IDS = tuple(MODEL_SPECS)

REQUIRED_CLOSURE_EVIDENCE = {
    "reference_inference.log",
    "reference_provider.log",
    "regression.log",
    "regression.xml",
    "dataset_quality.log",
    "reference_inference_report.json",
    "reference_prediction_provider_report.json",
}


class ProtocolValidationError(ValueError):
    """Explanation experiment protocol is invalid."""


def require(condition, message):

    if not condition:

        raise ProtocolValidationError(message)


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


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


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def expect(actual, expected, name):

    """
    Verify exact JSON structure and values.

    JSON-based comparison prevents, for example,
    integer 0 from being treated as boolean false.
    """

    require(
        stable_digest(actual)
        == stable_digest(expected),
        f"Invalid protocol field: {name}",
    )


def validate_sampling(
    sampling,
    partition,
    sample_size,
):

    expected = {
        "partition": partition,
        "sample_size": sample_size,
        "unit": "participant",
        "maximum_observations_per_participant": 1,
        "minimum_available_features": 1,
        "selection_algorithm": "sha256_rank_v1",
        "seed": 42,
        "use_target_labels_for_selection": False,
        "allow_replacement": False,
    }

    expect(
        sampling,
        expected,
        f"{partition} sampling policy",
    )


def validate_protocol(config):

    require(
        isinstance(config, dict),
        "Protocol must be a dictionary.",
    )

    top_level = {
        "protocol_version": PROTOCOL_VERSION,

        "protocol_status":
            "PROPOSED_NOT_RUNTIME_VERIFIED",

        "research_component": "C4",
        "dataset_id": "DS11",
        "registry_release": "1.0.0",

        "registry_digest":
            EXPECTED_REGISTRY_DIGEST,

        "feature_schema_id":
            "c4-reference-features",

        "feature_schema_version": "1.0.0",

        "feature_count": 12,

        "target_id": "REF-TARGET001",

        "positive_class": 1,

        "execution_mode": "standalone",

        "data_origin": "synthetic",
    }

    sections = {
        "background_sampling",
        "evaluation_sampling",
        "model_specific_methods",
        "comparative_methods",
        "stability",
        "missing_feature_policy",
        "aggregation_policy",
        "research_boundaries",
    }

    expected_keys = set(
        top_level
    ) | sections

    require(
        set(config) == expected_keys,
        "Unexpected protocol field inventory.",
    )

    for key, value in top_level.items():

        expect(
            config[key],
            value,
            key,
        )

    validate_sampling(
        config["background_sampling"],
        partition="train",
        sample_size=64,
    )

    validate_sampling(
        config["evaluation_sampling"],
        partition="validation",
        sample_size=32,
    )

    expected_specific_methods = {
        "c4-reference-logistic": {
            "method_id":
                "linear_exact_attribution",

            "output_space":
                "log_odds",

            "baseline":
                "transformed_background_mean",

            "additivity_atol": 1e-10,
        },

        "c4-reference-random-forest": {
            "method_id":
                "shap_tree",

            "output_space":
                "probability",

            "baseline":
                "transformed_training_background",

            "feature_perturbation":
                "interventional",

            "additivity_atol": 1e-5,
        },

        "c4-reference-xgboost": {
            "method_id":
                "shap_tree",

            "output_space":
                "raw_margin",

            "baseline":
                "transformed_training_background",

            "feature_perturbation":
                "interventional",

            "additivity_atol": 1e-4,
        },

        "c4-reference-mlp": {
            "method_id":
                "integrated_gradients",

            "output_space":
                "probability",

            "baseline":
                "transformed_background_mean",

            "integration_steps": 256,

            "maximum_integration_steps": 2048,

            "completeness_atol": 0.001,
        },
    }

    require(
        set(expected_specific_methods)
        == set(MODEL_IDS),
        "Protocol model inventory does not "
        "match the inference model inventory.",
    )

    expect(
        config["model_specific_methods"],
        expected_specific_methods,
        "model_specific_methods",
    )

    expect(
        config["comparative_methods"],
        {
            "shap_model_agnostic": {
                "enabled_for_experiment": True,
                "algorithm": "kernel_shap",
                "output_space": "probability",
                "link": "identity",
                "background_size": 64,
                "coalition_sample_budget": 512,
                "additivity_atol": 0.0001,
            },

            "lime_tabular": {
                "enabled_for_experiment": True,
                "output_space": "probability",
                "perturbation_samples": 2048,
                "discretize_continuous": False,
                "maximum_features": 12,
                "local_surrogate": "weighted_linear",
                "weighted_r2_reference_threshold": 0.8,

                "local_prediction_error_reference_threshold":
                    0.05,
            },
        },
        "comparative_methods",
    )

    expect(
        config["stability"],
        {
            "seeds": [42, 43, 44, 45, 46],
            "evaluation_subset_size": 8,
            "top_k": 3,
            "report_top_k_jaccard": True,
            "report_rank_correlation": True,
            "report_attribution_dispersion": True,
        },
        "stability",
    )

    expect(
        config["missing_feature_policy"],
        {
            "allow_partial_input": True,
            "allow_all_missing_explanation": False,
            "preserve_original_availability_mask": True,
            "identify_imputed_feature_attributions": True,
            "treat_imputed_values_as_observed_evidence": False,
        },
        "missing_feature_policy",
    )

    expect(
        config["aggregation_policy"],
        {
            "modalities": [
                "text",
                "image",
                "behavior",
            ],

            "signed_contribution_sum": True,
            "absolute_contribution_sum": True,
            "allow_cross_output_space_magnitude_comparison": False,
            "allow_causal_interpretation": False,
        },
        "aggregation_policy",
    )

    expect(
        config["research_boundaries"],
        {
            "allow_new_model_training": False,
            "allow_preprocessing_refit": False,
            "allow_test_partition_access": False,
            "allow_automatic_model_fallback": False,
            "allow_automatic_explanation_fallback": False,
            "allow_automatic_retry": False,
            "allow_unverified_capability_declaration": False,
            "allow_real_person_assessment": False,
            "is_clinical_assessment": False,
        },
        "research_boundaries",
    )


def resolve_closure_directory(
    closure_dir=None,
    closure_root=CLOSURE_ROOT,
):

    closure_root = Path(
        closure_root
    ).resolve()

    if closure_dir is None:

        require(
            closure_root.is_dir(),
            "Phase 2 closure directory is missing.",
        )

        candidates = sorted(
            path
            for path in closure_root.iterdir()
            if path.is_dir()
        )

        require(
            bool(candidates),
            "No Phase 2 closure runs found.",
        )

        # Do not silently select an older passing run
        # if the newest run failed.
        selected = candidates[-1]

    else:

        selected = Path(
            closure_dir
        ).resolve()

    selected = selected.resolve()

    require(
        selected.parent == closure_root
        and selected.is_dir(),
        "Invalid Phase 2 closure directory.",
    )

    return selected


def validate_closure_evidence(closure_dir):

    closure_dir = Path(
        closure_dir
    ).resolve()

    report_path = (
        closure_dir
        / "phase2_closure_report.json"
    )

    require(
        report_path.is_file(),
        "Phase 2 closure report is missing.",
    )

    report = read_json(report_path)

    expect(
        report.get("run_id"),
        closure_dir.name,
        "closure run ID",
    )

    expect(
        report.get("closure_version"),
        "phase2-closure-v1.0.0",
        "closure version",
    )

    expect(
        report.get("overall_status"),
        "PASS_WITH_LIMITATIONS",
        "closure status",
    )

    expect(
        report.get("phase2_closed"),
        True,
        "Phase 2 closure",
    )

    expect(
        report.get("registry_digest"),
        EXPECTED_REGISTRY_DIGEST,
        "closure registry identity",
    )

    for field in (
        "model_registry_verified",
        "runtime_compatibility_verified",
        "registry_preservation",
        "source_preservation",
    ):

        expect(
            report.get(field),
            True,
            field,
        )

    expect(
        report.get("selected_model_id"),
        "c4-reference-logistic",
        "provisional model",
    )

    expect(
        report.get("selection_status"),
        "PROVISIONAL",
        "selection status",
    )

    expect(
        report.get("data_origin"),
        "synthetic",
        "closure data origin",
    )

    for field in (
        "model_training_performed",
        "test_predictive_evaluation",
        "actual_upstream_readiness_verified",
        "actual_explanation_generation",
        "is_clinical_assessment",
    ):

        expect(
            report.get(field),
            False,
            field,
        )

    regression = report.get(
        "regression",
        {},
    )

    require(
        type(regression.get("total")) is int
        and regression["total"] >= 1875
        and regression.get("passed")
        == regression["total"],
        "Invalid closure regression inventory.",
    )

    for field in (
        "failed",
        "errors",
        "skipped",
    ):

        expect(
            regression.get(field),
            0,
            f"regression {field}",
        )

    audit = report.get(
        "dataset_audit",
        {},
    )

    for field, expected in {
        "total_checks": 16,
        "passed": 9,
        "failed": 0,
        "warnings": 1,
        "not_evaluated": 6,
    }.items():

        expect(
            audit.get(field),
            expected,
            f"dataset audit {field}",
        )

    reference = report.get(
        "reference_evidence",
        {},
    )

    for field, expected in {
        "registered_models": 4,
        "canonical_providers": 5,
        "compared_reference_cases": 12,
        "canonical_trained_model_executions": 8,
        "insufficient_input_results": 4,
        "cross_report_consistency": True,
    }.items():

        expect(
            reference.get(field),
            expected,
            f"reference evidence {field}",
        )

    evidence = report.get(
        "evidence_files"
    )

    require(
        isinstance(evidence, dict)
        and REQUIRED_CLOSURE_EVIDENCE.issubset(
            evidence
        ),
        "Required archived closure evidence is missing.",
    )

    for filename, expected_digest in evidence.items():

        require(
            isinstance(filename, str)
            and re.fullmatch(
                r"[A-Za-z0-9_.-]+",
                filename,
            ) is not None
            and filename not in (".", ".."),
            "Invalid evidence filename.",
        )

        require(
            isinstance(expected_digest, str)
            and re.fullmatch(
                r"[a-f0-9]{64}",
                expected_digest,
            ) is not None,
            f"Invalid evidence digest: {filename}",
        )

        path = (
            closure_dir / filename
        ).resolve()

        require(
            path.parent == closure_dir
            and path.is_file(),
            f"Evidence file is missing: {filename}",
        )

        require(
            sha256_file(path)
            == expected_digest,
            f"Evidence integrity mismatch: {filename}",
        )

    return {
        "run_id": report["run_id"],
        "overall_status": report["overall_status"],

        "regression_tests_passed":
            regression["passed"],

        "verified_evidence_files":
            len(evidence),

        "closure_report_sha256":
            sha256_file(report_path),

        "registry_digest":
            report["registry_digest"],
    }


def assess_protocol(closure_dir=None):

    config = read_json(CONFIG_PATH)

    validate_protocol(config)

    directory = resolve_closure_directory(
        closure_dir
    )

    closure = validate_closure_evidence(
        directory
    )

    registry = verify_registry(
        RELEASE_DIR,
        expected_registry_digest=(
            EXPECTED_REGISTRY_DIGEST
        ),
    )

    verify_runtime(registry)

    return {
        "protocol_version":
            config["protocol_version"],

        "protocol_digest":
            stable_digest(config),

        "protocol_status":
            config["protocol_status"],

        "phase2_closure":
            closure,

        "registry_digest":
            EXPECTED_REGISTRY_DIGEST,

        "registered_models":
            len(MODEL_IDS),

        "model_specific_experiment_count": 4,

        "comparative_method_count": 2,

        "planned_model_method_pairs": 12,

        "background_partition": "train",

        "background_sample_size": 64,

        "evaluation_partition": "validation",

        "evaluation_sample_size": 32,

        "stability_seeds":
            config["stability"]["seeds"],

        "protocol_validation": True,
        "closure_evidence_verification": True,
        "registry_integrity_verification": True,
        "runtime_compatibility_verification": True,

        "sampling_executed": False,
        "dataset_loaded": False,
        "model_deserialization_performed": False,
        "prediction_execution_performed": False,
        "explanation_generation_performed": False,
        "explainer_runtime_verified": False,
        "test_partition_accessed": False,
        "is_clinical_assessment": False,

        "overall_status": "PASS_WITH_LIMITATIONS",
    }


def write_reports(report):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    JSON_REPORT_PATH.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# C4 Reference Explanation Protocol Validation",
        "",
        f"- Status: {report['overall_status']}",
        f"- Protocol: {report['protocol_version']}",
        f"- Protocol digest: `{report['protocol_digest']}`",
        f"- Registry digest: `{report['registry_digest']}`",
        f"- Phase 2 closure: {report['phase2_closure']['run_id']}",
        "",
        "## Proposed experimental inventory",
        "",
        "- Reference models: 4",
        "- Model-specific configurations: 4",
        "- Comparative methods: 2",
        "- Planned model-method pairs: 12",
        "- Training background observations: 64",
        "- Validation evaluation observations: 32",
        "- Maximum one observation per participant.",
        "",
        "## Validation evidence",
        "",
        "- Protocol configuration: PASS",
        "- Phase 2 closure evidence: PASS",
        "- Archived evidence hashes: PASS",
        "- Reference registry integrity: PASS",
        "- Existing runtime compatibility: PASS",
        "",
        "## Boundaries",
        "",
        "- Sampling has not been executed.",
        "- Dataset records have not been loaded.",
        "- Model deserialization has not been performed.",
        "- Prediction execution has not been performed.",
        "- Explainer runtime compatibility is unverified.",
        "- Actual explanations have not been generated.",
        "- No held-out test partition access.",
        "- No clinical assessment.",
        "",
    ]

    MARKDOWN_REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--closure-dir",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    print("=" * 65)
    print("C4 - REFERENCE EXPLANATION PROTOCOL")
    print("=" * 65)

    try:

        report = assess_protocol(
            args.closure_dir
        )

        write_reports(report)

        print("Protocol configuration: PASS")
        print("Phase 2 closure evidence: PASS")
        print("Archived evidence integrity: PASS")
        print("Reference registry integrity: PASS")
        print("Existing runtime compatibility: PASS")

        print(
            "\nPrevious regression tests passed:",
            report["phase2_closure"][
                "regression_tests_passed"
            ],
        )

        print("Reference models: 4")
        print("Model-specific configurations: 4")
        print("Comparative methods: 2")
        print("Planned model-method pairs: 12")

        print(
            "\nBackground policy: train, 64 participants"
        )

        print(
            "Evaluation policy: validation, 32 participants"
        )

        print("Sampling executed: false")
        print("Actual model deserialization: false")
        print("Actual model execution: false")
        print("Explainer runtime verified: false")
        print("Actual explanation generation: false")
        print("Held-out partition accessed: false")
        print("Clinical assessment: false")

        print(
            "\nOverall status:",
            report["overall_status"],
        )

        print(
            "\nJSON report:",
            JSON_REPORT_PATH,
        )

        print(
            "Markdown report:",
            MARKDOWN_REPORT_PATH,
        )

        return 0

    except Exception as error:

        print(
            f"\nVALIDATION FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())