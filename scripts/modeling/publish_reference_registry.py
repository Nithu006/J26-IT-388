from __future__ import annotations

import sys

from copy import deepcopy

import model_registry as registry
import reference_comparison as comparison
import reference_preprocessing as preprocessing
import reference_features as features
import reference_target as target


def build_publication_plan():

    config = registry.load_config()

    comparison.preflight()

    before = comparison.snapshot_comparison_sources()

    comparison_report_path = (
        registry.ROOT_DIR
        / config["selection_source"]
    )

    comparison_report_record = registry.file_record(
        comparison_report_path
    )

    registry_config_record = registry.file_record(
        registry.CONFIG_PATH
    )

    report = comparison.read_json(
        comparison_report_path
    )

    comparison.verify_digest(
        report,
        "report_digest",
    )

    comparison.require(
        report["source_digests"] == before,
        "Comparison report sources are no longer current.",
    )

    comparison.require(
        report["overall_status"] == "PASS_WITH_LIMITATIONS"
        and report["data_alignment"] == "PASS"
        and report["source_preservation"] == "PASS"
        and report["artifact_preservation"] == "PASS",
        "Comparison evidence is incomplete.",
    )

    expected_selection = (
        comparison.select_reference_candidate(
            report["model_results"]
        )
    )

    comparison.require(
        report["model_selection"] == expected_selection,
        "Comparison model selection mismatch.",
    )

    profiles, parameters = (
        comparison.load_aligned_development()
    )

    source_files = {
        "preprocessing/preprocessing_parameters.json": (
            preprocessing.OUTPUT_DIR
            / "preprocessing_parameters.json"
        ),
        "preprocessing/preprocessing_manifest.json": (
            preprocessing.OUTPUT_DIR
            / "preprocessing_manifest.json"
        ),
        "preprocessing/preprocessing_config.json": (
            preprocessing.CONFIG_PATH
        ),
        "preprocessing/feature_config.json": (
            features.CONFIG_PATH
        ),
        "preprocessing/target_config.json": (
            target.CONFIG_PATH
        ),
        "comparison/comparison_config.json": (
            comparison.CONFIG_PATH
        ),
        "comparison/comparison_report.json": (
            comparison_report_path
        ),
        "runtime/requirements-lock.txt": (
            registry.ROOT_DIR / "requirements-lock.txt"
        ),
        "runtime/registry_config.json": (
            registry.CONFIG_PATH
        ),
    }

    entries = {}

    for model_id in comparison.MODEL_IDS:

        module, _, metadata_name, _ = (
            comparison.MODELS[model_id]
        )

        model_config = module.load_config()

        profile = model_config[
            "preprocessing_profile"
        ]

        model_version = model_config[
            "model_version"
        ]

        metadata, validation_report = (
            comparison.verify_model_evidence(
                model_id,
                profiles[profile],
                parameters,
                before["model_sources"][model_id],
            )
        )

        comparison.require(
            metadata["model_digest"]
            == report["model_results"][
                model_id
            ]["model_digest"],
            "Comparison refers to a different model.",
        )

        comparison.verify_metric_equivalence(
            report["model_results"][model_id]["metrics"],
            validation_report["metrics"],
        )

        directory = comparison.artifact_directory(
            model_id
        )

        manifest = comparison.read_json(
            directory / "model_manifest.json"
        )

        paths = registry.model_paths(
            model_id,
            model_version,
        )

        layout = registry.MODEL_LAYOUT[model_id]

        comparison.require(
            metadata_name == layout["metadata_filename"],
            "Model metadata filename mismatch.",
        )

        source_files[paths["model"]] = (
            directory / layout["model_filename"]
        )

        source_files[paths["metadata"]] = (
            directory / metadata_name
        )

        source_files[paths["manifest"]] = (
            directory / "model_manifest.json"
        )

        source_files[paths["configuration"]] = (
            module.CONFIG_PATH
        )

        source_files[paths["validation_report"]] = (
            comparison.report_path(model_id)
        )

        entries[model_id] = {
            "model_id": model_id,
            "model_version": model_version,
            "format": layout["format"],
            "preprocessing_profile": profile,
            "model_digest": metadata["model_digest"],
            "manifest_digest": manifest["manifest_digest"],
            "validation_report_digest": (
                validation_report["report_digest"]
            ),
            "paths": paths,
        }

    runtime = registry.current_runtime_versions()

    body = {
        "registry_schema_version": (
            config["registry_schema_version"]
        ),
        "release_version": config["release_version"],
        "dataset_id": "DS11",
        "dataset_version": "1.0.0",
        "split_version": "1.0.0",
        "target_id": "REF-TARGET001",
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
        "integrity_algorithm": "sha256",
        "publication_policy": "staged_no_overwrite",
        "automatic_model_fallback": False,
        "trusted_local_artifacts_only": True,
        "allow_test_evaluation": False,
        "comparison_report_digest": (
            report["report_digest"]
        ),
        "preprocessing_parameters_digest": (
            parameters["parameters_digest"]
        ),
        "selection": deepcopy(
            report["model_selection"]
        ),
        "runtime_versions": runtime,
        "models": entries,
    }

    def source_guard():

        comparison.require(
            before
            == comparison.snapshot_comparison_sources(),
            "Existing model sources changed.",
        )

        comparison.require(
            comparison_report_record
            == registry.file_record(
                comparison_report_path
            ),
            "Comparison report changed.",
        )

        registry.require(
            registry_config_record
            == registry.file_record(
                registry.CONFIG_PATH
            ),
            "Registry configuration changed.",
        )

        registry.require(
            runtime == registry.current_runtime_versions(),
            "Runtime changed during publication.",
        )

    source_guard()

    return body, source_files, source_guard


def main():

    print("=" * 65)
    print("C4 - REFERENCE MODEL REGISTRY PUBLICATION")
    print("=" * 65)

    try:

        config = registry.load_config()

        destination = (
            registry.REGISTRY_ROOT
            / f"v{config['release_version']}"
        )

        if destination.exists():

            raise FileExistsError(
                f"Registry release already exists: {destination}"
            )

        body, source_files, source_guard = (
            build_publication_plan()
        )

        destination, published = (
            registry.publish_registry(
                registry.REGISTRY_ROOT,
                body,
                source_files,
                source_guard=source_guard,
            )
        )

        print("\nRelease version:", published["release_version"])

        print("Registered models:", len(published["models"]))

        print("Registered files:", len(published["files"]))

        print(
            "Selected reference model:",
            published["selection"]["selected_model_id"],
        )

        print(
            "Registry digest:",
            published["registry_digest"],
        )

        print("Comparison linkage: PASSED")
        print("Preprocessing linkage: PASSED")
        print("Artifact integrity: PASSED")
        print("Source preservation: PASSED")
        print("Staged publication: PASSED")
        print("Automatic fallback: disabled")
        print("New model training: false")
        print("Test predictive evaluation: false")
        print("Clinical assessment: false")
        print("Overall status: PASS_WITH_LIMITATIONS")

        print("\nRegistry release:", destination)

        return 0

    except Exception as error:

        print(
            f"PUBLICATION FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())