import sys

from copy import deepcopy
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts/modeling"),
)

import model_registry as registry

from validate_reference_registry import (
    assess_registry,
    render_markdown,
    write_reports,
)


def digest(value):

    return registry.canonical_digest(value)


@pytest.fixture
def publication_plan(tmp_path):

    source_root = tmp_path / "sources"

    source_root.mkdir()

    sources = {}

    def add_json(relative, document):

        path = source_root / relative

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        registry.write_json(
            path,
            document,
        )

        sources[relative] = path

    def add_bytes(relative, content):

        path = source_root / relative

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_bytes(content)

        sources[relative] = path

    preprocessing_digest = digest(
        "synthetic-preprocessor"
    )

    feature_names = [
        f"feature_{index}"
        for index in range(12)
    ]

    model_ids = list(registry.MODEL_LAYOUT)

    selection = {
        "selection_status": "PROVISIONAL",
        "selection_partition": "validation",
        "primary_metric": "roc_auc",
        "secondary_metric": "brier_score",
        "final_tie_breaker": "model_id",
        "ranking": model_ids,
        "selected_model_id": model_ids[0],
        "statistical_superiority_established": False,
        "test_evaluation_performed": False,
    }

    add_json(
        "preprocessing/preprocessing_parameters.json",
        {
            "parameters_digest": preprocessing_digest,
            "feature_names": feature_names,
        },
    )

    add_json(
        "preprocessing/preprocessing_manifest.json",
        {
            "parameters_digest": preprocessing_digest,
            "fit_partition": "train",
            "data_origin": "synthetic",
            "is_clinical_assessment": False,
        },
    )

    for relative in (
        "preprocessing/preprocessing_config.json",
        "preprocessing/feature_config.json",
        "preprocessing/target_config.json",
        "comparison/comparison_config.json",
    ):

        add_json(
            relative,
            {"fixture": True},
        )

    add_json(
        "runtime/registry_config.json",
        registry.expected_configuration(),
    )

    add_bytes(
        "runtime/requirements-lock.txt",
        b"# Synthetic fixture\n",
    )

    entries = {}

    results = {}

    for index, model_id in enumerate(model_ids):

        model_version = "1.0.0"

        profile = (
            "logistic_regression"
            if model_id in (
                "c4-reference-logistic",
                "c4-reference-mlp",
            )
            else "random_forest"
        )

        paths = registry.model_paths(
            model_id,
            model_version,
        )

        model_digest = digest(
            {"fixture_model": model_id}
        )

        manifest_digest = digest(
            {"fixture_manifest": model_id}
        )

        report_digest = digest(
            {"fixture_report": model_id}
        )

        metadata = {
            "model_id": model_id,
            "model_version": model_version,
            "model_digest": model_digest,
            "preprocessing_parameters_digest": (
                preprocessing_digest
            ),
            "feature_names": feature_names,
            "feature_count": 12,
            "classes": [0, 1],
            "training_partition": "train",
            "data_origin": "synthetic",
            "is_clinical_assessment": False,
        }

        add_json(
            paths["metadata"],
            metadata,
        )

        if paths["model"] != paths["metadata"]:

            add_bytes(
                paths["model"],
                b"Synthetic non-executable model fixture",
            )

        add_json(
            paths["manifest"],
            {
                "model_id": model_id,
                "model_version": model_version,
                "model_digest": model_digest,
                "manifest_digest": manifest_digest,
                "preprocessing_parameters_digest": (
                    preprocessing_digest
                ),
                "test_predictive_evaluation_performed": False,
            },
        )

        add_json(
            paths["configuration"],
            {
                "model_id": model_id,
                "model_version": model_version,
                "dataset_id": "DS11",
                "target_id": "REF-TARGET001",
                "preprocessing_profile": profile,
                "allow_test_evaluation": False,
                "is_clinical_assessment": False,
            },
        )

        add_json(
            paths["validation_report"],
            {
                "model_digest": model_digest,
                "report_digest": report_digest,
            },
        )

        entries[model_id] = {
            "model_id": model_id,
            "model_version": model_version,
            "format": registry.MODEL_LAYOUT[
                model_id
            ]["format"],
            "preprocessing_profile": profile,
            "model_digest": model_digest,
            "manifest_digest": manifest_digest,
            "validation_report_digest": report_digest,
            "paths": paths,
        }

        results[model_id] = {
            "model_digest": model_digest,
            "metrics": {
                "validation": {
                    "roc_auc": 0.90 - index * 0.05,
                    "brier_score": 0.10 + index * 0.01,
                },
            },
        }

    comparison_digest = digest(
        "synthetic-comparison"
    )

    add_json(
        "comparison/comparison_report.json",
        {
            "report_digest": comparison_digest,
            "dataset_id": "DS11",
            "target_id": "REF-TARGET001",
            "overall_status": "PASS_WITH_LIMITATIONS",
            "model_selection": selection,
            "model_results": results,
            "verification_boundaries": {
                "new_model_training_performed": False,
                "test_predictive_evaluation_performed": False,
                "hyperparameter_tuning_performed": False,
                "clinical_assessment": False,
            },
        },
    )

    body = {
        "registry_schema_version": registry.SCHEMA_VERSION,
        "release_version": "1.0.0",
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
        "comparison_report_digest": comparison_digest,
        "preprocessing_parameters_digest": (
            preprocessing_digest
        ),
        "selection": selection,
        "runtime_versions": (
            registry.current_runtime_versions()
        ),
        "models": entries,
    }

    return body, sources


@pytest.fixture
def published(
    tmp_path,
    publication_plan,
):

    body, sources = publication_plan

    return registry.publish_registry(
        tmp_path / "registry",
        body,
        sources,
    )


def rewrite_index(release_dir, document):

    updated = deepcopy(document)

    updated.pop("registry_digest", None)

    updated["registry_digest"] = digest(updated)

    registry.write_json(
        release_dir / "registry.json",
        updated,
    )

    return updated


def test_configuration():

    assert (
        registry.load_config()
        == registry.expected_configuration()
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("allow_test_evaluation", True),
        ("allow_model_retraining", True),
        ("automatic_model_fallback", True),
        ("trusted_local_artifacts_only", False),
        ("is_clinical_assessment", True),
        ("release_version", "invalid"),
    ],
)
def test_invalid_configuration(
    tmp_path,
    field,
    value,
):

    config = registry.expected_configuration()

    config[field] = value

    path = tmp_path / "config.json"

    registry.write_json(path, config)

    with pytest.raises(ValueError):

        registry.load_config(path)


@pytest.mark.parametrize(
    "value",
    [
        "../etc/model",
        "models/../../file",
        "/absolute/model",
        "C:/absolute/model",
        "models\\model.joblib",
        ".",
        "",
        "models//model",
    ],
)
def test_unsafe_relative_path(value):

    with pytest.raises(ValueError):

        registry.safe_relative_path(value)


def test_canonical_digest_determinism():

    assert digest(
        {"a": 1, "b": 2}
    ) == digest(
        {"b": 2, "a": 1}
    )


def test_valid_release(published):

    release, document = published

    assert registry.verify_registry(
        release
    ) == document


def test_release_version(published):

    release, document = published

    assert release.name == "v1.0.0"

    assert document["release_version"] == "1.0.0"


def test_model_inventory(published):

    _, document = published

    assert set(document["models"]) == set(
        registry.MODEL_LAYOUT
    )


def test_file_inventory(published):

    release, document = published

    assert registry.scan_release_files(
        release
    ) == document["files"]

    assert len(document["files"]) == 28


def test_registry_digest(published):

    _, document = published

    body = dict(document)

    expected = body.pop("registry_digest")

    assert digest(body) == expected


def test_registry_digest_pinning(published):

    release, document = published

    assert registry.verify_registry(
        release,
        document["registry_digest"],
    ) == document


def test_incorrect_registry_pin_rejected(published):

    release, _ = published

    with pytest.raises(
        ValueError,
        match="pinned registry digest",
    ):

        registry.verify_registry(
            release,
            "0" * 64,
        )


def test_selected_model_resolution(published):

    release, _ = published

    result = registry.resolve_selected_model(
        release
    )

    assert result["model_id"] == (
        "c4-reference-logistic"
    )

    assert result["model_version"] == "1.0.0"

    assert result["paths"]["model"].is_file()


@pytest.mark.parametrize(
    "model_id",
    registry.MODEL_LAYOUT,
)
def test_explicit_model_resolution(
    published,
    model_id,
):

    release, _ = published

    result = registry.resolve_model(
        release,
        model_id,
        "1.0.0",
    )

    assert result["model_id"] == model_id

    assert result["format"] == registry.MODEL_LAYOUT[
        model_id
    ]["format"]

    assert result[
        "preprocessing_parameters_path"
    ].is_file()


def test_unknown_model_rejected(published):

    release, _ = published

    with pytest.raises(
        ValueError,
        match="Unregistered model",
    ):

        registry.resolve_model(
            release,
            "unknown-model",
            "1.0.0",
        )


def test_unknown_model_version_rejected(published):

    release, _ = published

    with pytest.raises(
        ValueError,
        match="Unregistered model version",
    ):

        registry.resolve_model(
            release,
            "c4-reference-logistic",
            "2.0.0",
        )


def test_corrupted_artifact_rejected(published):

    release, document = published

    relative = document["models"][
        "c4-reference-random-forest"
    ]["paths"]["model"]

    with (release / relative).open("ab") as handle:

        handle.write(b"CORRUPTED")

    with pytest.raises(
        ValueError,
        match="artifact integrity mismatch",
    ):

        registry.verify_registry(release)


def test_missing_artifact_rejected(published):

    release, document = published

    relative = next(iter(document["files"]))

    (release / relative).unlink()

    with pytest.raises(ValueError):

        registry.verify_registry(release)


def test_empty_artifact_rejected(published):

    release, document = published

    relative = next(iter(document["files"]))

    (release / relative).write_bytes(b"")

    with pytest.raises(
        ValueError,
        match="Empty artifact",
    ):

        registry.verify_registry(release)


def test_unexpected_artifact_rejected(published):

    release, _ = published

    (release / "unexpected.txt").write_text(
        "unexpected",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="artifact integrity mismatch",
    ):

        registry.verify_registry(release)


def test_mutated_index_rejected(published):

    release, document = published

    changed = deepcopy(document)

    changed["release_version"] = "2.0.0"

    registry.write_json(
        release / "registry.json",
        changed,
    )

    with pytest.raises(
        ValueError,
        match="Registry digest mismatch",
    ):

        registry.verify_registry(release)


def test_rehashed_unsafe_model_path_rejected(
    published,
):

    release, document = published

    changed = deepcopy(document)

    changed["models"][
        "c4-reference-logistic"
    ]["paths"]["model"] = "../outside.json"

    rewrite_index(release, changed)

    with pytest.raises(ValueError):

        registry.verify_registry(release)


def test_rehashed_selection_tampering_rejected(
    published,
):

    release, document = published

    changed = deepcopy(document)

    changed["selection"]["ranking"].reverse()

    changed["selection"]["selected_model_id"] = (
        changed["selection"]["ranking"][0]
    )

    rewrite_index(release, changed)

    with pytest.raises(
        ValueError,
        match="selection linkage mismatch",
    ):

        registry.verify_registry(release)


def test_rehashed_clinical_claim_rejected(
    published,
):

    release, document = published

    changed = deepcopy(document)

    changed["is_clinical_assessment"] = True

    rewrite_index(release, changed)

    with pytest.raises(ValueError):

        registry.verify_registry(release)


def test_runtime_compatibility(published):

    _, document = published

    assert registry.verify_runtime(document)


def test_runtime_mismatch_rejected(
    published,
    monkeypatch,
):

    release, document = published

    changed = dict(
        document["runtime_versions"]
    )

    changed["python"] = "0.0.0"

    monkeypatch.setattr(
        registry,
        "current_runtime_versions",
        lambda: changed,
    )

    with pytest.raises(
        ValueError,
        match="runtime mismatch",
    ):

        registry.resolve_selected_model(release)


def test_existing_release_not_overwritten(
    published,
    publication_plan,
):

    release, document = published

    body, sources = publication_plan

    with pytest.raises(FileExistsError):

        registry.publish_registry(
            release.parent,
            body,
            sources,
        )

    assert registry.verify_registry(
        release
    ) == document


def test_existing_publication_lock_rejected(
    tmp_path,
    publication_plan,
):

    body, sources = publication_plan

    root = tmp_path / "locked_registry"

    root.mkdir()

    lock = root / ".v1.0.0.lock"

    lock.mkdir()

    with pytest.raises(FileExistsError):

        registry.publish_registry(
            root,
            body,
            sources,
        )

    assert lock.exists()

    assert not (root / "v1.0.0").exists()


def test_failed_copy_no_partial_release(
    tmp_path,
    publication_plan,
    monkeypatch,
):

    body, sources = publication_plan

    root = tmp_path / "failed_registry"

    def failed_copy(source, destination):

        Path(destination).write_bytes(b"")

        raise OSError("Simulated copy failure")

    monkeypatch.setattr(
        registry.shutil,
        "copyfile",
        failed_copy,
    )

    with pytest.raises(
        OSError,
        match="Simulated copy failure",
    ):

        registry.publish_registry(
            root,
            body,
            sources,
        )

    assert not (root / "v1.0.0").exists()

    assert list(root.iterdir()) == []


def test_source_guard_failure_no_publication(
    tmp_path,
    publication_plan,
):

    body, sources = publication_plan

    root = tmp_path / "guarded_registry"

    calls = 0

    def guard():

        nonlocal calls

        calls += 1

        if calls == 2:

            raise ValueError(
                "Simulated source mutation"
            )

    with pytest.raises(
        ValueError,
        match="Simulated source mutation",
    ):

        registry.publish_registry(
            root,
            body,
            sources,
            source_guard=guard,
        )

    assert not (root / "v1.0.0").exists()

    assert list(root.iterdir()) == []


def test_source_preservation(
    publication_plan,
    tmp_path,
):

    body, sources = publication_plan

    before = {
        name: registry.file_record(path)
        for name, path in sources.items()
    }

    registry.publish_registry(
        tmp_path / "preservation_registry",
        body,
        sources,
    )

    assert before == {
        name: registry.file_record(path)
        for name, path in sources.items()
    }


def test_offline_artifact_resolution(
    publication_plan,
    published,
):

    _, sources = publication_plan

    release, document = published

    # Delete only temporary test source fixtures.
    for source in set(sources.values()):

        source.unlink()

    assert registry.verify_registry(
        release,
        document["registry_digest"],
    ) == document

    assert registry.resolve_selected_model(
        release
    )["paths"]["model"].is_file()


def test_validation_report(published):

    release, document = published

    report = assess_registry(
        release,
        document["registry_digest"],
    )

    assert report["overall_status"] == (
        "PASS_WITH_LIMITATIONS"
    )

    assert report["registered_model_count"] == 4

    assert report["registered_file_count"] == 28

    assert report["offline_resolution"] == "PASS"

    boundaries = report["verification_boundaries"]

    assert boundaries["prediction_execution_performed"] is False

    assert boundaries["model_deserialization_performed"] is False

    assert boundaries["clinical_assessment"] is False


def test_validation_report_preservation(published):

    release, document = published

    assess_registry(release)

    assert registry.verify_registry(
        release
    ) == document


def test_report_writing(
    published,
    tmp_path,
):

    release, _ = published

    report = assess_registry(release)

    json_path, markdown_path = write_reports(
        report,
        tmp_path / "reports",
    )

    assert registry.read_json(
        json_path
    ) == report

    assert markdown_path.read_text(
        encoding="utf-8"
    ) == render_markdown(report)