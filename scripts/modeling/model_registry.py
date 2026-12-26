from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import shutil

from copy import deepcopy
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory


ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    ROOT_DIR
    / "configs/modeling/reference_registry_config.json"
)

REGISTRY_ROOT = (
    ROOT_DIR
    / "artifacts/modeling/reference_registry"
)

SCHEMA_VERSION = "reference-registry-v1.0.0"

REGISTRY_FILENAME = "registry.json"

MODEL_LAYOUT = {
    "c4-reference-logistic": {
        "format": "json_parameters",
        "model_filename": "model_parameters.json",
        "metadata_filename": "model_parameters.json",
    },
    "c4-reference-random-forest": {
        "format": "joblib",
        "model_filename": "model.joblib",
        "metadata_filename": "model_metadata.json",
    },
    "c4-reference-xgboost": {
        "format": "ubjson",
        "model_filename": "model.ubj",
        "metadata_filename": "model_metadata.json",
    },
    "c4-reference-mlp": {
        "format": "joblib",
        "model_filename": "model.joblib",
        "metadata_filename": "model_metadata.json",
    },
}

SHARED_FILES = (
    "preprocessing/preprocessing_parameters.json",
    "preprocessing/preprocessing_manifest.json",
    "preprocessing/preprocessing_config.json",
    "preprocessing/feature_config.json",
    "preprocessing/target_config.json",
    "comparison/comparison_config.json",
    "comparison/comparison_report.json",
    "runtime/requirements-lock.txt",
    "runtime/registry_config.json",
)

RUNTIME_PACKAGES = (
    "numpy",
    "scikit-learn",
    "scipy",
    "joblib",
    "xgboost",
    "threadpoolctl",
)


def require(condition, message):

    if not condition:

        raise ValueError(message)


def expected_configuration():

    return {
        "config_version": (
            "reference-registry-config-v1.0.0"
        ),
        "registry_schema_version": SCHEMA_VERSION,
        "release_version": "1.0.0",
        "dataset_id": "DS11",
        "dataset_version": "1.0.0",
        "split_version": "1.0.0",
        "target_id": "REF-TARGET001",
        "selection_source": (
            "reports/modeling/"
            "reference_comparison_report.json"
        ),
        "publication_policy": "staged_no_overwrite",
        "integrity_algorithm": "sha256",
        "automatic_model_fallback": False,
        "trusted_local_artifacts_only": True,
        "allow_test_evaluation": False,
        "allow_model_retraining": False,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
    }


def canonical_json(value):

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_digest(value):

    return hashlib.sha256(
        canonical_json(value).encode("utf-8")
    ).hexdigest()


def read_json(path):

    with Path(path).open(
        encoding="utf-8-sig"
    ) as handle:

        return json.load(handle)


def write_json(path, value):

    Path(path).write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )


def load_config(path=CONFIG_PATH):

    config = read_json(path)

    require(
        canonical_json(config)
        == canonical_json(expected_configuration()),
        "Unexpected registry configuration.",
    )

    return config


def valid_digest(value):

    return (
        isinstance(value, str)
        and re.fullmatch(
            r"[0-9a-f]{64}",
            value,
        ) is not None
    )


def valid_version(value):

    return (
        isinstance(value, str)
        and re.fullmatch(
            r"[0-9]+\.[0-9]+\.[0-9]+",
            value,
        ) is not None
    )


def is_link(path):

    path = Path(path)

    junction_check = getattr(
        path,
        "is_junction",
        None,
    )

    return (
        path.is_symlink()
        or (
            junction_check is not None
            and junction_check()
        )
    )


def safe_relative_path(value):

    require(
        isinstance(value, str)
        and bool(value)
        and "\\" not in value
        and ":" not in value,
        "Invalid relative registry path.",
    )

    path = PurePosixPath(value)

    require(
        not path.is_absolute()
        and ".." not in path.parts
        and path.as_posix() == value
        and value != ".",
        "Unsafe relative registry path.",
    )

    return path


def file_record(path):

    path = Path(path)

    require(
        not is_link(path)
        and path.is_file(),
        f"Missing or unsupported file: {path}",
    )

    digest = hashlib.sha256()

    byte_count = 0

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):

            byte_count += len(chunk)

            digest.update(chunk)

    require(
        byte_count > 0,
        f"Empty artifact: {path}",
    )

    require(
        path.stat().st_size == byte_count,
        f"File size changed while reading: {path}",
    )

    return {
        "sha256": digest.hexdigest(),
        "size_bytes": byte_count,
    }


def scan_release_files(release_dir):

    release_dir = Path(release_dir)

    require(
        release_dir.is_dir()
        and not is_link(release_dir),
        "Invalid registry release directory.",
    )

    records = {}

    pending = [release_dir]

    while pending:

        directory = pending.pop()

        for path in directory.iterdir():

            require(
                not is_link(path),
                f"Links are not permitted: {path}",
            )

            if path.is_dir():

                pending.append(path)

                continue

            relative = path.relative_to(
                release_dir
            ).as_posix()

            if relative == REGISTRY_FILENAME:

                continue

            safe_relative_path(relative)

            records[relative] = file_record(path)

    return records


def model_paths(model_id, model_version):

    require(
        model_id in MODEL_LAYOUT,
        f"Unknown model ID: {model_id}",
    )

    require(
        valid_version(model_version),
        "Invalid model version.",
    )

    layout = MODEL_LAYOUT[model_id]

    base = (
        PurePosixPath("models")
        / model_id
        / model_version
    )

    return {
        "model": (
            base / layout["model_filename"]
        ).as_posix(),
        "metadata": (
            base / layout["metadata_filename"]
        ).as_posix(),
        "manifest": (
            base / "model_manifest.json"
        ).as_posix(),
        "configuration": (
            base / "model_config.json"
        ).as_posix(),
        "validation_report": (
            base / "validation_report.json"
        ).as_posix(),
    }


def current_runtime_versions():

    runtime = {
        "python": platform.python_version(),
    }

    for package in RUNTIME_PACKAGES:

        runtime[package] = version(package)

    return runtime


def verify_runtime(registry):

    actual = current_runtime_versions()

    expected = registry["runtime_versions"]

    require(
        actual == expected,
        (
            "Registry runtime mismatch. "
            f"Expected: {expected}; actual: {actual}"
        ),
    )

    return True


def validate_selection(selection, model_ids):

    ranking = selection["ranking"]

    require(
        isinstance(ranking, list)
        and len(ranking) == len(model_ids)
        and set(ranking) == set(model_ids),
        "Invalid model selection ranking.",
    )

    require(
        selection["selected_model_id"] == ranking[0],
        "Selected model does not match ranking.",
    )

    require(
        selection["selection_status"] == "PROVISIONAL"
        and selection["selection_partition"]
        == "validation"
        and selection["primary_metric"] == "roc_auc"
        and selection["secondary_metric"] == "brier_score"
        and selection["final_tie_breaker"] == "model_id"
        and selection["statistical_superiority_established"]
        is False
        and selection["test_evaluation_performed"] is False,
        "Invalid model selection policy.",
    )


def validate_registry_index(registry):

    expected = {
        "registry_schema_version": SCHEMA_VERSION,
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
    }

    for field, value in expected.items():

        require(
            field in registry
            and canonical_json(registry[field])
            == canonical_json(value),
            f"Invalid registry field: {field}",
        )

    require(
        valid_version(registry["release_version"]),
        "Invalid registry release version.",
    )

    require(
        valid_digest(registry["comparison_report_digest"])
        and valid_digest(
            registry["preprocessing_parameters_digest"]
        ),
        "Invalid shared artifact identity.",
    )

    models = registry["models"]

    require(
        set(models) == set(MODEL_LAYOUT),
        "Unexpected registry model inventory.",
    )

    validate_selection(
        registry["selection"],
        models,
    )

    required_files = set(SHARED_FILES)

    for model_id, entry in models.items():

        require(
            entry["model_id"] == model_id
            and valid_version(entry["model_version"]),
            "Invalid model identity.",
        )

        require(
            entry["format"]
            == MODEL_LAYOUT[model_id]["format"],
            "Model artifact format mismatch.",
        )

        require(
            entry["preprocessing_profile"]
            in ("logistic_regression", "random_forest"),
            "Unsupported preprocessing profile.",
        )

        expected_paths = model_paths(
            model_id,
            entry["model_version"],
        )

        require(
            entry["paths"] == expected_paths,
            "Unexpected registry model paths.",
        )

        for field in (
            "model_digest",
            "manifest_digest",
            "validation_report_digest",
        ):

            require(
                valid_digest(entry[field]),
                f"Invalid model identity digest: {field}",
            )

        required_files.update(
            expected_paths.values()
        )

    require(
        set(registry["files"]) == required_files,
        "Registry file inventory mismatch.",
    )

    for relative, record in registry["files"].items():

        safe_relative_path(relative)

        require(
            set(record) == {"sha256", "size_bytes"}
            and valid_digest(record["sha256"])
            and type(record["size_bytes"]) is int
            and record["size_bytes"] > 0,
            "Invalid registry file record.",
        )

    require(
        set(registry["runtime_versions"])
        == {"python", *RUNTIME_PACKAGES},
        "Invalid runtime dependency inventory.",
    )

    return True


def verify_registry_links(
    release_dir,
    registry,
):

    release_dir = Path(release_dir)

    def read(relative):

        safe_relative_path(relative)

        return read_json(
            release_dir / relative
        )

    config = read("runtime/registry_config.json")

    require(
        config["registry_schema_version"]
        == registry["registry_schema_version"]
        and config["release_version"]
        == registry["release_version"]
        and config["dataset_id"] == registry["dataset_id"]
        and config["target_id"] == registry["target_id"]
        and config["allow_test_evaluation"] is False
        and config["allow_model_retraining"] is False
        and config["is_clinical_assessment"] is False,
        "Registry configuration linkage mismatch.",
    )

    parameters = read(
        "preprocessing/preprocessing_parameters.json"
    )

    preprocessing_manifest = read(
        "preprocessing/preprocessing_manifest.json"
    )

    require(
        parameters["parameters_digest"]
        == registry["preprocessing_parameters_digest"]
        == preprocessing_manifest["parameters_digest"],
        "Shared preprocessing identity mismatch.",
    )

    require(
        preprocessing_manifest["fit_partition"] == "train"
        and preprocessing_manifest["data_origin"]
        == "synthetic"
        and preprocessing_manifest["is_clinical_assessment"]
        is False,
        "Invalid preprocessing provenance.",
    )

    comparison = read(
        "comparison/comparison_report.json"
    )

    require(
        comparison["report_digest"]
        == registry["comparison_report_digest"]
        and comparison["dataset_id"] == "DS11"
        and comparison["target_id"] == "REF-TARGET001"
        and comparison["overall_status"]
        == "PASS_WITH_LIMITATIONS",
        "Comparison report linkage mismatch.",
    )

    boundaries = comparison["verification_boundaries"]

    for field in (
        "new_model_training_performed",
        "test_predictive_evaluation_performed",
        "hyperparameter_tuning_performed",
        "clinical_assessment",
    ):

        require(
            boundaries[field] is False,
            f"Incompatible comparison boundary: {field}",
        )

    require(
        comparison["model_selection"]
        == registry["selection"],
        "Model selection linkage mismatch.",
    )

    results = comparison["model_results"]

    require(
        set(results) == set(registry["models"]),
        "Comparison model inventory mismatch.",
    )

    for model_id in results:

        metrics = results[model_id]["metrics"][
            "validation"
        ]

        for metric in ("roc_auc", "brier_score"):

            require(
                type(metrics[metric]) in (int, float)
                and math.isfinite(metrics[metric])
                and 0 <= metrics[metric] <= 1,
                "Invalid selection metric.",
            )

    ranking = sorted(
        results,
        key=lambda model_id: (
            -results[model_id]["metrics"][
                "validation"
            ]["roc_auc"],
            results[model_id]["metrics"][
                "validation"
            ]["brier_score"],
            model_id,
        ),
    )

    require(
        registry["selection"]["ranking"] == ranking,
        "Selection ranking differs from comparison metrics.",
    )

    for model_id, entry in registry["models"].items():

        paths = entry["paths"]

        model_config = read(
            paths["configuration"]
        )

        metadata = read(paths["metadata"])

        manifest = read(paths["manifest"])

        validation_report = read(
            paths["validation_report"]
        )

        for document in (
            model_config,
            metadata,
            manifest,
        ):

            require(
                document["model_id"] == model_id
                and document["model_version"]
                == entry["model_version"],
                "Model configuration or artifact identity mismatch.",
            )

        require(
            model_config["dataset_id"] == "DS11"
            and model_config["target_id"] == "REF-TARGET001"
            and model_config["preprocessing_profile"]
            == entry["preprocessing_profile"]
            and model_config["allow_test_evaluation"] is False
            and model_config["is_clinical_assessment"] is False,
            "Model configuration linkage mismatch.",
        )

        require(
            metadata["model_digest"]
            == manifest["model_digest"]
            == validation_report["model_digest"]
            == results[model_id]["model_digest"]
            == entry["model_digest"],
            "Model digest linkage mismatch.",
        )

        require(
            manifest["manifest_digest"]
            == entry["manifest_digest"]
            and validation_report["report_digest"]
            == entry["validation_report_digest"],
            "Model verification evidence mismatch.",
        )

        require(
            metadata["preprocessing_parameters_digest"]
            == manifest["preprocessing_parameters_digest"]
            == registry["preprocessing_parameters_digest"],
            "Model preprocessing linkage mismatch.",
        )

        require(
            metadata["feature_count"] == 12
            and metadata["feature_names"]
            == parameters["feature_names"]
            and metadata["classes"] == [0, 1]
            and metadata["training_partition"] == "train"
            and metadata["data_origin"] == "synthetic"
            and metadata["is_clinical_assessment"] is False
            and manifest["test_predictive_evaluation_performed"]
            is False,
            "Invalid model research provenance.",
        )

    return True


def verify_registry(
    release_dir,
    expected_registry_digest=None,
):

    release_dir = Path(release_dir)

    require(
        release_dir.is_dir()
        and not is_link(release_dir),
        "Invalid registry release directory.",
    )

    registry_path = (
        release_dir / REGISTRY_FILENAME
    )

    file_record(registry_path)

    registry = read_json(registry_path)

    body = dict(registry)

    digest = body.pop("registry_digest", None)

    require(
        valid_digest(digest)
        and canonical_digest(body) == digest,
        "Registry digest mismatch.",
    )

    if expected_registry_digest is not None:

        require(
            digest == expected_registry_digest,
            "Unexpected pinned registry digest.",
        )

    validate_registry_index(registry)

    actual = scan_release_files(
        release_dir
    )

    require(
        actual == registry["files"],
        "Registry artifact integrity mismatch.",
    )

    verify_registry_links(
        release_dir,
        registry,
    )

    return registry


def publish_registry(
    registry_root,
    body,
    source_files,
    *,
    source_guard=None,
):

    registry_root = Path(registry_root)

    registry = deepcopy(body)

    require(
        "files" not in registry
        and "registry_digest" not in registry,
        "Publication body already contains registry hashes.",
    )

    release_version = registry["release_version"]

    require(
        valid_version(release_version),
        "Invalid publication release version.",
    )

    release_name = f"v{release_version}"

    destination = registry_root / release_name

    registry_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    require(
        not is_link(registry_root),
        "Invalid registry root.",
    )

    if destination.exists() or is_link(destination):

        raise FileExistsError(
            f"Registry release already exists: {destination}"
        )

    lock = registry_root / f".{release_name}.lock"

    # Exclusive cooperative publisher lock.
    lock.mkdir(exist_ok=False)

    try:

        if source_guard is not None:

            source_guard()

        sources = {}

        for relative, source in source_files.items():

            safe_relative_path(relative)

            require(
                relative != REGISTRY_FILENAME,
                "Registry index must be generated.",
            )

            sources[relative] = Path(source)

        source_before = {
            relative: file_record(path)
            for relative, path in sources.items()
        }

        registry["files"] = source_before

        registry["registry_digest"] = canonical_digest(
            registry
        )

        validate_registry_index(registry)

        with TemporaryDirectory(
            prefix=f".{release_name}-staging-",
            dir=registry_root,
        ) as temp:

            stage = Path(temp) / "release"

            stage.mkdir()

            for relative, source in sources.items():

                target = stage / relative

                target.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                shutil.copyfile(
                    source,
                    target,
                )

                require(
                    file_record(target)
                    == source_before[relative],
                    f"Copied artifact mismatch: {relative}",
                )

            write_json(
                stage / REGISTRY_FILENAME,
                registry,
            )

            verify_registry(
                stage,
                registry["registry_digest"],
            )

            require(
                source_before == {
                    relative: file_record(path)
                    for relative, path in sources.items()
                },
                "Source artifacts changed during publication.",
            )

            if source_guard is not None:

                source_guard()

            if destination.exists() or is_link(destination):

                raise FileExistsError(
                    f"Registry release already exists: {destination}"
                )

            # Publish the verified directory on the same
            # filesystem. No in-place partial output.
            stage.rename(destination)

        return destination, registry

    finally:

        lock.rmdir()


def resolved_entry(
    release_dir,
    registry,
    model_id,
    model_version,
):

    require(
        model_id in registry["models"],
        f"Unregistered model: {model_id}",
    )

    entry = registry["models"][model_id]

    require(
        model_version == entry["model_version"],
        f"Unregistered model version: {model_version}",
    )

    release_dir = Path(release_dir).resolve()

    return {
        "model_id": model_id,
        "model_version": model_version,
        "format": entry["format"],
        "preprocessing_profile": (
            entry["preprocessing_profile"]
        ),
        "model_digest": entry["model_digest"],
        "registry_digest": registry["registry_digest"],
        "paths": {
            name: release_dir / relative
            for name, relative in entry["paths"].items()
        },
        "preprocessing_parameters_path": (
            release_dir
            / "preprocessing/preprocessing_parameters.json"
        ),
    }


def resolve_model(
    release_dir,
    model_id,
    model_version,
    expected_registry_digest=None,
):

    registry = verify_registry(
        release_dir,
        expected_registry_digest,
    )

    verify_runtime(registry)

    return resolved_entry(
        release_dir,
        registry,
        model_id,
        model_version,
    )


def resolve_selected_model(
    release_dir,
    expected_registry_digest=None,
):

    registry = verify_registry(
        release_dir,
        expected_registry_digest,
    )

    verify_runtime(registry)

    model_id = registry["selection"][
        "selected_model_id"
    ]

    model_version = registry["models"][
        model_id
    ]["model_version"]

    return resolved_entry(
        release_dir,
        registry,
        model_id,
        model_version,
    )