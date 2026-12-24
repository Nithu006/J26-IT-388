
from __future__ import annotations

import json
import sys

from pathlib import Path

import numpy as np
import sklearn

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

import reference_features as rf
import reference_target as rt

from reference_split import (
    ROOT_DIR,
    BENCHMARK_DIR,
    OUTPUT_DIR as SPLIT_DIR,
    ASSIGNMENT_FILES,
    PARTITIONS,
    load_benchmark,
    snapshot_benchmark,
    stable_digest,
    canonical_json,
    file_digest,
    read_json,
    read_jsonl,
    write_json,
    require,
)

from validate_reference_split import (
    assess_split,
    unique_index,
)


CONFIG_PATH = (
    ROOT_DIR
    / "configs/modeling/reference_preprocessing_config.json"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "artifacts/modeling/reference_preprocessing"
)

CONFIG_VERSION = "reference-preprocessing-v1.0.0"

PROFILES = (
    "logistic_regression",
    "random_forest",
)

EXPECTED_COUNTS = {
    "train": 2453,
    "validation": 522,
    "test": 527,
}

EXPECTED_PARTICIPANTS = {
    "train": 210,
    "validation": 45,
    "test": 45,
}


def load_config(path=CONFIG_PATH):

    with Path(path).open(
        encoding="utf-8-sig"
    ) as handle:

        return json.load(handle)


def expected_configuration():

    return {
        "config_version": CONFIG_VERSION,
        "preprocessing_id": "c4-reference-preprocessor",
        "preprocessing_version": "1.0.0",
        "dataset_id": "DS11",
        "dataset_version": "1.0.0",
        "split_version": "1.0.0",
        "feature_schema_id": "c4-reference-features",
        "feature_schema_version": "1.0.0",
        "target_id": "REF-TARGET001",
        "fit_partition": "train",
        "transform_partitions": [
            "train",
            "validation",
            "test",
        ],
        "imputation_strategy": "median",
        "profiles": {
            "logistic_regression": {
                "scaling": "standard",
            },
            "random_forest": {
                "scaling": "none",
            },
        },
        "include_missingness_indicators": False,
        "preserve_original_availability_mask": True,
        "exclude_all_missing_observations": True,
        "reject_all_missing_training_feature": True,
        "allow_held_out_fit": False,
        "allow_unknown_features": False,
        "allow_nonfinite_output": False,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
    }


def validate_config(config):

    try:

        if canonical_json(config) != canonical_json(
            expected_configuration()
        ):

            return [
                "Unexpected preprocessing configuration."
            ]

    except (TypeError, ValueError):

        return ["Invalid preprocessing configuration."]

    return []


def require_valid_config(config):

    errors = validate_config(config)

    if errors:

        raise ValueError("; ".join(errors))


def snapshot_sources(
    benchmark_dir=BENCHMARK_DIR,
    split_dir=SPLIT_DIR,
):

    split_dir = Path(split_dir)

    return {
        "benchmark": snapshot_benchmark(
            benchmark_dir
        ),
        "partitions": {
            name: file_digest(split_dir / name)
            for name in (
                *ASSIGNMENT_FILES,
                "split_manifest.json",
            )
        },
        "configuration": {
            "preprocessing": file_digest(CONFIG_PATH),
            "features": file_digest(rf.CONFIG_PATH),
            "target": file_digest(rt.CONFIG_PATH),
        },
    }


def build_partition_rows(records, assignments):

    feature_config = rf.load_config()

    target_config = rt.load_config()

    feature_names = rf.get_feature_order(
        feature_config
    )

    participants = unique_index(
        records["participants.jsonl"],
        "participant_id",
    )

    features = unique_index(
        records["feature_records.jsonl"],
        "observation_id",
    )

    labels = unique_index(
        records["label_records.jsonl"],
        "observation_id",
    )

    participant_assignments = unique_index(
        assignments["participant_assignments.jsonl"],
        "participant_id",
    )

    observation_assignments = unique_index(
        assignments["observation_assignments.jsonl"],
        "observation_id",
    )

    require(
        set(participants)
        == set(participant_assignments),
        "Participant coverage mismatch.",
    )

    require(
        set(features)
        == set(labels)
        == set(observation_assignments),
        "Observation coverage mismatch.",
    )

    result = {
        partition: []
        for partition in PARTITIONS
    }

    excluded = {
        partition: []
        for partition in PARTITIONS
    }

    for observation_id in sorted(features):

        feature = features[observation_id]

        label = labels[observation_id]

        assignment = observation_assignments[
            observation_id
        ]

        participant_id = feature["participant_id"]

        require(
            participant_id in participants,
            "Unknown participant.",
        )

        require(
            participant_id
            == label["participant_id"]
            == assignment["participant_id"],
            "Participant alignment mismatch.",
        )

        partition = assignment["partition"]

        require(
            partition in PARTITIONS,
            "Invalid partition.",
        )

        require(
            participant_assignments[
                participant_id
            ]["partition"] == partition,
            "Participant partition mismatch.",
        )

        require(
            not rt.validate_label_record(
                label,
                target_config,
            ),
            "Invalid label record.",
        )

        vector = rf.build_ordered_vector(
            feature["feature_values"],
            feature_config,
        )

        require(
            vector["feature_names"] == feature_names,
            "Feature order mismatch.",
        )

        require(
            vector["input_status"]
            == feature["input_status"],
            "Feature input status mismatch.",
        )

        eligible = (
            vector["input_status"] == "available"
        )

        require(
            type(assignment["supervised_eligible"])
            is bool
            and assignment["supervised_eligible"]
            == eligible,
            "Eligibility mismatch.",
        )

        if not eligible:

            excluded[partition].append(
                observation_id
            )

            continue

        require(
            type(label["label_value"]) is int
            and label["label_value"] in (0, 1),
            "Invalid supervised label.",
        )

        result[partition].append({
            "observation_id": observation_id,
            "participant_id": participant_id,
            "partition": partition,
            "language": participants[
                participant_id
            ]["language"],
            "feature_values": dict(
                feature["feature_values"]
            ),
            "availability_mask": list(
                vector["availability_mask"]
            ),
            "label": label["label_value"],
        })

    for partition in PARTITIONS:

        require(
            len(result[partition])
            == EXPECTED_COUNTS[partition],
            f"Unexpected eligible count: {partition}",
        )

    return result, excluded


def load_verified_partitions(
    benchmark_dir=BENCHMARK_DIR,
    split_dir=SPLIT_DIR,
):

    split_dir = Path(split_dir)

    before = snapshot_sources(
        benchmark_dir,
        split_dir,
    )

    report = assess_split(
        split_dir,
        benchmark_dir,
    )

    require(
        report["overall_status"]
        == "PASS_WITH_LIMITATIONS",
        "Partition validation gate failed.",
    )

    records = load_benchmark(benchmark_dir)

    assignments = {
        name: read_jsonl(split_dir / name)
        for name in ASSIGNMENT_FILES
    }

    rows, excluded = build_partition_rows(
        records,
        assignments,
    )

    require(
        before == snapshot_sources(
            benchmark_dir,
            split_dir,
        ),
        "Source files changed during loading.",
    )

    return rows, excluded


def rows_to_matrix(rows):

    feature_config = rf.load_config()

    feature_names = rf.get_feature_order(
        feature_config
    )

    require(
        bool(rows),
        "Empty observation collection.",
    )

    matrix = []

    masks = []

    seen_ids = set()

    for row in rows:

        observation_id = row["observation_id"]

        require(
            observation_id not in seen_ids,
            "Duplicate observation.",
        )

        seen_ids.add(observation_id)

        vector = rf.build_ordered_vector(
            row["feature_values"],
            feature_config,
        )

        require(
            vector["feature_names"] == feature_names,
            "Feature order mismatch.",
        )

        require(
            vector["input_status"] == "available",
            "All-missing observation is not eligible.",
        )

        require(
            vector["availability_mask"]
            == row["availability_mask"],
            "Availability mask mismatch.",
        )

        matrix.append([
            np.nan if value is None else value
            for value in vector["values"]
        ])

        masks.append(
            vector["availability_mask"]
        )

    return (
        np.asarray(matrix, dtype=np.float64),
        np.asarray(masks, dtype=np.int8),
    )


def fit_source_digest(rows):

    # Labels and language metadata do not influence
    # the preprocessing fit-source digest.

    ordered = sorted(
        rows,
        key=lambda row: row["observation_id"],
    )

    return stable_digest([
        {
            "observation_id": row["observation_id"],
            "participant_id": row["participant_id"],
            "feature_values": row["feature_values"],
        }
        for row in ordered
    ])


def _fit_training_rows(rows, config):

    # Internal numerical fitting function.
    # Public workflow must use fit_from_partitions.

    require_valid_config(config)

    require(
        len(rows) == EXPECTED_COUNTS["train"],
        "Unexpected training row count.",
    )

    require(
        all(
            row["partition"] == "train"
            for row in rows
        ),
        "Non-training row supplied for fitting.",
    )

    rows = sorted(
        rows,
        key=lambda row: row["observation_id"],
    )

    matrix, masks = rows_to_matrix(rows)

    require(
        not np.isnan(matrix).all(axis=0).any(),
        "A training feature is entirely missing.",
    )

    imputer = SimpleImputer(
        strategy="median"
    )

    imputed = imputer.fit_transform(matrix)

    scaler = StandardScaler()

    scaler.fit(imputed)

    require(
        np.isfinite(imputed).all(),
        "Nonfinite imputed training values.",
    )

    parameters = {
        "preprocessing_id": config[
            "preprocessing_id"
        ],
        "preprocessing_version": config[
            "preprocessing_version"
        ],
        "feature_schema_id": config[
            "feature_schema_id"
        ],
        "feature_schema_version": config[
            "feature_schema_version"
        ],
        "feature_names": rf.get_feature_order(),
        "feature_count": matrix.shape[1],
        "fit_partition": "train",
        "fit_observation_count": len(rows),
        "fit_participant_count": len({
            row["participant_id"]
            for row in rows
        }),
        "fit_source_digest": fit_source_digest(rows),
        "imputation_strategy": "median",
        "imputation_medians": (
            imputer.statistics_.tolist()
        ),
        "training_observed_counts": (
            masks.sum(axis=0).tolist()
        ),
        "training_missing_counts": (
            (1 - masks).sum(axis=0).tolist()
        ),
        "scaling_mean": scaler.mean_.tolist(),
        "scaling_variance": scaler.var_.tolist(),
        "scaling_scale": scaler.scale_.tolist(),
        "profiles": config["profiles"],
        "include_missingness_indicators": False,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
        "library_versions": {
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }

    parameters["parameters_digest"] = stable_digest(
        parameters
    )

    validate_parameters(parameters)

    return parameters


def fit_from_partitions(
    partitions,
    split_dir=SPLIT_DIR,
    config=None,
):

    if config is None:

        config = load_config()

    require_valid_config(config)

    require(
        set(partitions) == set(PARTITIONS),
        "Unexpected partition inventory.",
    )

    split_dir = Path(split_dir)

    manifest = read_json(
        split_dir / "split_manifest.json"
    )

    body = dict(manifest)

    digest = body.pop("manifest_digest", None)

    require(
        stable_digest(body) == digest,
        "Invalid split manifest digest.",
    )

    for filename in ASSIGNMENT_FILES:

        require(
            file_digest(split_dir / filename)
            == manifest[
                "assignment_file_digests"
            ][filename],
            "Partition assignment digest mismatch.",
        )

    assignments = unique_index(
        read_jsonl(
            split_dir
            / "observation_assignments.jsonl"
        ),
        "observation_id",
    )

    expected_ids = {
        observation_id
        for observation_id, assignment
        in assignments.items()
        if assignment["partition"] == "train"
        and assignment["supervised_eligible"]
    }

    training_rows = partitions["train"]

    require(
        {
            row["observation_id"]
            for row in training_rows
        } == expected_ids,
        "Training membership mismatch.",
    )

    for row in training_rows:

        assignment = assignments[
            row["observation_id"]
        ]

        require(
            row["participant_id"]
            == assignment["participant_id"],
            "Training participant mismatch.",
        )

    return _fit_training_rows(
        training_rows,
        config,
    )


def validate_parameters(parameters):

    body = dict(parameters)

    digest = body.pop(
        "parameters_digest",
        None,
    )

    require(
        stable_digest(body) == digest,
        "Parameter digest mismatch.",
    )

    require(
        parameters["feature_names"]
        == rf.get_feature_order(),
        "Parameter feature order mismatch.",
    )

    require(
        parameters["feature_count"] == 12,
        "Unexpected feature count.",
    )

    require(
        parameters["fit_partition"] == "train",
        "Invalid parameter fit source.",
    )

    require(
        parameters["fit_observation_count"]
        == EXPECTED_COUNTS["train"],
        "Invalid fit observation count.",
    )

    require(
        parameters["fit_participant_count"]
        == EXPECTED_PARTICIPANTS["train"],
        "Invalid fit participant count.",
    )

    require(
        parameters["preprocessing_id"]
        == "c4-reference-preprocessor"
        and parameters["preprocessing_version"]
        == "1.0.0",
        "Unsupported preprocessing version.",
    )

    require(
        parameters["feature_schema_id"]
        == "c4-reference-features"
        and parameters["feature_schema_version"]
        == "1.0.0",
        "Unsupported feature schema.",
    )

    require(
        parameters["profiles"]
        == expected_configuration()["profiles"],
        "Invalid preprocessing profiles.",
    )

    require(
        parameters["imputation_strategy"] == "median"
        and parameters[
            "include_missingness_indicators"
        ] is False,
        "Invalid preprocessing policy.",
    )

    require(
        parameters["data_origin"] == "synthetic"
        and parameters["is_clinical_assessment"]
        is False,
        "Invalid research boundary.",
    )

    for field in (
        "imputation_medians",
        "scaling_mean",
        "scaling_variance",
        "scaling_scale",
    ):

        values = np.asarray(
            parameters[field],
            dtype=np.float64,
        )

        require(
            values.shape == (12,)
            and np.isfinite(values).all(),
            f"Invalid parameter vector: {field}",
        )

    require(
        np.all(
            np.asarray(
                parameters["scaling_scale"]
            ) > 0
        ),
        "Invalid scaling denominator.",
    )

    require(
        np.all(
            np.asarray(
                parameters["scaling_variance"]
            ) >= 0
        ),
        "Invalid training variance.",
    )

    for observed, missing in zip(
        parameters["training_observed_counts"],
        parameters["training_missing_counts"],
        strict=True,
    ):

        require(
            type(observed) is int
            and type(missing) is int
            and observed > 0
            and missing >= 0
            and observed + missing
            == EXPECTED_COUNTS["train"],
            "Invalid feature availability counts.",
        )


def transform_rows(
    rows,
    parameters,
    profile,
):

    validate_parameters(parameters)

    require(
        profile in PROFILES,
        "Unsupported preprocessing profile.",
    )

    matrix, masks = rows_to_matrix(rows)

    medians = np.asarray(
        parameters["imputation_medians"],
        dtype=np.float64,
    )

    transformed = np.where(
        np.isnan(matrix),
        medians,
        matrix,
    )

    if profile == "logistic_regression":

        mean = np.asarray(
            parameters["scaling_mean"]
        )

        scale = np.asarray(
            parameters["scaling_scale"]
        )

        transformed = (
            transformed - mean
        ) / scale

    require(
        transformed.shape == (len(rows), 12),
        "Unexpected transformed matrix shape.",
    )

    require(
        np.isfinite(transformed).all(),
        "Nonfinite transformed output.",
    )

    return {
        "profile": profile,
        "feature_names": list(
            parameters["feature_names"]
        ),
        "observation_ids": [
            row["observation_id"]
            for row in rows
        ],
        "participant_ids": [
            row["participant_id"]
            for row in rows
        ],
        "languages": [
            row["language"]
            for row in rows
        ],
        "X": transformed,
        "y": np.asarray([
            row["label"]
            for row in rows
        ], dtype=np.int64),
        "availability_mask": masks,
        "parameters_digest": parameters[
            "parameters_digest"
        ],
    }


def write_preprocessing(
    output_dir=OUTPUT_DIR,
    benchmark_dir=BENCHMARK_DIR,
    split_dir=SPLIT_DIR,
):

    output_dir = Path(output_dir)

    if output_dir.exists():

        raise FileExistsError(
            f"Preprocessing directory already exists: "
            f"{output_dir}"
        )

    config = load_config()

    before = snapshot_sources(
        benchmark_dir,
        split_dir,
    )

    partitions, excluded = load_verified_partitions(
        benchmark_dir,
        split_dir,
    )

    parameters = fit_from_partitions(
        partitions,
        split_dir,
        config,
    )

    for profile in PROFILES:

        for partition in PARTITIONS:

            transform_rows(
                partitions[partition],
                parameters,
                profile,
            )

    require(
        before == snapshot_sources(
            benchmark_dir,
            split_dir,
        ),
        "Source files changed during preprocessing.",
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    parameter_path = (
        output_dir
        / "preprocessing_parameters.json"
    )

    write_json(
        parameter_path,
        parameters,
    )

    manifest = {
        "dataset_id": "DS11",
        "dataset_version": "1.0.0",
        "split_version": "1.0.0",
        "preprocessing_version": "1.0.0",
        "configuration_digest": stable_digest(config),
        "source_digests": before,
        "parameters_digest": parameters[
            "parameters_digest"
        ],
        "parameters_file_digest": file_digest(
            parameter_path
        ),
        "eligible_counts": {
            partition: len(partitions[partition])
            for partition in PARTITIONS
        },
        "excluded_counts": {
            partition: len(excluded[partition])
            for partition in PARTITIONS
        },
        "fit_partition": "train",
        "preprocessing_fitted": True,
        "model_training_performed": False,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
    }

    manifest["manifest_digest"] = stable_digest(
        manifest
    )

    write_json(
        output_dir
        / "preprocessing_manifest.json",
        manifest,
    )

    return manifest


def main():

    print("=" * 65)
    print("C4 - TRAINING-ONLY PREPROCESSING")
    print("=" * 65)

    try:

        manifest = write_preprocessing()

        print("Preprocessing fit: PASSED")

        print(
            "Eligible counts:",
            manifest["eligible_counts"],
        )

        print(
            "Excluded counts:",
            manifest["excluded_counts"],
        )

        print("Fit partition: train")
        print("Feature count: 12")
        print("Preprocessing fitted: true")
        print("Model training performed: false")
        print("Clinical assessment: false")

        print("Output:", OUTPUT_DIR)

        return 0

    except Exception as error:

        print(
            f"PREPROCESSING FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())
