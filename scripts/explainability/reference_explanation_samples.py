from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys

from collections import Counter, defaultdict
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]

MODELING_DIR = ROOT_DIR / "scripts/modeling"

if str(MODELING_DIR) not in sys.path:
    sys.path.insert(0, str(MODELING_DIR))


INTERFACE_VERSION = "reference-explanation-samples-v1.0.0"

REGISTRY_DIGEST = (
    "82b51cbd30d0b830d9312d9b04f2c54716"
    "eb91776d99007c9d0086274cd25cb5"
)

REGISTRY_DIR = (
    ROOT_DIR
    / "artifacts/modeling/reference_registry/v1.0.0"
)

BENCHMARK_DIR = (
    ROOT_DIR
    / "data/synthetic/reference_benchmark"
)

SPLIT_DIR = (
    ROOT_DIR
    / "data/synthetic/reference_partitions"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "artifacts/explainability"
    / "reference_explanation_samples/v1.0.0"
)

SAMPLE_PATH = OUTPUT_DIR / "samples.json"

SEED = 42

BACKGROUND_SIZE = 64

EVALUATION_SIZE = 32

STABILITY_SIZE = 8

STABILITY_SEEDS = (42, 43, 44, 45, 46)

FEATURE_COUNT = 12

PROFILES = (
    "logistic_regression",
    "random_forest",
)

EXPECTED_ELIGIBLE_COUNTS = {
    "train": 2453,
    "validation": 522,
}

EXPECTED_PARTICIPANT_COUNTS = {
    "train": 210,
    "validation": 45,
    "test": 45,
}

# The existing DS11 generator uses synthetic IDs
# such as DS11-P0001-W01.
#
# Only the observation ID is extracted from lines
# that have not been selected for explanation.

OBSERVATION_PATTERN = re.compile(
    rb'"observation_id"\s*:\s*'
    rb'"(DS11-P[0-9]{4}-W[0-9]{2})"'
)


class ExplanationSampleError(ValueError):
    pass


def require(condition, message):

    if not condition:

        raise ExplanationSampleError(message)


def canonical_json(value):

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def digest(value):

    return hashlib.sha256(
        canonical_json(value).encode("utf-8")
    ).hexdigest()


def sha256_bytes(value):

    return hashlib.sha256(value).hexdigest()


def file_digest(path):

    return sha256_bytes(
        Path(path).read_bytes()
    )


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def read_verified_bytes(path, expected_digest):

    content = Path(path).read_bytes()

    require(
        sha256_bytes(content) == expected_digest,
        f"File integrity mismatch: {path}",
    )

    return content


def read_jsonl_bytes(content):

    return [
        json.loads(line)
        for line in content.decode(
            "utf-8-sig"
        ).splitlines()
        if line.strip()
    ]


def unique_index(rows, key):

    result = {}

    for row in rows:

        identifier = row[key]

        require(
            isinstance(identifier, str)
            and bool(identifier),
            f"Invalid identifier: {key}",
        )

        require(
            identifier not in result,
            f"Duplicate identifier: {identifier}",
        )

        result[identifier] = row

    return result


def rank_key(domain, seed, partition, identifier):

    # Domain separation ensures that participant
    # selection and observation selection are
    # distinct deterministic operations.

    return (
        digest([
            domain,
            seed,
            partition,
            identifier,
        ]),
        identifier,
    )


def validate_assignments(
    participant_rows,
    observation_rows,
):

    participants = unique_index(
        participant_rows,
        "participant_id",
    )

    observations = unique_index(
        observation_rows,
        "observation_id",
    )

    allowed = {
        "train",
        "validation",
        "test",
    }

    for participant in participants.values():

        require(
            participant["partition"] in allowed,
            "Unknown participant partition.",
        )

        require(
            participant["data_origin"] == "synthetic"
            and participant[
                "is_clinical_assessment"
            ] is False
            and participant["split_version"] == "1.0.0",
            "Invalid participant provenance.",
        )

    for observation in observations.values():

        participant_id = observation["participant_id"]

        require(
            participant_id in participants,
            "Unknown observation participant.",
        )

        require(
            observation["partition"]
            == participants[participant_id]["partition"],
            "Participant partition mismatch.",
        )

        require(
            type(observation["supervised_eligible"]) is bool,
            "Invalid observation eligibility.",
        )

        require(
            observation["data_origin"] == "synthetic"
            and observation[
                "is_clinical_assessment"
            ] is False
            and observation["split_version"] == "1.0.0",
            "Invalid observation provenance.",
        )

    return participants, observations


def select_assignments(
    observations,
    partition,
    sample_size,
    seed=SEED,
):

    require(
        partition in ("train", "validation"),
        "Explanation sampling permits only development partitions.",
    )

    require(
        type(sample_size) is int and sample_size > 0,
        "Invalid sample size.",
    )

    require(
        type(seed) is int,
        "Invalid selection seed.",
    )

    grouped = defaultdict(list)

    for assignment in observations:

        if assignment["partition"] != partition:

            continue

        require(
            type(assignment["supervised_eligible"]) is bool,
            "Invalid observation eligibility.",
        )

        if not assignment["supervised_eligible"]:

            continue

        grouped[
            assignment["participant_id"]
        ].append(assignment)

    require(
        len(grouped) >= sample_size,
        "Insufficient distinct eligible participants.",
    )

    ranked_participants = sorted(
        grouped,
        key=lambda identifier: rank_key(
            "participant",
            seed,
            partition,
            identifier,
        ),
    )

    selected = []

    for participant_id in ranked_participants[:sample_size]:

        ranked_observations = sorted(
            grouped[participant_id],
            key=lambda row: rank_key(
                "observation",
                seed,
                partition,
                row["observation_id"],
            ),
        )

        row = ranked_observations[0]

        selected.append({
            "participant_id": participant_id,
            "observation_id": row["observation_id"],
            "partition": partition,
        })

    return selected


def validate_sample_isolation(background, evaluation):

    for rows, partition in (
        (background, "train"),
        (evaluation, "validation"),
    ):

        require(
            all(
                row["partition"] == partition
                for row in rows
            ),
            "Unexpected sample partition.",
        )

        require(
            len({
                row["participant_id"]
                for row in rows
            }) == len(rows),
            "Repeated sample participant.",
        )

        require(
            len({
                row["observation_id"]
                for row in rows
            }) == len(rows),
            "Repeated sample observation.",
        )

    background_participants = {
        row["participant_id"]
        for row in background
    }

    evaluation_participants = {
        row["participant_id"]
        for row in evaluation
    }

    background_observations = {
        row["observation_id"]
        for row in background
    }

    evaluation_observations = {
        row["observation_id"]
        for row in evaluation
    }

    require(
        not (
            background_participants
            & evaluation_participants
        ),
        "Background/evaluation participant leakage.",
    )

    require(
        not (
            background_observations
            & evaluation_observations
        ),
        "Background/evaluation observation leakage.",
    )


def load_selected_features(
    feature_path,
    expected_digest,
    selected_assignments,
    expected_observation_ids,
):

    selected = unique_index(
        selected_assignments,
        "observation_id",
    )

    require(
        all(
            row["partition"] in ("train", "validation")
            for row in selected.values()
        ),
        "Held-out selection rejected.",
    )

    expected_observation_ids = set(
        expected_observation_ids
    )

    require(
        set(selected) <= expected_observation_ids,
        "Unknown selected observation.",
    )

    # Integrity verification accesses shared file bytes.
    # It does not deserialize the unselected feature records.

    content = read_verified_bytes(
        feature_path,
        expected_digest,
    )

    found = {}

    seen = set()

    for line in content.splitlines():

        if not line.strip():

            continue

        matches = OBSERVATION_PATTERN.findall(line)

        require(
            len(matches) == 1,
            "Unexpected DS11 observation ID encoding.",
        )

        observation_id = matches[0].decode("ascii")

        require(
            observation_id not in seen,
            "Duplicate feature observation.",
        )

        seen.add(observation_id)

        if observation_id not in selected:

            # Do not decode unselected feature payloads.

            continue

        record = json.loads(line)

        assignment = selected[observation_id]

        require(
            record["observation_id"] == observation_id
            and record["participant_id"]
            == assignment["participant_id"],
            "Selected observation alignment mismatch.",
        )

        require(
            record["data_origin"] == "synthetic"
            and record["is_clinical_assessment"] is False,
            "Non-synthetic feature input rejected.",
        )

        found[observation_id] = record

    require(
        seen == expected_observation_ids,
        "Feature/split observation inventory mismatch.",
    )

    require(
        set(found) == set(selected),
        "Selected feature record missing.",
    )

    return found


def finite_vector(parameters, field):

    values = parameters[field]

    require(
        isinstance(values, list)
        and len(values) == FEATURE_COUNT,
        f"Invalid preprocessing vector: {field}",
    )

    require(
        all(
            type(value) in (int, float)
            and math.isfinite(value)
            for value in values
        ),
        f"Nonfinite preprocessing vector: {field}",
    )

    return [float(value) for value in values]


def validate_frozen_preprocessing(
    feature_config,
    parameters,
):

    definitions = feature_config["features"]

    names = [
        definition["name"]
        for definition in definitions
    ]

    require(
        len(names) == FEATURE_COUNT
        and len(set(names)) == FEATURE_COUNT,
        "Invalid reference feature inventory.",
    )

    require(
        feature_config["feature_schema_id"]
        == "c4-reference-features"
        and feature_config["feature_schema_version"] == "1.0.0"
        and feature_config["data_origin"] == "synthetic"
        and feature_config["is_clinical_assessment"] is False,
        "Unexpected feature schema.",
    )

    require(
        parameters["feature_names"] == names
        and parameters["feature_count"] == FEATURE_COUNT,
        "Preprocessing feature order mismatch.",
    )

    require(
        parameters["preprocessing_id"]
        == "c4-reference-preprocessor"
        and parameters["preprocessing_version"] == "1.0.0"
        and parameters["feature_schema_id"]
        == "c4-reference-features"
        and parameters["feature_schema_version"] == "1.0.0"
        and parameters["fit_partition"] == "train"
        and parameters["fit_observation_count"] == 2453
        and parameters["fit_participant_count"] == 210
        and parameters["imputation_strategy"] == "median"
        and parameters["include_missingness_indicators"] is False,
        "Invalid frozen preprocessing identity.",
    )

    require(
        parameters["data_origin"] == "synthetic"
        and parameters["is_clinical_assessment"] is False,
        "Invalid preprocessing provenance.",
    )

    require(
        parameters["profiles"] == {
            "logistic_regression": {
                "scaling": "standard",
            },
            "random_forest": {
                "scaling": "none",
            },
        },
        "Unexpected preprocessing profiles.",
    )

    finite_vector(
        parameters,
        "imputation_medians",
    )

    finite_vector(
        parameters,
        "scaling_mean",
    )

    scale = finite_vector(
        parameters,
        "scaling_scale",
    )

    require(
        all(value > 0 for value in scale),
        "Invalid scaling denominator.",
    )

    return definitions


def prepare_sample(
    assignment,
    record,
    definitions,
    parameters,
):

    require(
        assignment["partition"] in ("train", "validation"),
        "Invalid sample partition.",
    )

    require(
        assignment["observation_id"] == record["observation_id"]
        and assignment["participant_id"] == record["participant_id"],
        "Sample identity mismatch.",
    )

    require(
        record["data_origin"] == "synthetic"
        and record["is_clinical_assessment"] is False,
        "Invalid sample provenance.",
    )

    names = [
        definition["name"]
        for definition in definitions
    ]

    feature_values = record["feature_values"]

    require(
        len(names) == FEATURE_COUNT
        and len(set(names)) == FEATURE_COUNT,
        "Invalid feature order.",
    )

    require(
        set(feature_values) == set(names),
        "Unexpected reference feature fields.",
    )

    raw_values = []

    for definition in definitions:

        name = definition["name"]

        value = feature_values[name]

        if value is None:

            raw_values.append(None)

            continue

        require(
            type(value) in (int, float)
            and math.isfinite(value),
            f"Invalid numerical feature: {name}",
        )

        require(
            definition["minimum"]
            <= value
            <= definition["maximum"],
            f"Feature outside configured range: {name}",
        )

        raw_values.append(float(value))

    mask = [
        int(value is not None)
        for value in raw_values
    ]

    require(
        any(mask)
        and record["input_status"] == "available",
        "All-missing observation is not eligible.",
    )

    medians = finite_vector(
        parameters,
        "imputation_medians",
    )

    means = finite_vector(
        parameters,
        "scaling_mean",
    )

    scales = finite_vector(
        parameters,
        "scaling_scale",
    )

    require(
        all(value > 0 for value in scales),
        "Invalid preprocessing scale.",
    )

    imputed_values = [
        median if raw is None else raw
        for raw, median in zip(
            raw_values,
            medians,
            strict=True,
        )
    ]

    standardized_values = [
        (value - mean) / scale
        for value, mean, scale in zip(
            imputed_values,
            means,
            scales,
            strict=True,
        )
    ]

    require(
        all(
            math.isfinite(value)
            for value in imputed_values
            + standardized_values
        ),
        "Nonfinite transformed feature.",
    )

    return {
        "observation_id": assignment["observation_id"],
        "participant_id": assignment["participant_id"],
        "partition": assignment["partition"],
        "raw_values": raw_values,
        "availability_mask": mask,
        "imputed_feature_names": [
            name
            for name, available in zip(
                names,
                mask,
                strict=True,
            )
            if not available
        ],
        "transformed_values": {
            "logistic_regression": standardized_values,
            "random_forest": imputed_values,
        },
    }


def build_samples(
    *,
    acknowledge_shared_source_scan=False,
):

    require(
        acknowledge_shared_source_scan is True,
        "Shared DS11 source-byte scan requires acknowledgement.",
    )

    # Late imports preserve an independently testable
    # sampling implementation.

    import validate_reference_explanation_protocol as protocol

    from model_registry import verify_registry

    from reference_split import stable_digest

    # Step 3.1 gate: verifies the approved protocol
    # and preceding Phase 2 evidence.

    protocol.assess_protocol()

    protocol_path = Path(protocol.CONFIG_PATH)

    protocol_file_digest = file_digest(
        protocol_path
    )

    registry = verify_registry(
        REGISTRY_DIR,
        expected_registry_digest=REGISTRY_DIGEST,
    )

    registry_files = registry["files"]

    def read_registry_json(relative_path):

        path = REGISTRY_DIR / relative_path

        content = read_verified_bytes(
            path,
            registry_files[relative_path]["sha256"],
        )

        return json.loads(
            content.decode("utf-8-sig")
        )

    parameters = read_registry_json(
        "preprocessing/preprocessing_parameters.json"
    )

    preprocessing_manifest = read_registry_json(
        "preprocessing/preprocessing_manifest.json"
    )

    feature_config = read_registry_json(
        "preprocessing/feature_config.json"
    )

    definitions = validate_frozen_preprocessing(
        feature_config,
        parameters,
    )

    parameters_body = dict(parameters)

    parameters_digest = parameters_body.pop(
        "parameters_digest"
    )

    require(
        stable_digest(parameters_body)
        == parameters_digest
        == registry["preprocessing_parameters_digest"]
        == preprocessing_manifest["parameters_digest"],
        "Frozen parameter digest mismatch.",
    )

    manifest_body = dict(preprocessing_manifest)

    manifest_digest = manifest_body.pop(
        "manifest_digest"
    )

    require(
        stable_digest(manifest_body)
        == manifest_digest,
        "Frozen preprocessing manifest mismatch.",
    )

    require(
        preprocessing_manifest["fit_partition"] == "train"
        and preprocessing_manifest["preprocessing_fitted"] is True,
        "Training-only preprocessing gate failed.",
    )

    split_path = SPLIT_DIR / "split_manifest.json"

    # Link the active split to the frozen preprocessing
    # release, rather than trusting an unrelated local split.

    source_partitions = preprocessing_manifest[
        "source_digests"
    ]["partitions"]

    split_file_digest = source_partitions[
        "split_manifest.json"
    ]

    split = json.loads(
        read_verified_bytes(
            split_path,
            split_file_digest,
        ).decode("utf-8-sig")
    )

    split_body = dict(split)

    split_digest = split_body.pop(
        "manifest_digest"
    )

    require(
        stable_digest(split_body) == split_digest,
        "Invalid split manifest digest.",
    )

    require(
        split["dataset_id"] == "DS11"
        and split["dataset_version"] == "1.0.0"
        and split["split_version"] == "1.0.0"
        and split["split_unit"] == "participant"
        and split["data_origin"] == "synthetic"
        and split["is_clinical_assessment"] is False,
        "Unexpected DS11 split identity.",
    )

    assignment_digests = split[
        "assignment_file_digests"
    ]

    participant_path = (
        SPLIT_DIR
        / "participant_assignments.jsonl"
    )

    observation_path = (
        SPLIT_DIR
        / "observation_assignments.jsonl"
    )

    participant_digest = assignment_digests[
        participant_path.name
    ]

    observation_digest = assignment_digests[
        observation_path.name
    ]

    require(
        source_partitions[participant_path.name]
        == participant_digest
        and source_partitions[observation_path.name]
        == observation_digest,
        "Split/frozen-preprocessing assignment mismatch.",
    )

    participant_rows = read_jsonl_bytes(
        read_verified_bytes(
            participant_path,
            participant_digest,
        )
    )

    observation_rows = read_jsonl_bytes(
        read_verified_bytes(
            observation_path,
            observation_digest,
        )
    )

    participants, observations = validate_assignments(
        participant_rows,
        observation_rows,
    )

    require(
        len(observations) == 3600,
        "Unexpected DS11 observation inventory.",
    )

    require(
        dict(Counter(
            row["partition"]
            for row in participants.values()
        )) == EXPECTED_PARTICIPANT_COUNTS,
        "Unexpected participant partition inventory.",
    )

    for partition, expected in EXPECTED_ELIGIBLE_COUNTS.items():

        actual = sum(
            row["partition"] == partition
            and row["supervised_eligible"]
            for row in observations.values()
        )

        require(
            actual == expected,
            f"Unexpected eligible count: {partition}",
        )

    background_selection = select_assignments(
        observation_rows,
        "train",
        BACKGROUND_SIZE,
        SEED,
    )

    evaluation_selection = select_assignments(
        observation_rows,
        "validation",
        EVALUATION_SIZE,
        SEED,
    )

    validate_sample_isolation(
        background_selection,
        evaluation_selection,
    )

    feature_path = (
        BENCHMARK_DIR
        / "feature_records.jsonl"
    )

    feature_digest = split[
        "benchmark_file_digests"
    ][feature_path.name]

    selected_features = load_selected_features(
        feature_path,
        feature_digest,
        background_selection + evaluation_selection,
        set(observations),
    )

    def prepare_collection(selection):

        return [
            prepare_sample(
                assignment,
                selected_features[
                    assignment["observation_id"]
                ],
                definitions,
                parameters,
            )
            for assignment in selection
        ]

    background = prepare_collection(
        background_selection
    )

    evaluation = prepare_collection(
        evaluation_selection
    )

    # Fixed subset of the already deterministically
    # ordered evaluation sample.

    stability_observation_ids = [
        row["observation_id"]
        for row in evaluation[:STABILITY_SIZE]
    ]

    # Verify that the sources actually accessed have
    # remained unchanged throughout the operation.

    source_paths = {
        protocol_path: protocol_file_digest,
        split_path: split_file_digest,
        participant_path: participant_digest,
        observation_path: observation_digest,
        feature_path: feature_digest,
    }

    for relative_path in (
        "preprocessing/preprocessing_parameters.json",
        "preprocessing/preprocessing_manifest.json",
        "preprocessing/feature_config.json",
    ):

        source_paths[
            REGISTRY_DIR / relative_path
        ] = registry_files[relative_path]["sha256"]

    for path, expected_digest in source_paths.items():

        require(
            file_digest(path) == expected_digest,
            f"Source changed during sampling: {path}",
        )

    verify_registry(
        REGISTRY_DIR,
        expected_registry_digest=REGISTRY_DIGEST,
    )

    result = {
        "interface_version": INTERFACE_VERSION,
        "dataset_id": "DS11",
        "dataset_version": "1.0.0",
        "split_version": "1.0.0",
        "execution_mode": "standalone",
        "data_origin": "synthetic",
        "feature_schema_id": "c4-reference-features",
        "feature_schema_version": "1.0.0",
        "feature_names": [
            definition["name"]
            for definition in definitions
        ],
        "registry_release": "1.0.0",
        "registry_digest": REGISTRY_DIGEST,
        "protocol_file_digest": protocol_file_digest,
        "preprocessing_parameters_digest": parameters_digest,
        "split_manifest_digest": split_digest,
        "source_file_digests": {
            "feature_records.jsonl": feature_digest,
            "split_manifest.json": split_file_digest,
            "participant_assignments.jsonl": participant_digest,
            "observation_assignments.jsonl": observation_digest,
        },
        "selection_algorithm": "sha256_rank_v1",
        "selection_seed": SEED,
        "background_partition": "train",
        "evaluation_partition": "validation",
        "background": background,
        "evaluation": evaluation,
        "stability_observation_ids": stability_observation_ids,
        "stability_seeds": list(STABILITY_SEEDS),
        "research_boundaries": {
            "synthetic_inputs_only": True,
            "label_values_loaded": False,
            "label_based_selection": False,
            "sampling_with_replacement": False,
            "shared_feature_file_scanned": True,
            "test_assignment_metadata_read": True,
            "test_feature_records_decoded": False,
            "physical_test_file_isolation": False,
            "test_predictive_evaluation": False,
            "preprocessing_refitted": False,
            "model_training_performed": False,
            "trained_model_execution": False,
            "explanation_generated": False,
            "clinical_assessment": False,
        },
    }

    result["sample_digest"] = digest(result)

    return result


def write_samples(samples, path=SAMPLE_PATH):

    path = Path(path)

    if path.exists():

        require(
            read_json(path) == samples,
            "Existing sample artifact differs. No overwrite performed.",
        )

        return "EXISTING_VERIFIED"

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    content = (
        json.dumps(
            samples,
            indent=2,
            ensure_ascii=True,
            allow_nan=False,
        ) + "\n"
    )

    # Exclusive creation prevents accidental replacement.

    with path.open(
        "x",
        encoding="utf-8",
        newline="\n",
    ) as handle:

        handle.write(content)

    return "CREATED"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--acknowledge-shared-source-scan",
        action="store_true",
    )

    args = parser.parse_args()

    print("=" * 65)
    print("C4 - EXPLANATION SAMPLE PREPARATION")
    print("=" * 65)

    try:

        samples = build_samples(
            acknowledge_shared_source_scan=(
                args.acknowledge_shared_source_scan
            ),
        )

        status = write_samples(samples)

    except Exception as error:

        print(
            f"SAMPLING FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1

    print("Artifact status:", status)

    print(
        "Background observations:",
        len(samples["background"]),
    )

    print(
        "Evaluation observations:",
        len(samples["evaluation"]),
    )

    print(
        "Stability observations:",
        len(samples["stability_observation_ids"]),
    )

    print("Feature count:", FEATURE_COUNT)

    print("Preprocessing refitted: false")
    print("Label values loaded: false")
    print("Shared source-byte scan: true")
    print("Test feature records decoded: false")
    print("Test predictive evaluation: false")
    print("Model execution: false")
    print("Clinical assessment: false")

    print(
        "Sample digest:",
        samples["sample_digest"],
    )

    print("Artifact:", SAMPLE_PATH)

    print("Overall status: PASS_WITH_LIMITATIONS")

    return 0


if __name__ == "__main__":

    sys.exit(main())