from __future__ import annotations

import json
import sys

from copy import deepcopy
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts/explainability"),
)


from reference_explanation_samples import (
    BACKGROUND_SIZE,
    EVALUATION_SIZE,
    FEATURE_COUNT,
    STABILITY_SIZE,
    REGISTRY_DIR,
    REGISTRY_DIGEST,
    ExplanationSampleError,
    build_samples,
    digest,
    finite_vector,
    load_selected_features,
    prepare_sample,
    select_assignments,
    sha256_bytes,
    validate_assignments,
    validate_sample_isolation,
    write_samples,
)

from validate_reference_explanation_samples import (
    assess_samples,
    render_markdown,
    validate_artifact,
    write_reports,
)


def assignment(
    participant,
    window,
    partition="train",
    eligible=True,
):

    return {
        "participant_id": (
            f"DS11-P{participant:04d}"
        ),
        "observation_id": (
            f"DS11-P{participant:04d}-W{window:02d}"
        ),
        "partition": partition,
        "supervised_eligible": eligible,
        "split_version": "1.0.0",
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
    }


@pytest.fixture
def assignments():

    return [
        assignment(participant, window)
        for participant in range(1, 11)
        for window in range(1, 4)
    ]


@pytest.fixture
def definitions():

    return [
        {
            "name": f"feature_{index}",
            "minimum": 0.0,
            "maximum": 1.0,
        }
        for index in range(FEATURE_COUNT)
    ]


@pytest.fixture
def parameters():

    return {
        "imputation_medians": [0.5] * FEATURE_COUNT,
        "scaling_mean": [0.4] * FEATURE_COUNT,
        "scaling_scale": [0.2] * FEATURE_COUNT,
    }


@pytest.fixture
def record(definitions):

    return {
        "observation_id": "DS11-P0001-W01",
        "participant_id": "DS11-P0001",
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
        "input_status": "available",
        "feature_values": {
            definition["name"]: 0.6
            for definition in definitions
        },
    }


def test_sample_count(assignments):

    selected = select_assignments(
        assignments,
        "train",
        5,
    )

    assert len(selected) == 5


def test_single_observation_per_participant(assignments):

    selected = select_assignments(
        assignments,
        "train",
        10,
    )

    assert len({
        row["participant_id"]
        for row in selected
    }) == 10


def test_deterministic_selection(assignments):

    first = select_assignments(
        assignments,
        "train",
        5,
        42,
    )

    second = select_assignments(
        assignments,
        "train",
        5,
        42,
    )

    assert first == second


def test_input_order_independence(assignments):

    assert select_assignments(
        assignments,
        "train",
        5,
    ) == select_assignments(
        list(reversed(assignments)),
        "train",
        5,
    )


def test_input_preservation(assignments):

    original = deepcopy(assignments)

    select_assignments(
        assignments,
        "train",
        5,
    )

    assert assignments == original


def test_label_independence(assignments):

    modified = deepcopy(assignments)

    for index, row in enumerate(modified):

        row["label"] = index % 2

    first = select_assignments(
        assignments,
        "train",
        5,
    )

    second = select_assignments(
        modified,
        "train",
        5,
    )

    assert first == second


def test_ineligible_observation_excluded():

    rows = [
        assignment(1, 1, eligible=False),
        assignment(1, 2, eligible=True),
    ]

    selected = select_assignments(
        rows,
        "train",
        1,
    )

    assert selected[0]["observation_id"] == (
        "DS11-P0001-W02"
    )


def test_validation_partition_selection():

    rows = [
        assignment(1, 1, "train"),
        assignment(2, 1, "validation"),
        assignment(3, 1, "test"),
    ]

    selected = select_assignments(
        rows,
        "validation",
        1,
    )

    assert selected[0]["participant_id"] == (
        "DS11-P0002"
    )


@pytest.mark.parametrize(
    "partition",
    [
        "test",
        "unknown",
        "",
        None,
    ],
)
def test_unsupported_partition_rejected(
    assignments,
    partition,
):

    with pytest.raises(ExplanationSampleError):

        select_assignments(
            assignments,
            partition,
            1,
        )


@pytest.mark.parametrize(
    "size",
    [0, -1, True, 2.5, 11],
)
def test_invalid_sample_size(
    assignments,
    size,
):

    with pytest.raises(ExplanationSampleError):

        select_assignments(
            assignments,
            "train",
            size,
        )


def test_invalid_seed_rejected(assignments):

    with pytest.raises(ExplanationSampleError):

        select_assignments(
            assignments,
            "train",
            5,
            seed=True,
        )


def test_assignment_partition_mismatch():

    participant = {
        "participant_id": "DS11-P0001",
        "partition": "train",
        "split_version": "1.0.0",
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
    }

    observations = [
        assignment(1, 1, "validation")
    ]

    with pytest.raises(
        ExplanationSampleError,
        match="partition mismatch",
    ):

        validate_assignments(
            [participant],
            observations,
        )


def test_duplicate_participant_rejected():

    rows = [assignment(1, 1)]

    with pytest.raises(ExplanationSampleError):

        validate_sample_isolation(
            rows + rows,
            [assignment(2, 1, "validation")],
        )


def test_cross_sample_overlap_rejected():

    with pytest.raises(ExplanationSampleError):

        validate_sample_isolation(
            [assignment(1, 1)],
            [assignment(1, 2, "validation")],
        )


def test_shared_scan_requires_acknowledgement():

    with pytest.raises(
        ExplanationSampleError,
        match="requires acknowledgement",
    ):

        build_samples()


def test_unselected_feature_payload_not_decoded(
    tmp_path,
    record,
):

    path = tmp_path / "feature_records.jsonl"

    selected = assignment(1, 1)

    # Deliberately invalid JSON in an unselected row.
    # The sampling reader must not decode its payload.

    content = (
        json.dumps(record).encode("utf-8")
        + b"\n"
        + b'{"observation_id":"DS11-P0002-W01",'
        + b'"feature_values":INVALID_JSON}\n'
    )

    path.write_bytes(content)

    result = load_selected_features(
        path,
        sha256_bytes(content),
        [selected],
        {
            "DS11-P0001-W01",
            "DS11-P0002-W01",
        },
    )

    assert result == {
        "DS11-P0001-W01": record
    }


def test_held_out_feature_selection_rejected(
    tmp_path,
):

    with pytest.raises(
        ExplanationSampleError,
        match="Held-out selection rejected",
    ):

        load_selected_features(
            tmp_path / "feature_records.jsonl",
            "unused",
            [assignment(1, 1, "test")],
            {"DS11-P0001-W01"},
        )


def test_feature_file_tampering_rejected(
    tmp_path,
    record,
):

    path = tmp_path / "feature_records.jsonl"

    path.write_text(
        json.dumps(record) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ExplanationSampleError,
        match="integrity mismatch",
    ):

        load_selected_features(
            path,
            "0" * 64,
            [assignment(1, 1)],
            {"DS11-P0001-W01"},
        )


def test_complete_input_transformation(
    record,
    definitions,
    parameters,
):

    result = prepare_sample(
        assignment(1, 1),
        record,
        definitions,
        parameters,
    )

    assert result["availability_mask"] == (
        [1] * FEATURE_COUNT
    )

    assert result["imputed_feature_names"] == []

    assert result["transformed_values"][
        "random_forest"
    ] == pytest.approx(
        [0.6] * FEATURE_COUNT
    )

    assert result["transformed_values"][
        "logistic_regression"
    ] == pytest.approx(
        [1.0] * FEATURE_COUNT
    )


def test_partial_input_transformation(
    record,
    definitions,
    parameters,
):

    record["feature_values"]["feature_0"] = None

    result = prepare_sample(
        assignment(1, 1),
        record,
        definitions,
        parameters,
    )

    assert result["raw_values"][0] is None

    assert result["availability_mask"][0] == 0

    assert result["imputed_feature_names"] == [
        "feature_0"
    ]

    assert result["transformed_values"][
        "random_forest"
    ][0] == pytest.approx(0.5)

    assert result["transformed_values"][
        "logistic_regression"
    ][0] == pytest.approx(0.5)


def test_all_missing_input_rejected(
    record,
    definitions,
    parameters,
):

    record["feature_values"] = {
        name: None
        for name in record["feature_values"]
    }

    record["input_status"] = "insufficient_input"

    with pytest.raises(ExplanationSampleError):

        prepare_sample(
            assignment(1, 1),
            record,
            definitions,
            parameters,
        )


@pytest.mark.parametrize(
    "value",
    [
        True,
        "0.5",
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_feature_rejected(
    record,
    definitions,
    parameters,
    value,
):

    record["feature_values"]["feature_0"] = value

    with pytest.raises(ExplanationSampleError):

        prepare_sample(
            assignment(1, 1),
            record,
            definitions,
            parameters,
        )


def test_unknown_feature_rejected(
    record,
    definitions,
    parameters,
):

    record["feature_values"]["extra_feature"] = 0.4

    with pytest.raises(ExplanationSampleError):

        prepare_sample(
            assignment(1, 1),
            record,
            definitions,
            parameters,
        )


def test_non_synthetic_input_rejected(
    record,
    definitions,
    parameters,
):

    record["data_origin"] = "external"

    with pytest.raises(ExplanationSampleError):

        prepare_sample(
            assignment(1, 1),
            record,
            definitions,
            parameters,
        )


def test_preprocessing_vector_length_rejected(
    parameters,
):

    parameters["scaling_mean"] = [0.0]

    with pytest.raises(ExplanationSampleError):

        finite_vector(
            parameters,
            "scaling_mean",
        )


def test_zero_scale_rejected(
    record,
    definitions,
    parameters,
):

    parameters["scaling_scale"][0] = 0.0

    with pytest.raises(ExplanationSampleError):

        prepare_sample(
            assignment(1, 1),
            record,
            definitions,
            parameters,
        )


def test_transformation_preserves_inputs(
    record,
    definitions,
    parameters,
):

    original_record = deepcopy(record)

    original_parameters = deepcopy(parameters)

    prepare_sample(
        assignment(1, 1),
        record,
        definitions,
        parameters,
    )

    assert record == original_record

    assert parameters == original_parameters


# ---------------------------------------------------------
# Actual DS11 integration tests.
#
# These tests intentionally perform the acknowledged
# shared-source integrity and observation-ID scan.
# ---------------------------------------------------------


@pytest.fixture(scope="module")
def samples():

    return build_samples(
        acknowledge_shared_source_scan=True
    )


def test_actual_sample_sizes(samples):

    assert len(samples["background"]) == BACKGROUND_SIZE

    assert len(samples["evaluation"]) == EVALUATION_SIZE


def test_actual_participant_isolation(samples):

    validate_sample_isolation(
        samples["background"],
        samples["evaluation"],
    )


def test_actual_feature_count(samples):

    assert len(samples["feature_names"]) == 12


def test_actual_registry_binding(samples):

    assert samples["registry_digest"] == REGISTRY_DIGEST

    assert samples["registry_release"] == "1.0.0"


def test_actual_stability_subset(samples):

    ids = samples["stability_observation_ids"]

    assert len(ids) == STABILITY_SIZE

    assert set(ids) <= {
        row["observation_id"]
        for row in samples["evaluation"]
    }


def test_actual_preprocessing_equivalence(samples):

    import numpy as np

    parameter_path = (
        REGISTRY_DIR
        / "preprocessing/preprocessing_parameters.json"
    )

    parameters = json.loads(
        parameter_path.read_text(
            encoding="utf-8-sig"
        )
    )

    # Compare with the numerical formula used by
    # the original Phase 2 preprocessing pipeline.

    medians = np.asarray(
        parameters["imputation_medians"],
        dtype=np.float64,
    )

    means = np.asarray(
        parameters["scaling_mean"],
        dtype=np.float64,
    )

    scales = np.asarray(
        parameters["scaling_scale"],
        dtype=np.float64,
    )

    for row in (
        samples["background"]
        + samples["evaluation"]
    ):

        original = np.asarray([
            np.nan if value is None else value
            for value in row["raw_values"]
        ], dtype=np.float64)

        imputed = np.where(
            np.isnan(original),
            medians,
            original,
        )

        standardized = (
            imputed - means
        ) / scales

        np.testing.assert_allclose(
            row["transformed_values"][
                "random_forest"
            ],
            imputed,
            rtol=1e-12,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            row["transformed_values"][
                "logistic_regression"
            ],
            standardized,
            rtol=1e-12,
            atol=1e-12,
        )


def test_actual_digest(samples):

    body = dict(samples)

    recorded = body.pop("sample_digest")

    assert digest(body) == recorded


def test_actual_boundaries(samples):

    boundaries = samples["research_boundaries"]

    assert boundaries["label_values_loaded"] is False

    assert boundaries["shared_feature_file_scanned"] is True

    assert boundaries["test_feature_records_decoded"] is False

    assert boundaries["physical_test_file_isolation"] is False

    assert boundaries["preprocessing_refitted"] is False

    assert boundaries["trained_model_execution"] is False

    assert boundaries["explanation_generated"] is False


def test_actual_validation(samples):

    validate_artifact(
        samples,
        samples,
    )


def test_modified_artifact_rejected(samples):

    modified = deepcopy(samples)

    modified["background"][0]["raw_values"][0] = 99.0

    with pytest.raises(
        ExplanationSampleError,
        match="digest mismatch",
    ):

        validate_artifact(
            modified,
            samples,
        )


def test_rehashed_modification_rejected(samples):

    modified = deepcopy(samples)

    modified["background"][0]["raw_values"][0] = 99.0

    modified.pop("sample_digest")

    modified["sample_digest"] = digest(modified)

    with pytest.raises(
        ExplanationSampleError,
        match="reconstruction mismatch",
    ):

        validate_artifact(
            modified,
            samples,
        )


def test_artifact_creation(
    tmp_path,
    samples,
):

    path = tmp_path / "samples.json"

    assert write_samples(
        samples,
        path,
    ) == "CREATED"

    before = path.read_bytes()

    assert write_samples(
        samples,
        path,
    ) == "EXISTING_VERIFIED"

    assert path.read_bytes() == before


def test_existing_artifact_not_overwritten(
    tmp_path,
    samples,
):

    path = tmp_path / "samples.json"

    path.write_text(
        '{"invalid": true}',
        encoding="utf-8",
    )

    before = path.read_bytes()

    with pytest.raises(ExplanationSampleError):

        write_samples(
            samples,
            path,
        )

    assert path.read_bytes() == before


@pytest.fixture(scope="module")
def report(
    tmp_path_factory,
    samples,
):

    directory = tmp_path_factory.mktemp(
        "explanation_samples"
    )

    path = directory / "samples.json"

    write_samples(
        samples,
        path,
    )

    return assess_samples(
        path,
        acknowledge_shared_source_scan=True,
    )


def test_report_status(report):

    assert report["overall_status"] == (
        "PASS_WITH_LIMITATIONS"
    )


def test_report_isolation(report):

    assert report["participant_overlap"] == 0

    assert report["observation_overlap"] == 0


def test_markdown_research_disclosures(report):

    markdown = render_markdown(report)

    assert "Physical test-file isolation is not established" in markdown

    assert "No explanation algorithms were executed" in markdown


def test_report_files(
    tmp_path,
    report,
):

    json_path, markdown_path = write_reports(
        report,
        tmp_path,
    )

    assert json_path.is_file()

    assert markdown_path.is_file()

    assert json.loads(
        json_path.read_text(encoding="utf-8")
    ) == report