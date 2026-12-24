
import sys

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts/modeling"),
)

import reference_features as rf

from reference_preprocessing import (
    BENCHMARK_DIR,
    SPLIT_DIR,
    PROFILES,
    PARTITIONS,
    load_config,
    validate_config,
    load_verified_partitions,
    fit_from_partitions,
    fit_source_digest,
    rows_to_matrix,
    transform_rows,
    validate_parameters,
    write_preprocessing,
    stable_digest,
    snapshot_sources,
)

from validate_reference_preprocessing import (
    perturb_held_out,
    verify_fit_isolation,
    verify_numerical_parameters,
    verify_transformations,
    assess_preprocessing,
    render_markdown,
)


@pytest.fixture(scope="module")
def config():

    return load_config()


@pytest.fixture(scope="module")
def loaded():

    return load_verified_partitions()


@pytest.fixture(scope="module")
def partitions(loaded):

    return loaded[0]


@pytest.fixture(scope="module")
def parameters(partitions):

    return fit_from_partitions(partitions)


@pytest.fixture(scope="module")
def transformed(partitions, parameters):

    return {
        profile: {
            partition: transform_rows(
                partitions[partition],
                parameters,
                profile,
            )
            for partition in PARTITIONS
        }
        for profile in PROFILES
    }


@pytest.fixture(scope="module")
def persisted(tmp_path_factory):

    output = (
        tmp_path_factory.mktemp("preprocessing")
        / "artifacts"
    )

    write_preprocessing(output)

    return output


@pytest.fixture(scope="module")
def report(persisted):

    return assess_preprocessing(persisted)


def test_valid_configuration(config):

    assert validate_config(config) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("fit_partition", "test"),
        ("imputation_strategy", "mean"),
        ("allow_held_out_fit", True),
        ("allow_unknown_features", True),
        ("allow_nonfinite_output", True),
        ("include_missingness_indicators", True),
        ("exclude_all_missing_observations", False),
        ("is_clinical_assessment", True),
    ],
)
def test_invalid_configuration(
    config,
    field,
    value,
):

    invalid = deepcopy(config)

    invalid[field] = value

    assert validate_config(invalid)


@pytest.mark.parametrize(
    "partition,count",
    [
        ("train", 2453),
        ("validation", 522),
        ("test", 527),
    ],
)
def test_eligible_counts(
    partitions,
    partition,
    count,
):

    assert len(partitions[partition]) == count


def test_excluded_counts(loaded):

    excluded = loaded[1]

    assert {
        partition: len(values)
        for partition, values in excluded.items()
    } == {
        "train": 67,
        "validation": 18,
        "test": 13,
    }


def test_feature_order(parameters):

    assert parameters["feature_names"] == (
        rf.get_feature_order()
    )


def test_training_fit_source(parameters):

    assert parameters["fit_partition"] == "train"

    assert parameters["fit_observation_count"] == 2453

    assert parameters["fit_participant_count"] == 210


def test_training_source_digest(
    partitions,
    parameters,
):

    assert parameters["fit_source_digest"] == (
        fit_source_digest(partitions["train"])
    )


def test_training_medians(
    partitions,
    parameters,
):

    matrix, _ = rows_to_matrix(
        partitions["train"]
    )

    np.testing.assert_allclose(
        parameters["imputation_medians"],
        np.nanmedian(matrix, axis=0),
    )


def test_training_availability_counts(parameters):

    observed = np.asarray(
        parameters["training_observed_counts"]
    )

    missing = np.asarray(
        parameters["training_missing_counts"]
    )

    assert np.all(observed + missing == 2453)


def test_numerical_verification(
    partitions,
    parameters,
):

    result = verify_numerical_parameters(
        partitions["train"],
        parameters,
    )

    assert set(result.values()) == {"PASS"}


@pytest.mark.parametrize(
    "profile",
    PROFILES,
)
@pytest.mark.parametrize(
    "partition,count",
    [
        ("train", 2453),
        ("validation", 522),
        ("test", 527),
    ],
)
def test_transformed_shape(
    transformed,
    profile,
    partition,
    count,
):

    result = transformed[profile][partition]

    assert result["X"].shape == (count, 12)

    assert result["y"].shape == (count,)

    assert result["availability_mask"].shape == (
        count,
        12,
    )

    assert np.isfinite(result["X"]).all()


def test_standardized_training(transformed):

    matrix = transformed[
        "logistic_regression"
    ]["train"]["X"]

    np.testing.assert_allclose(
        matrix.mean(axis=0),
        np.zeros(12),
        atol=1e-9,
    )

    assert np.allclose(
        matrix.std(axis=0),
        1.0,
        atol=1e-9,
    )


def test_random_forest_observed_values(
    partitions,
    transformed,
):

    raw, masks = rows_to_matrix(
        partitions["train"]
    )

    matrix = transformed[
        "random_forest"
    ]["train"]["X"]

    observed = masks == 1

    np.testing.assert_array_equal(
        matrix[observed],
        raw[observed],
    )


def test_missing_value_imputation(
    partitions,
    parameters,
    transformed,
):

    raw, masks = rows_to_matrix(
        partitions["train"]
    )

    matrix = transformed[
        "random_forest"
    ]["train"]["X"]

    expected = np.broadcast_to(
        parameters["imputation_medians"],
        raw.shape,
    )

    missing = masks == 0

    np.testing.assert_array_equal(
        matrix[missing],
        expected[missing],
    )


def test_availability_mask_preservation(
    partitions,
    transformed,
):

    for profile in PROFILES:

        for partition in PARTITIONS:

            _, masks = rows_to_matrix(
                partitions[partition]
            )

            assert np.array_equal(
                masks,
                transformed[profile][partition][
                    "availability_mask"
                ],
            )


def test_label_alignment(
    partitions,
    transformed,
):

    for profile in PROFILES:

        for partition in PARTITIONS:

            assert transformed[
                profile
            ][partition]["y"].tolist() == [
                row["label"]
                for row in partitions[partition]
            ]


def test_held_out_perturbation(
    partitions,
    parameters,
):

    modified, changed = perturb_held_out(
        partitions
    )

    assert changed > 0

    assert fit_from_partitions(
        modified
    ) == parameters


def test_label_independent_fitting(
    partitions,
    parameters,
):

    modified = deepcopy(partitions)

    for partition in PARTITIONS:

        for row in modified[partition]:

            row["label"] = 1 - row["label"]

    assert fit_from_partitions(
        modified
    ) == parameters


def test_input_order_independent_fitting(
    partitions,
    parameters,
):

    modified = deepcopy(partitions)

    modified["train"].reverse()

    assert fit_from_partitions(
        modified
    ) == parameters


def test_held_out_row_rejected(partitions):

    modified = deepcopy(partitions)

    modified["train"][0] = deepcopy(
        modified["test"][0]
    )

    with pytest.raises(ValueError):

        fit_from_partitions(modified)


def test_relabelled_held_out_row_rejected(
    partitions,
):

    modified = deepcopy(partitions)

    replacement = deepcopy(
        modified["test"][0]
    )

    replacement["partition"] = "train"

    modified["train"][0] = replacement

    with pytest.raises(ValueError):

        fit_from_partitions(modified)


def test_missing_training_row_rejected(
    partitions,
):

    modified = deepcopy(partitions)

    modified["train"].pop()

    with pytest.raises(ValueError):

        fit_from_partitions(modified)


def test_duplicate_training_row_rejected(
    partitions,
):

    modified = deepcopy(partitions)

    modified["train"][1] = deepcopy(
        modified["train"][0]
    )

    with pytest.raises(ValueError):

        fit_from_partitions(modified)


def test_entirely_missing_training_feature(
    partitions,
):

    modified = deepcopy(partitions)

    name = rf.get_feature_order()[0]

    for row in modified["train"]:

        row["feature_values"][name] = None

        row["availability_mask"][0] = 0

        if not any(row["availability_mask"]):

            # Keep the observation eligible while
            # the selected feature remains missing.

            other = rf.get_feature_order()[1]

            row["feature_values"][other] = 0.5

            row["availability_mask"][1] = 1

    with pytest.raises(
        ValueError,
        match="entirely missing",
    ):

        fit_from_partitions(modified)


def test_all_missing_observation_rejected(
    partitions,
    parameters,
):

    row = deepcopy(partitions["train"][0])

    row["feature_values"] = {
        name: None
        for name in rf.get_feature_order()
    }

    row["availability_mask"] = [0] * 12

    with pytest.raises(ValueError):

        transform_rows(
            [row],
            parameters,
            "random_forest",
        )


def test_unknown_feature_rejected(
    partitions,
    parameters,
):

    row = deepcopy(partitions["train"][0])

    row["feature_values"]["target_label"] = 1

    with pytest.raises(ValueError):

        transform_rows(
            [row],
            parameters,
            "random_forest",
        )


def test_invalid_profile_rejected(
    partitions,
    parameters,
):

    with pytest.raises(ValueError):

        transform_rows(
            partitions["train"][:1],
            parameters,
            "unknown_model",
        )


def test_parameter_mutation_rejected(parameters):

    modified = deepcopy(parameters)

    modified["imputation_medians"][0] += 0.1

    with pytest.raises(ValueError):

        validate_parameters(modified)


def test_invalid_scale_rejected(parameters):

    modified = deepcopy(parameters)

    modified["scaling_scale"][0] = 0.0

    modified.pop("parameters_digest")

    modified["parameters_digest"] = stable_digest(
        modified
    )

    with pytest.raises(ValueError):

        validate_parameters(modified)


def test_transform_does_not_mutate_parameters(
    partitions,
    parameters,
):

    before = stable_digest(parameters)

    transform_rows(
        partitions["validation"],
        parameters,
        "logistic_regression",
    )

    assert stable_digest(parameters) == before


def test_source_preservation(
    partitions,
):

    before = snapshot_sources()

    fit_from_partitions(partitions)

    assert snapshot_sources() == before


def test_sklearn_equivalence(
    partitions,
    parameters,
):

    result = verify_transformations(
        partitions,
        parameters,
    )

    for profile in PROFILES:

        for partition in PARTITIONS:

            assert result[profile][partition][
                "sklearn_equivalence"
            ] == "PASS"


def test_fit_isolation_report(
    partitions,
    parameters,
):

    result = verify_fit_isolation(
        partitions,
        parameters,
    )

    assert result[
        "held_out_fit_invariance"
    ] == "PASS"

    assert result[
        "label_fit_invariance"
    ] == "PASS"


def test_manifest_integrity(report):

    assert report["manifest_integrity"] == "PASS"


def test_deterministic_fit(report):

    assert report["deterministic_fit"] == "PASS"


def test_report_digest(report):

    body = deepcopy(report)

    digest = body.pop("report_digest")

    assert stable_digest(body) == digest


def test_research_boundaries(report):

    boundaries = report["verification_boundaries"]

    assert boundaries["preprocessing_fitted"] is True

    assert boundaries[
        "model_training_performed"
    ] is False

    assert boundaries["clinical_assessment"] is False


def test_markdown_report(report):

    markdown = render_markdown(report)

    assert "Training Feature Statistics" in markdown

    assert "Fit Isolation" in markdown


def test_existing_output_not_overwritten(
    persisted,
):

    with pytest.raises(FileExistsError):

        write_preprocessing(persisted)
