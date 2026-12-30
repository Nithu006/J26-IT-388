from __future__ import annotations

import json
import sys

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from scipy.special import expit


ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT_DIR / "scripts/explainability"),
)


from reference_tree_shap import (
    MODEL_IDS,
    MODEL_SPECS,
    TreeShapError,
    normalize_tree_shap_output,
    build_feature_attribution,
    build_tree_shap_artifact,
    write_tree_shap_artifact,
    verify_xai_runtime,
    check_compatibility,
)

from validate_reference_tree_shap import (
    validate_tree_shap_artifact,
    summarize_model,
    assess_tree_shap,
    render_markdown,
    write_reports,
)

from reference_explanation_samples import digest


RF_ID = "c4-reference-random-forest"

XGB_ID = "c4-reference-xgboost"


# ---------------------------------------------------------
# SHAP output normalization tests
# ---------------------------------------------------------


def test_random_forest_class_selection():

    values = np.zeros((3, 12, 2))

    values[:, :, 0] = -0.1

    values[:, :, 1] = 0.1

    result = normalize_tree_shap_output(
        RF_ID,
        values,
        np.array([0.6, 0.4]),
        3,
    )

    assert result[
        "contributions"
    ].shape == (3, 12)

    assert result["baseline_output"] == (
        pytest.approx(0.4)
    )

    np.testing.assert_array_equal(
        result["contributions"],
        values[:, :, 1],
    )


def test_random_forest_output_copy():

    values = np.ones((2, 12, 2))

    result = normalize_tree_shap_output(
        RF_ID,
        values,
        np.array([0.5, 0.5]),
        2,
    )

    result["contributions"][0, 0] = 999.0

    assert values[0, 0, 1] == 1.0


@pytest.mark.parametrize(
    "baseline",
    [
        -0.3,
        np.array([-0.3]),
    ],
)
def test_xgboost_single_output(baseline):

    values = np.ones((4, 12))

    result = normalize_tree_shap_output(
        XGB_ID,
        values,
        baseline,
        4,
    )

    assert result[
        "contributions"
    ].shape == (4, 12)

    assert result["baseline_output"] == (
        pytest.approx(-0.3)
    )


@pytest.mark.parametrize(
    "model_id,values,baseline",
    [
        (
            RF_ID,
            np.zeros((2, 12)),
            np.array([0.5, 0.5]),
        ),
        (
            RF_ID,
            np.zeros((2, 2, 12)),
            np.array([0.5, 0.5]),
        ),
        (
            RF_ID,
            np.zeros((2, 12, 3)),
            np.array([0.4, 0.3, 0.3]),
        ),
        (
            RF_ID,
            np.zeros((2, 12, 2)),
            0.5,
        ),
        (
            XGB_ID,
            np.zeros((2, 12, 2)),
            0.0,
        ),
        (
            XGB_ID,
            np.zeros((2, 11)),
            0.0,
        ),
        (
            XGB_ID,
            np.zeros((2, 12)),
            np.array([0.5, 0.5]),
        ),
        (
            XGB_ID,
            np.full((2, 12), np.nan),
            0.0,
        ),
        (
            XGB_ID,
            np.zeros((2, 12)),
            np.inf,
        ),
        (
            "unknown",
            np.zeros((2, 12)),
            0.0,
        ),
    ],
)
def test_invalid_shap_output_rejected(
    model_id,
    values,
    baseline,
):

    with pytest.raises(TreeShapError):

        normalize_tree_shap_output(
            model_id,
            values,
            baseline,
            2,
        )


def test_legacy_unspecified_list_rejected():

    with pytest.raises(TreeShapError):

        normalize_tree_shap_output(
            RF_ID,
            [
                np.zeros((2, 12)),
                np.zeros((2, 12)),
            ],
            np.array([0.5, 0.5]),
            2,
        )


# ---------------------------------------------------------
# Missingness-aware feature attribution tests
# ---------------------------------------------------------


@pytest.fixture
def feature_row():

    return {
        "raw_values": [None],
        "availability_mask": [0],
        "imputed_feature_names": ["feature_a"],
        "transformed_values": {
            "random_forest": [0.5],
        },
    }


def test_imputed_feature_provenance(feature_row):

    record = build_feature_attribution(
        "feature_a",
        0,
        feature_row,
        0.25,
    )

    assert record["attribution_value"] == 0.25

    assert record["raw_value"] is None

    assert record["is_imputed"] is True

    assert record["source_value_available"] is False

    assert record["input_provenance"] == (
        "training_median_imputed"
    )

    assert record["real_world_evidence"] is False


def test_observed_feature_provenance(feature_row):

    feature_row["raw_values"][0] = 0.5

    feature_row["availability_mask"][0] = 1

    feature_row["imputed_feature_names"] = []

    record = build_feature_attribution(
        "feature_a",
        0,
        feature_row,
        -0.25,
    )

    assert record["is_imputed"] is False

    assert record["source_value_available"] is True

    assert record["direction"] == "decreases_output"

    assert record["real_world_evidence"] is False


def test_invalid_feature_provenance(feature_row):

    feature_row["availability_mask"][0] = 1

    with pytest.raises(TreeShapError):

        build_feature_attribution(
            "feature_a",
            0,
            feature_row,
            0.25,
        )


def test_nonfinite_attribution_rejected(
    feature_row,
):

    with pytest.raises(TreeShapError):

        build_feature_attribution(
            "feature_a",
            0,
            feature_row,
            np.nan,
        )


# ---------------------------------------------------------
# Actual registry-bound SHAP execution
# ---------------------------------------------------------


def test_runtime_versions():

    runtime = verify_xai_runtime()

    assert "shap" in runtime

    assert "xgboost" in runtime


def test_actual_model_compatibility():

    runtime, results = check_compatibility()

    assert runtime["shap"]

    assert len(results) == 2

    assert all(
        result["status"] == "PASS"
        for result in results
    )


@pytest.fixture(scope="module")
def artifact():

    return build_tree_shap_artifact()


@pytest.fixture(scope="module")
def experiments(artifact):

    return {
        experiment["model"]["model_id"]: experiment
        for experiment in artifact[
            "model_experiments"
        ]
    }


def test_model_inventory(experiments):

    assert tuple(experiments) == MODEL_IDS


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_actual_explanation_count(
    experiments,
    model_id,
):

    assert len(
        experiments[model_id]["explanations"]
    ) == 32


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_actual_output_space(
    experiments,
    model_id,
):

    assert experiments[model_id]["output_space"] == (
        MODEL_SPECS[model_id]["output_space"]
    )


def test_actual_original_shapes(experiments):

    assert experiments[RF_ID][
        "original_shap_shape"
    ] == [32, 12, 2]

    assert experiments[XGB_ID][
        "original_shap_shape"
    ] == [32, 12]


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_actual_reference_baseline(
    experiments,
    model_id,
):

    experiment = experiments[model_id]

    reference = experiment[
        "reference_baseline"
    ]

    assert reference["baseline_output"] == (
        pytest.approx(
            reference[
                "mean_background_model_output"
            ],
            rel=0.0,
            abs=experiment[
                "additivity_absolute_tolerance"
            ],
        )
    )


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_actual_additivity(
    experiments,
    model_id,
):

    experiment = experiments[model_id]

    tolerance = experiment[
        "additivity_absolute_tolerance"
    ]

    for record in experiment[
        "explanations"
    ]:

        assert record["additivity_passed"] is True

        assert (
            record["additivity_absolute_error"]
            <= tolerance
        )


def test_random_forest_probability(experiments):

    for row in experiments[RF_ID][
        "explanations"
    ]:

        assert row["model_probability"] == (
            pytest.approx(
                row["model_output"],
                rel=0.0,
                abs=1e-6,
            )
        )


def test_xgboost_margin_link(experiments):

    for row in experiments[XGB_ID][
        "explanations"
    ]:

        assert row["model_probability"] == (
            pytest.approx(
                expit(row["model_output"]),
                rel=0.0,
                abs=1e-6,
            )
        )


def test_identical_evaluation_observations(
    experiments,
):

    rf = experiments[RF_ID]["explanations"]

    xgb = experiments[XGB_ID]["explanations"]

    assert [
        row["observation_id"]
        for row in rf
    ] == [
        row["observation_id"]
        for row in xgb
    ]


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_feature_order(
    artifact,
    experiments,
    model_id,
):

    for row in experiments[model_id][
        "explanations"
    ]:

        assert [
            feature["feature_name"]
            for feature in row[
                "feature_attributions"
            ]
        ] == artifact["feature_names"]


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_actual_imputation_provenance(
    experiments,
    model_id,
):

    for row in experiments[model_id][
        "explanations"
    ]:

        for feature in row[
            "feature_attributions"
        ]:

            assert feature["real_world_evidence"] is False

            if feature["is_imputed"]:

                assert feature["raw_value"] is None

                assert (
                    feature["source_value_available"]
                    is False
                )


def test_total_attribution_inventory(artifact):

    count = sum(
        len(row["feature_attributions"])
        for experiment in artifact[
            "model_experiments"
        ]
        for row in experiment["explanations"]
    )

    assert count == 768


def test_artifact_digest(artifact):

    body = dict(artifact)

    recorded = body.pop("artifact_digest")

    assert recorded == digest(body)


def test_research_boundaries(artifact):

    boundaries = artifact[
        "research_boundaries"
    ]

    assert boundaries["tree_shap_executed"] is True

    assert boundaries[
        "actual_explanation_generation"
    ] is True

    assert boundaries[
        "test_predictive_evaluation"
    ] is False

    assert boundaries[
        "model_training_performed"
    ] is False

    assert boundaries["clinical_assessment"] is False


def test_structural_validation(artifact):

    validate_tree_shap_artifact(
        artifact,
        artifact,
    )


def test_modified_artifact_rejected(artifact):

    modified = deepcopy(artifact)

    modified["model_experiments"][0][
        "explanations"
    ][0]["feature_attributions"][0][
        "attribution_value"
    ] += 1.0

    with pytest.raises(
        TreeShapError,
        match="integrity mismatch",
    ):

        validate_tree_shap_artifact(
            modified,
            artifact,
        )


def test_rehashed_modification_rejected(artifact):

    modified = deepcopy(artifact)

    modified["model_experiments"][0][
        "explanations"
    ][0]["feature_attributions"][0][
        "attribution_value"
    ] += 1.0

    modified.pop("artifact_digest")

    modified["artifact_digest"] = digest(
        modified
    )

    with pytest.raises(
        TreeShapError,
        match="reconstruction mismatch",
    ):

        validate_tree_shap_artifact(
            modified,
            artifact,
        )


def test_invalid_additivity_rejected(artifact):

    modified = deepcopy(artifact)

    record = modified[
        "model_experiments"
    ][0]["explanations"][0]

    record["model_output"] += 1.0

    modified.pop("artifact_digest")

    modified["artifact_digest"] = digest(
        modified
    )

    with pytest.raises(
        TreeShapError,
        match="additivity validation failed",
    ):

        validate_tree_shap_artifact(
            modified,
            modified,
        )


def test_inconsistent_cross_model_samples(
    artifact,
):

    modified = deepcopy(artifact)

    modified["model_experiments"][1][
        "explanations"
    ][0]["observation_id"] = "OTHER-SYNTHETIC-ID"

    modified.pop("artifact_digest")

    modified["artifact_digest"] = digest(
        modified
    )

    with pytest.raises(
        TreeShapError,
        match="Cross-model evaluation sample mismatch",
    ):

        validate_tree_shap_artifact(
            modified,
            modified,
        )


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_summary_inventory(
    artifact,
    experiments,
    model_id,
):

    summary = summarize_model(
        experiments[model_id],
        artifact["feature_names"],
    )

    assert summary["explanation_count"] == 32

    assert summary["total_feature_attributions"] == 384

    assert (
        summary["observed_feature_attributions"]
        + summary["imputed_feature_attributions"]
    ) == 384

    assert summary["additivity_passed_count"] == 32


def test_artifact_idempotency(tmp_path, artifact):

    path = tmp_path / "attributions.json"

    assert write_tree_shap_artifact(
        artifact,
        path,
    ) == "CREATED"

    before = path.read_bytes()

    assert write_tree_shap_artifact(
        artifact,
        path,
    ) == "EXISTING_VERIFIED"

    assert path.read_bytes() == before


def test_existing_artifact_not_overwritten(
    tmp_path,
    artifact,
):

    path = tmp_path / "attributions.json"

    path.write_text(
        '{"invalid": true}',
        encoding="utf-8",
    )

    before = path.read_bytes()

    with pytest.raises(ValueError):

        write_tree_shap_artifact(
            artifact,
            path,
        )

    assert path.read_bytes() == before


# ---------------------------------------------------------
# Report generation tests
# ---------------------------------------------------------


@pytest.fixture(scope="module")
def report(tmp_path_factory, artifact):

    directory = tmp_path_factory.mktemp(
        "tree_shap"
    )

    path = directory / "attributions.json"

    write_tree_shap_artifact(
        artifact,
        path,
    )

    return assess_tree_shap(path)


def test_report_status(report):

    assert report["overall_status"] == (
        "PASS_WITH_LIMITATIONS"
    )


def test_report_totals(report):

    assert report["model_count"] == 2

    assert report["total_explanations"] == 64

    assert report["total_feature_attributions"] == 768


def test_report_checks(report):

    assert report["checks"]["additivity"] == "PASS"

    assert report["checks"][
        "deterministic_reconstruction"
    ] == "PASS"

    assert report["checks"][
        "cross_model_sample_alignment"
    ] == "PASS"


def test_report_digest(report):

    body = dict(report)

    recorded = body.pop("report_digest")

    assert recorded == digest(body)


def test_report_files(tmp_path, report):

    json_path, markdown_path = write_reports(
        report,
        tmp_path,
    )

    assert json_path.is_file()

    assert markdown_path.is_file()

    assert json.loads(
        json_path.read_text(
            encoding="utf-8"
        )
    ) == report


def test_markdown_research_disclosures(report):

    markdown = render_markdown(report)

    assert "probability space" in markdown

    assert "raw-margin space" in markdown

    assert "does not establish causal effects" in markdown