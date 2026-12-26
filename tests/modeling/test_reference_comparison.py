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

import reference_comparison as comparison


def synthetic_validation():

    y = np.tile([0, 1], 12)

    X = np.zeros((24, 12), dtype=np.float64)

    X[:, 0] = y

    return {
        "partition": "validation",
        "profile": "logistic_regression",
        "feature_names": [
            f"feature_{index}"
            for index in range(12)
        ],
        "observation_ids": [
            f"OBS-{index}"
            for index in range(24)
        ],
        "participant_ids": [
            f"PART-{index // 4}"
            for index in range(24)
        ],
        "languages": ["en"] * 24,
        "parameters_digest": "fixture-digest",
        "availability_mask": np.ones(
            (24, 12),
            dtype=np.int64,
        ),
        "X": X,
        "y": y,
    }


def fixture_predictor(X):

    return 0.1 + 0.8 * X[:, 0]


@pytest.fixture
def data():

    return synthetic_validation()


@pytest.fixture
def probabilities(data):

    y = data["y"]

    return {
        "model-a": 0.1 + 0.8 * y,
        "model-b": 0.1 + 0.8 * y,
        "model-c": 0.9 - 0.8 * y,
        "model-d": np.full(len(y), 0.5),
    }


@pytest.fixture
def bootstrap(data, probabilities):

    return comparison.participant_bootstrap(
        data["y"],
        probabilities,
        data["participant_ids"],
        repetitions=100,
        random_state=42,
    )


@pytest.fixture
def importance(data):

    return comparison.permutation_importance(
        {
            "model-a": fixture_predictor,
            "model-b": fixture_predictor,
        },
        {
            "model-a": deepcopy(data),
            "model-b": deepcopy(data),
        },
        repetitions=10,
        random_state=42,
    )


def test_exact_configuration():

    assert (
        comparison.load_config()
        == comparison.expected_configuration()
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("allow_test_evaluation", True),
        ("allow_model_retraining", True),
        ("allow_hyperparameter_tuning", True),
        ("is_clinical_assessment", True),
        ("classification_threshold", 0.8),
        ("selection_partition", "test"),
        ("primary_selection_metric", "accuracy"),
        ("dataset_id", "DS10"),
        ("target_id", "INVALID"),
    ],
)
def test_invalid_configuration(
    tmp_path,
    field,
    value,
):

    config = comparison.expected_configuration()

    config[field] = value

    path = tmp_path / "config.json"

    comparison.write_json(path, config)

    with pytest.raises(ValueError):

        comparison.load_config(path)


def test_valid_digest():

    document = {
        "dataset_id": "DS11",
        "value": 123,
    }

    document["report_digest"] = (
        comparison.stable_digest(document)
    )

    assert comparison.verify_digest(
        document,
        "report_digest",
    ) == document["report_digest"]


def test_mutated_digest_rejected():

    document = {"value": 1}

    document["report_digest"] = (
        comparison.stable_digest(document)
    )

    document["value"] = 2

    with pytest.raises(ValueError):

        comparison.verify_digest(
            document,
            "report_digest",
        )


def test_probability_validation(data):

    result = comparison.validated_probabilities(
        fixture_predictor,
        data["X"],
    )

    assert result.shape == (24,)

    assert (result >= 0).all()

    assert (result <= 1).all()


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -0.1, 1.1],
)
def test_invalid_probabilities_rejected(
    data,
    value,
):

    def invalid_predictor(X):

        return np.full(len(X), value)

    with pytest.raises(ValueError):

        comparison.validated_probabilities(
            invalid_predictor,
            data["X"],
        )


def test_invalid_probability_dimensions(data):

    def invalid_predictor(X):

        return np.zeros((len(X), 2))

    with pytest.raises(ValueError):

        comparison.validated_probabilities(
            invalid_predictor,
            data["X"],
        )


def test_invalid_feature_dimensions():

    with pytest.raises(ValueError):

        comparison.validated_probabilities(
            fixture_predictor,
            np.zeros((5, 11)),
        )


def test_bootstrap_inventory(bootstrap):

    assert bootstrap["participant_count"] == 6

    assert bootstrap["requested_repetitions"] == 100

    assert bootstrap["valid_repetitions"] == 100

    assert bootstrap["skipped_repetitions"] == 0

    assert bootstrap["unit"] == "participant"


def test_bootstrap_model_count(bootstrap):

    assert len(bootstrap["roc_auc_intervals"]) == 4


def test_bootstrap_pair_count(bootstrap):

    assert len(
        bootstrap["paired_auc_differences"]
    ) == 6


def test_perfect_model_interval(bootstrap):

    interval = bootstrap["roc_auc_intervals"][
        "model-a"
    ]

    assert interval["point_estimate"] == 1.0

    assert interval["lower"] == 1.0

    assert interval["upper"] == 1.0


def test_constant_model_interval(bootstrap):

    interval = bootstrap["roc_auc_intervals"][
        "model-d"
    ]

    assert interval["point_estimate"] == 0.5

    assert interval["lower"] == 0.5

    assert interval["upper"] == 0.5


def test_identical_model_paired_difference(
    bootstrap,
):

    pair = next(
        row
        for row in bootstrap["paired_auc_differences"]
        if row["first_model_id"] == "model-a"
        and row["second_model_id"] == "model-b"
    )

    assert (
        pair["auc_difference_first_minus_second"]
        == 0.0
    )

    assert pair["lower"] == 0.0

    assert pair["upper"] == 0.0

    assert pair["interval_contains_zero"] is True


def test_perfect_vs_reversed_pair(bootstrap):

    pair = next(
        row
        for row in bootstrap["paired_auc_differences"]
        if row["first_model_id"] == "model-a"
        and row["second_model_id"] == "model-c"
    )

    assert (
        pair["auc_difference_first_minus_second"]
        == 1.0
    )

    assert pair["interval_contains_zero"] is False


def test_bootstrap_determinism(
    data,
    probabilities,
    bootstrap,
):

    repeated = comparison.participant_bootstrap(
        data["y"],
        probabilities,
        data["participant_ids"],
        repetitions=100,
        random_state=42,
    )

    assert bootstrap == repeated


def test_single_class_bootstrap_rejected(
    data,
    probabilities,
):

    with pytest.raises(ValueError):

        comparison.participant_bootstrap(
            np.zeros(24, dtype=int),
            probabilities,
            data["participant_ids"],
        )


def test_misaligned_bootstrap_inputs_rejected(
    data,
    probabilities,
):

    with pytest.raises(ValueError):

        comparison.participant_bootstrap(
            data["y"],
            probabilities,
            data["participant_ids"][:-1],
        )


def test_bootstrap_invalid_probability_shape(
    data,
    probabilities,
):

    changed = dict(probabilities)

    changed["model-a"] = np.zeros(23)

    with pytest.raises(ValueError):

        comparison.participant_bootstrap(
            data["y"],
            changed,
            data["participant_ids"],
        )


def test_percentile_interval():

    result = comparison.percentile_interval(
        [0.1, 0.2, 0.3, 0.4]
    )

    assert result["lower"] <= result["upper"]

    assert result["lower"] >= 0.1

    assert result["upper"] <= 0.4


def test_permutation_feature_inventory(
    importance,
):

    assert len(
        importance["feature_importances"]["model-a"]
    ) == 12


def test_permutation_repetition_inventory(
    importance,
):

    for row in importance["feature_importances"][
        "model-a"
    ]:

        assert len(
            row["repeated_auc_drops"]
        ) == 10


def test_permutation_informative_feature(
    importance,
):

    first = importance["feature_importances"][
        "model-a"
    ][0]

    assert first["feature_name"] == "feature_0"

    assert first["mean_auc_drop"] > 0


def test_permutation_constant_features(
    importance,
):

    rows = importance["feature_importances"][
        "model-a"
    ]

    for row in rows:

        if row["feature_name"] != "feature_0":

            assert row["mean_auc_drop"] == 0.0


def test_shared_permutation_orders(
    importance,
):

    assert (
        importance["feature_importances"]["model-a"]
        == importance["feature_importances"]["model-b"]
    )


def test_permutation_preserves_input(data):

    before = data["X"].copy()

    comparison.permutation_importance(
        {"model-a": fixture_predictor},
        {"model-a": data},
        repetitions=3,
    )

    np.testing.assert_array_equal(
        before,
        data["X"],
    )


def test_permutation_rejects_test_partition(data):

    data["partition"] = "test"

    with pytest.raises(ValueError):

        comparison.permutation_importance(
            {"model-a": fixture_predictor},
            {"model-a": data},
        )


def test_permutation_metadata(importance):

    assert importance[
        "is_local_attribution"
    ] is False

    assert importance[
        "is_causal_explanation"
    ] is False

    assert importance[
        "feature_space"
    ] == "preprocessed"


def test_generalization_gap_calculation():

    metrics = {
        "train": {
            "accuracy": 0.9,
            "f1": 0.8,
            "roc_auc": 0.95,
            "brier_score": 0.1,
            "log_loss": 0.2,
        },
        "validation": {
            "accuracy": 0.7,
            "f1": 0.6,
            "roc_auc": 0.8,
            "brier_score": 0.2,
            "log_loss": 0.4,
        },
    }

    gaps = comparison.generalization_gaps(metrics)

    assert gaps[
        "accuracy_train_minus_validation"
    ] == pytest.approx(0.2)

    assert gaps[
        "roc_auc_train_minus_validation"
    ] == pytest.approx(0.15)

    assert gaps[
        "brier_validation_minus_train"
    ] == pytest.approx(0.1)


def candidate(auc, brier):

    return {
        "metrics": {
            "validation": {
                "roc_auc": auc,
                "brier_score": brier,
            },
        },
    }


def test_primary_selection_metric():

    models = {
        "model-a": candidate(0.85, 0.20),
        "model-b": candidate(0.90, 0.30),
    }

    result = comparison.select_reference_candidate(
        models
    )

    assert result["selected_model_id"] == "model-b"


def test_secondary_selection_metric():

    models = {
        "model-a": candidate(0.85, 0.20),
        "model-b": candidate(0.85, 0.10),
    }

    result = comparison.select_reference_candidate(
        models
    )

    assert result["selected_model_id"] == "model-b"


def test_final_tie_breaker():

    models = {
        "model-b": candidate(0.85, 0.20),
        "model-a": candidate(0.85, 0.20),
    }

    result = comparison.select_reference_candidate(
        models
    )

    assert result["selected_model_id"] == "model-a"


def test_selection_is_provisional():

    result = comparison.select_reference_candidate(
        {"model-a": candidate(0.85, 0.20)}
    )

    assert result["selection_status"] == "PROVISIONAL"

    assert result[
        "statistical_superiority_established"
    ] is False

    assert result[
        "test_evaluation_performed"
    ] is False


def test_empty_model_selection_rejected():

    with pytest.raises(ValueError):

        comparison.select_reference_candidate({})


def aligned_partitions():

    validation = synthetic_validation()

    training = deepcopy(validation)

    training["partition"] = "train"

    return {
        "train": training,
        "validation": validation,
    }


def test_valid_alignment():

    development = aligned_partitions()

    assert comparison.verify_alignment(
        development,
        deepcopy(development),
    )


@pytest.mark.parametrize(
    "field",
    [
        "observation_ids",
        "participant_ids",
        "feature_names",
        "languages",
        "parameters_digest",
        "y",
        "availability_mask",
    ],
)
def test_alignment_mismatch_rejected(field):

    reference = aligned_partitions()

    candidate_data = deepcopy(reference)

    changed = candidate_data["validation"]

    if field == "parameters_digest":

        changed[field] = "invalid"

    elif field == "y":

        changed[field][0] = 1

    elif field == "availability_mask":

        changed[field][0, 0] = 0

    else:

        changed[field][0] = "invalid"

    with pytest.raises(ValueError):

        comparison.verify_alignment(
            reference,
            candidate_data,
        )


def test_metric_equivalence(data):

    metrics = comparison.logistic.calculate_metrics(
        data["y"],
        fixture_predictor(data["X"]),
        0.5,
    )

    development = {
        "train": deepcopy(metrics),
        "validation": deepcopy(metrics),
    }

    assert comparison.verify_metric_equivalence(
        development,
        deepcopy(development),
    )


def test_metric_mismatch_rejected(data):

    metrics = comparison.logistic.calculate_metrics(
        data["y"],
        fixture_predictor(data["X"]),
        0.5,
    )

    development = {
        "train": deepcopy(metrics),
        "validation": deepcopy(metrics),
    }

    changed = deepcopy(development)

    changed["validation"]["roc_auc"] = 0.5

    with pytest.raises(ValueError):

        comparison.verify_metric_equivalence(
            development,
            changed,
        )