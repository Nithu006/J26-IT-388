from __future__ import annotations

import json
import sys

from itertools import combinations
from pathlib import Path

import numpy as np
import xgboost as xgb

from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import reference_logistic as logistic
import reference_random_forest as forest
import reference_xgboost as boosting
import reference_mlp as mlp

from reference_preprocessing import (
    ROOT_DIR,
    stable_digest,
    canonical_json,
    file_digest,
    read_json,
    write_json,
    require,
)

from validate_reference_logistic import (
    majority_baseline,
)

from validate_reference_random_forest import (
    load_verified_model as load_forest,
)

from validate_reference_mlp import (
    load_verified_model as load_mlp,
)


CONFIG_PATH = (
    ROOT_DIR
    / "configs/modeling/reference_comparison_config.json"
)

REPORT_DIR = ROOT_DIR / "reports/modeling"

PARTITIONS = ("train", "validation")

MODEL_IDS = (
    "c4-reference-logistic",
    "c4-reference-random-forest",
    "c4-reference-xgboost",
    "c4-reference-mlp",
)

MODELS = {
    MODEL_IDS[0]: (
        logistic,
        "reference_logistic",
        "model_parameters.json",
        ("model_parameters.json",),
    ),
    MODEL_IDS[1]: (
        forest,
        "reference_random_forest",
        "model_metadata.json",
        ("model_metadata.json", "model.joblib"),
    ),
    MODEL_IDS[2]: (
        boosting,
        "reference_xgboost",
        "model_metadata.json",
        ("model_metadata.json", "model.ubj"),
    ),
    MODEL_IDS[3]: (
        mlp,
        "reference_mlp",
        "model_metadata.json",
        ("model_metadata.json", "model.joblib"),
    ),
}

METRIC_NAMES = (
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "roc_auc",
    "average_precision",
    "brier_score",
    "log_loss",
)


def expected_configuration():

    return {
        "config_version": "reference-comparison-v1.0.0",
        "dataset_id": "DS11",
        "dataset_version": "1.0.0",
        "split_version": "1.0.0",
        "target_id": "REF-TARGET001",
        "candidate_models": list(MODEL_IDS),
        "evaluation_partitions": list(PARTITIONS),
        "classification_threshold": 0.5,
        "selection_partition": "validation",
        "primary_selection_metric": "roc_auc",
        "secondary_selection_metric": "brier_score",
        "final_tie_breaker": "model_id",
        "bootstrap": {
            "unit": "participant",
            "repetitions": 1000,
            "confidence_level": 0.95,
            "random_state": 42,
        },
        "permutation_importance": {
            "partition": "validation",
            "metric": "roc_auc",
            "repetitions": 10,
            "random_state": 42,
            "unit": "observation",
            "feature_space": "preprocessed",
        },
        "allow_test_evaluation": False,
        "allow_model_retraining": False,
        "allow_hyperparameter_tuning": False,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
    }


def load_config(path=CONFIG_PATH):

    config = read_json(Path(path))

    require(
        canonical_json(config)
        == canonical_json(expected_configuration()),
        "Unexpected model comparison configuration.",
    )

    return config


def artifact_directory(model_id):

    name = MODELS[model_id][1]

    return ROOT_DIR / "artifacts/modeling" / name


def report_path(model_id):

    name = MODELS[model_id][1]

    return REPORT_DIR / f"{name}_report.json"


def verify_digest(document, field):

    body = dict(document)

    digest = body.pop(field, None)

    require(
        isinstance(digest, str)
        and stable_digest(body) == digest,
        f"Invalid {field}.",
    )

    return digest


def preflight():

    load_config()

    for model_id, spec in MODELS.items():

        module, _, metadata_name, files = spec

        for name in (
            "load_config",
            "validate_config",
            "snapshot_model_sources",
            "matrix_digest",
        ):

            require(
                callable(getattr(module, name, None)),
                (
                    f"{model_id}: missing required "
                    f"existing function {name}."
                ),
            )

        config = module.load_config()

        require(
            not module.validate_config(config),
            f"{model_id}: invalid model configuration.",
        )

        require(
            config["preprocessing_profile"]
            in ("logistic_regression", "random_forest"),
            f"{model_id}: unsupported preprocessing profile.",
        )

        directory = artifact_directory(model_id)

        for filename in (*files, "model_manifest.json"):

            path = directory / filename

            require(
                path.is_file()
                and path.stat().st_size > 0,
                f"Missing or empty artifact: {path}",
            )

        manifest = read_json(
            directory / "model_manifest.json"
        )

        metadata = read_json(
            directory / metadata_name
        )

        verify_digest(manifest, "manifest_digest")

        verify_digest(metadata, "model_digest")

        verified_report = read_json(
            report_path(model_id)
        )

        verify_digest(
            verified_report,
            "report_digest",
        )

        require(
            set(verified_report["metrics"])
            == set(PARTITIONS),
            f"{model_id}: unexpected report partitions.",
        )

        if model_id == MODEL_IDS[0]:

            require(
                "model_file_digest" in manifest,
                "Logistic manifest format mismatch.",
            )

        else:

            require(
                set(manifest["artifact_file_digests"])
                == set(files),
                f"{model_id}: artifact manifest format mismatch.",
            )

        print(
            f"{model_id}: PASS "
            f"({config['preprocessing_profile']})"
        )

    return True


def snapshot_comparison_sources():

    model_sources = {}

    artifacts = {}

    reports = {}

    for model_id, spec in MODELS.items():

        module, _, _, files = spec

        model_sources[model_id] = (
            module.snapshot_model_sources()
        )

        directory = artifact_directory(model_id)

        artifacts[model_id] = {
            name: file_digest(directory / name)
            for name in (*files, "model_manifest.json")
        }

        reports[model_id] = file_digest(
            report_path(model_id)
        )

    return {
        "configuration_digest": file_digest(CONFIG_PATH),
        "implementation_digest": file_digest(
            Path(__file__)
        ),
        "model_sources": model_sources,
        "model_artifact_digests": artifacts,
        "model_report_digests": reports,
    }


def verify_alignment(reference, candidate):

    for partition in PARTITIONS:

        left = reference[partition]

        right = candidate[partition]

        for field in (
            "observation_ids",
            "participant_ids",
            "feature_names",
            "languages",
            "parameters_digest",
        ):

            require(
                left[field] == right[field],
                (
                    f"{partition}: comparison alignment "
                    f"mismatch in {field}."
                ),
            )

        require(
            left["partition"] == right["partition"]
            == partition,
            "Invalid comparison partition identity.",
        )

        require(
            np.array_equal(left["y"], right["y"]),
            f"{partition}: target alignment mismatch.",
        )

        require(
            np.array_equal(
                left["availability_mask"],
                right["availability_mask"],
            ),
            f"{partition}: availability mask mismatch.",
        )

    return True


def load_aligned_development():

    scaled, scaled_parameters = (
        logistic.load_development_data()
    )

    unscaled, unscaled_parameters = (
        forest.load_development_data()
    )

    require(
        scaled_parameters == unscaled_parameters,
        "Preprocessing parameter identity mismatch.",
    )

    verify_alignment(scaled, unscaled)

    for partition in PARTITIONS:

        logistic.validate_development_matrix(
            scaled[partition],
            partition,
        )

        forest.validate_development_matrix(
            unscaled[partition],
            partition,
        )

        mlp.validate_development_matrix(
            scaled[partition],
            partition,
        )

    require(
        not (
            set(scaled["train"]["participant_ids"])
            & set(scaled["validation"]["participant_ids"])
        ),
        "Participant overlap detected.",
    )

    return {
        "logistic_regression": scaled,
        "random_forest": unscaled,
    }, scaled_parameters


def verify_model_evidence(
    model_id,
    development,
    preprocessing,
    source_digests,
):

    module, _, metadata_name, files = MODELS[model_id]

    directory = artifact_directory(model_id)

    config = module.load_config()

    require(
        not module.validate_config(config),
        f"{model_id}: invalid configuration.",
    )

    metadata = read_json(directory / metadata_name)

    manifest = read_json(
        directory / "model_manifest.json"
    )

    original_report = read_json(report_path(model_id))

    verify_digest(metadata, "model_digest")

    verify_digest(manifest, "manifest_digest")

    verify_digest(original_report, "report_digest")

    expected = {
        "dataset_id": "DS11",
        "dataset_version": "1.0.0",
        "split_version": "1.0.0",
        "model_id": model_id,
        "model_version": config["model_version"],
        "configuration_digest": stable_digest(config),
        "source_digests": source_digests,
        "model_digest": metadata["model_digest"],
        "preprocessing_parameters_digest": (
            preprocessing["parameters_digest"]
        ),
        "training_matrix_digest": module.matrix_digest(
            development["train"]
        ),
        "validation_matrix_digest": module.matrix_digest(
            development["validation"]
        ),
        "training_partition": "train",
        "evaluation_partition": "validation",
        "training_observation_count": 2453,
        "validation_observation_count": 522,
        "test_predictive_evaluation_performed": False,
        "model_training_performed": True,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
    }

    for field, value in expected.items():

        require(
            field in manifest
            and canonical_json(manifest[field])
            == canonical_json(value),
            f"{model_id}: manifest mismatch in {field}.",
        )

    if model_id == MODEL_IDS[0]:

        require(
            manifest["model_file_digest"]
            == file_digest(directory / metadata_name),
            "Logistic parameter file digest mismatch.",
        )

    else:

        expected_files = {
            name: file_digest(directory / name)
            for name in files
        }

        require(
            manifest["artifact_file_digests"]
            == expected_files,
            f"{model_id}: artifact digest mismatch.",
        )

    expected_metadata = {
        "model_id": model_id,
        "model_version": config["model_version"],
        "feature_names": development["train"]["feature_names"],
        "feature_count": 12,
        "classes": [0, 1],
        "training_partition": "train",
        "training_observation_count": 2453,
        "training_participant_count": 210,
        "training_matrix_digest": expected[
            "training_matrix_digest"
        ],
        "preprocessing_parameters_digest": expected[
            "preprocessing_parameters_digest"
        ],
        "classification_threshold": 0.5,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
    }

    for field, value in expected_metadata.items():

        require(
            field in metadata
            and canonical_json(metadata[field])
            == canonical_json(value),
            f"{model_id}: metadata mismatch in {field}.",
        )

    require(
        original_report["model_id"] == model_id
        and original_report["dataset_id"] == "DS11"
        and original_report["model_digest"]
        == metadata["model_digest"]
        and original_report["manifest_integrity"] == "PASS"
        and original_report["overall_status"]
        == "PASS_WITH_LIMITATIONS",
        f"{model_id}: incompatible validation evidence.",
    )

    boundaries = original_report["verification_boundaries"]

    require(
        boundaries["test_predictive_evaluation_performed"]
        is False
        and boundaries["clinical_assessment"] is False,
        f"{model_id}: invalid research boundaries.",
    )

    return metadata, original_report


def load_native_xgboost(directory, feature_names):

    booster = xgb.Booster()

    booster.load_model(str(directory / "model.ubj"))

    booster.set_param({"nthread": 1})

    require(
        booster.num_features() == 12,
        "XGBoost feature count mismatch.",
    )

    configured = json.loads(
        booster.save_config()
    )

    require(
        configured["learner"]["objective"]["name"]
        == "binary:logistic",
        "Unexpected XGBoost objective.",
    )

    require(
        booster.feature_names is None
        or booster.feature_names == feature_names,
        "XGBoost feature name mismatch.",
    )

    def predict(X):

        return booster.inplace_predict(
            np.asarray(X),
        )

    return predict


def load_predictor(
    model_id,
    development,
    preprocessing,
    source_digests,
):

    metadata, original_report = verify_model_evidence(
        model_id,
        development,
        preprocessing,
        source_digests,
    )

    directory = artifact_directory(model_id)

    if model_id == MODEL_IDS[0]:

        logistic.validate_model_parameters(metadata)

        def predict(X):

            return logistic.predict_probability(
                X,
                metadata,
            )

    elif model_id == MODEL_IDS[1]:

        verified, classifier = load_forest(
            directory,
            development,
            preprocessing,
            source_digests,
        )

        require(
            verified == metadata,
            "Forest verified metadata mismatch.",
        )

        def predict(X):

            return classifier.predict_proba(X)[:, 1]

    elif model_id == MODEL_IDS[2]:

        predict = load_native_xgboost(
            directory,
            metadata["feature_names"],
        )

    elif model_id == MODEL_IDS[3]:

        verified, classifier = load_mlp(
            directory,
            development,
            preprocessing,
            source_digests,
        )

        require(
            verified == metadata,
            "MLP verified metadata mismatch.",
        )

        def predict(X):

            return mlp.classifier_probability(
                X,
                classifier,
            )

    else:

        raise ValueError("Unknown comparison model.")

    return predict, metadata, original_report


def validated_probabilities(predict, X):

    X = np.asarray(X, dtype=np.float64)

    require(
        X.ndim == 2
        and X.shape[1] == 12
        and X.shape[0] > 0
        and np.isfinite(X).all(),
        "Invalid comparison feature matrix.",
    )

    probabilities = np.asarray(
        predict(X),
        dtype=np.float64,
    )

    require(
        probabilities.shape == (len(X),)
        and np.isfinite(probabilities).all()
        and np.all(probabilities >= 0)
        and np.all(probabilities <= 1),
        "Invalid comparison probabilities.",
    )

    return probabilities


def verify_metric_equivalence(
    calculated,
    original,
):

    for partition in PARTITIONS:

        current = calculated[partition]

        previous = original[partition]

        for field in (
            "observation_count",
            "classification_threshold",
            "confusion_matrix",
        ):

            require(
                current[field] == previous[field],
                f"{partition}: metric mismatch in {field}.",
            )

        for metric in METRIC_NAMES:

            require(
                np.isclose(
                    current[metric],
                    previous[metric],
                    rtol=1e-6,
                    atol=1e-7,
                ),
                (
                    f"{partition}: previous report "
                    f"mismatch in {metric}."
                ),
            )

    return True


def generalization_gaps(metrics):

    train = metrics["train"]

    validation = metrics["validation"]

    return {
        "accuracy_train_minus_validation": (
            train["accuracy"] - validation["accuracy"]
        ),
        "f1_train_minus_validation": (
            train["f1"] - validation["f1"]
        ),
        "roc_auc_train_minus_validation": (
            train["roc_auc"] - validation["roc_auc"]
        ),
        "brier_validation_minus_train": (
            validation["brier_score"]
            - train["brier_score"]
        ),
        "log_loss_validation_minus_train": (
            validation["log_loss"]
            - train["log_loss"]
        ),
    }


def percentile_interval(values, confidence_level=0.95):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    require(
        values.ndim == 1
        and values.size > 0
        and np.isfinite(values).all(),
        "Invalid bootstrap distribution.",
    )

    alpha = (1 - confidence_level) / 2

    return {
        "lower": float(np.quantile(values, alpha)),
        "upper": float(
            np.quantile(values, 1 - alpha)
        ),
    }


def participant_bootstrap(
    y,
    probabilities,
    participant_ids,
    *,
    repetitions=1000,
    random_state=42,
    confidence_level=0.95,
):

    y = np.asarray(y)

    participant_ids = np.asarray(participant_ids)

    require(
        y.ndim == 1
        and y.shape == participant_ids.shape
        and set(y.tolist()) == {0, 1},
        "Invalid participant bootstrap inputs.",
    )

    require(
        type(repetitions) is int
        and repetitions > 0
        and 0 < confidence_level < 1,
        "Invalid bootstrap settings.",
    )

    ids = sorted(probabilities)

    require(
        len(ids) >= 2,
        "At least two models are required.",
    )

    scores = {}

    for model_id in ids:

        scores[model_id] = np.asarray(
            probabilities[model_id],
            dtype=np.float64,
        )

        p = scores[model_id]

        require(
            p.shape == y.shape
            and np.isfinite(p).all()
            and np.all(p >= 0)
            and np.all(p <= 1),
            "Invalid bootstrap model scores.",
        )

    participants = sorted(set(participant_ids.tolist()))

    require(
        len(participants) >= 2,
        "At least two participants are required.",
    )

    groups = [
        np.flatnonzero(
            participant_ids == participant
        )
        for participant in participants
    ]

    rng = np.random.default_rng(random_state)

    distributions = {
        model_id: []
        for model_id in ids
    }

    skipped = 0

    for _ in range(repetitions):

        selected = rng.integers(
            0,
            len(groups),
            size=len(groups),
        )

        indices = np.concatenate([
            groups[index]
            for index in selected
        ])

        sampled_y = y[indices]

        if len(np.unique(sampled_y)) < 2:

            skipped += 1

            continue

        for model_id in ids:

            auc = roc_auc_score(
                sampled_y,
                scores[model_id][indices],
            )

            distributions[model_id].append(float(auc))

    valid = repetitions - skipped

    require(
        valid >= max(1, int(np.ceil(repetitions * 0.9))),
        "Too many degenerate bootstrap samples.",
    )

    point_estimates = {
        model_id: float(
            roc_auc_score(y, scores[model_id])
        )
        for model_id in ids
    }

    intervals = {
        model_id: {
            "point_estimate": point_estimates[model_id],
            **percentile_interval(
                distributions[model_id],
                confidence_level,
            ),
        }
        for model_id in ids
    }

    paired = []

    for first, second in combinations(ids, 2):

        differences = (
            np.asarray(distributions[first])
            - np.asarray(distributions[second])
        )

        interval = percentile_interval(
            differences,
            confidence_level,
        )

        paired.append({
            "first_model_id": first,
            "second_model_id": second,
            "auc_difference_first_minus_second": (
                point_estimates[first]
                - point_estimates[second]
            ),
            **interval,
            "interval_contains_zero": bool(
                interval["lower"] <= 0
                <= interval["upper"]
            ),
        })

    return {
        "unit": "participant",
        "method": "paired_cluster_percentile_bootstrap",
        "participant_count": len(participants),
        "requested_repetitions": repetitions,
        "valid_repetitions": valid,
        "skipped_repetitions": skipped,
        "confidence_level": confidence_level,
        "random_state": random_state,
        "roc_auc_intervals": intervals,
        "paired_auc_differences": paired,
    }


def permutation_importance(
    predictors,
    development,
    *,
    repetitions=10,
    random_state=42,
):

    require(
        set(predictors) == set(development),
        "Permutation model inventory mismatch.",
    )

    require(
        type(repetitions) is int and repetitions > 0,
        "Invalid permutation repetition count.",
    )

    ids = sorted(predictors)

    reference = development[ids[0]]

    require(
        reference["partition"] == "validation",
        "Permutation evaluation requires validation.",
    )

    y = reference["y"]

    names = list(reference["feature_names"])

    require(
        len(names) == 12
        and len(set(names)) == 12,
        "Invalid permutation feature inventory.",
    )

    baselines = {}

    results = {
        model_id: []
        for model_id in ids
    }

    for model_id in ids:

        data = development[model_id]

        require(
            data["partition"] == "validation"
            and data["feature_names"] == names
            and data["observation_ids"]
            == reference["observation_ids"]
            and data["participant_ids"]
            == reference["participant_ids"]
            and np.array_equal(data["y"], y),
            "Permutation data alignment mismatch.",
        )

        baselines[model_id] = float(
            roc_auc_score(
                y,
                validated_probabilities(
                    predictors[model_id],
                    data["X"],
                ),
            )
        )

    rng = np.random.default_rng(random_state)

    for column, name in enumerate(names):

        # Shared permutations across all candidate models.
        orders = [
            rng.permutation(len(y))
            for _ in range(repetitions)
        ]

        for model_id in ids:

            matrix = development[model_id]["X"]

            drops = []

            for order in orders:

                modified = matrix.copy()

                modified[:, column] = (
                    matrix[order, column]
                )

                probabilities = validated_probabilities(
                    predictors[model_id],
                    modified,
                )

                score = float(
                    roc_auc_score(y, probabilities)
                )

                drops.append(
                    baselines[model_id] - score
                )

            results[model_id].append({
                "feature_name": name,
                "mean_auc_drop": float(np.mean(drops)),
                "std_auc_drop": float(np.std(drops)),
                "repeated_auc_drops": drops,
            })

    for model_id in ids:

        results[model_id].sort(
            key=lambda row: (
                -row["mean_auc_drop"],
                row["feature_name"],
            )
        )

    return {
        "method": "single_feature_permutation",
        "metric": "roc_auc",
        "partition": "validation",
        "unit": "observation",
        "feature_space": "preprocessed",
        "repetitions": repetitions,
        "random_state": random_state,
        "baseline_roc_auc": baselines,
        "feature_importances": results,
        "is_local_attribution": False,
        "is_causal_explanation": False,
    }


def select_reference_candidate(model_results):

    require(
        bool(model_results),
        "No model candidates supplied.",
    )

    ranking = sorted(
        model_results,
        key=lambda model_id: (
            -model_results[model_id]["metrics"][
                "validation"
            ]["roc_auc"],
            model_results[model_id]["metrics"][
                "validation"
            ]["brier_score"],
            model_id,
        ),
    )

    return {
        "selection_status": "PROVISIONAL",
        "selection_partition": "validation",
        "primary_metric": "roc_auc",
        "secondary_metric": "brier_score",
        "final_tie_breaker": "model_id",
        "ranking": ranking,
        "selected_model_id": ranking[0],
        "statistical_superiority_established": False,
        "test_evaluation_performed": False,
    }


def assess_comparison():

    config = load_config()

    before = snapshot_comparison_sources()

    profiles, preprocessing = load_aligned_development()

    input_before = {
        profile: {
            partition: forest.matrix_digest(data[partition])
            for partition in PARTITIONS
        }
        for profile, data in profiles.items()
    }

    reference = profiles["logistic_regression"]

    results = {}

    predictors = {}

    validation_data = {}

    validation_probabilities = {}

    with threadpool_limits(limits=1):

        for model_id in MODEL_IDS:

            module = MODELS[model_id][0]

            model_config = module.load_config()

            profile = model_config["preprocessing_profile"]

            development = profiles[profile]

            (
                predict,
                metadata,
                original_report,
            ) = load_predictor(
                model_id,
                development,
                preprocessing,
                before["model_sources"][model_id],
            )

            metrics = {}

            for partition in PARTITIONS:

                data = development[partition]

                probabilities = validated_probabilities(
                    predict,
                    data["X"],
                )

                metrics[partition] = (
                    logistic.calculate_metrics(
                        data["y"],
                        probabilities,
                        0.5,
                    )
                )

                if partition == "validation":

                    validation_probabilities[
                        model_id
                    ] = probabilities

            verify_metric_equivalence(
                metrics,
                original_report["metrics"],
            )

            results[model_id] = {
                "model_digest": metadata["model_digest"],
                "preprocessing_profile": profile,
                "metrics": metrics,
                "generalization_gaps": (
                    generalization_gaps(metrics)
                ),
                "previous_report_equivalence": "PASS",
                "convergence_warnings": metadata.get(
                    "convergence_warnings",
                    [],
                ),
                "training_stop_status": metadata.get(
                    "training_stop_status",
                    "NOT_RECORDED",
                ),
            }

            predictors[model_id] = predict

            validation_data[model_id] = (
                development["validation"]
            )

        bootstrap = participant_bootstrap(
            reference["validation"]["y"],
            validation_probabilities,
            reference["validation"]["participant_ids"],
            repetitions=config["bootstrap"]["repetitions"],
            random_state=config["bootstrap"]["random_state"],
            confidence_level=config["bootstrap"][
                "confidence_level"
            ],
        )

        importance = permutation_importance(
            predictors,
            validation_data,
            repetitions=config["permutation_importance"][
                "repetitions"
            ],
            random_state=config["permutation_importance"][
                "random_state"
            ],
        )

    require(
        before == snapshot_comparison_sources(),
        "Comparison modified model sources or artifacts.",
    )

    require(
        input_before == {
            profile: {
                partition: forest.matrix_digest(
                    data[partition]
                )
                for partition in PARTITIONS
            }
            for profile, data in profiles.items()
        },
        "Comparison modified development inputs.",
    )

    report = {
        "report_version": "1.0.0",
        "comparison_version": config["config_version"],
        "dataset_id": "DS11",
        "target_id": "REF-TARGET001",
        "overall_status": "PASS_WITH_LIMITATIONS",
        "candidate_model_count": 4,
        "training_observation_count": 2453,
        "validation_observation_count": 522,
        "validation_participant_count": 45,
        "model_results": results,
        "majority_baseline": majority_baseline(
            reference["train"],
            reference["validation"],
        ),
        "participant_bootstrap": bootstrap,
        "permutation_importance": importance,
        "model_selection": select_reference_candidate(
            results
        ),
        "source_digests": before,
        "data_alignment": "PASS",
        "source_preservation": "PASS",
        "artifact_preservation": "PASS",
        "input_preservation": "PASS",
        "verification_boundaries": {
            "data_origin": "synthetic",
            "new_model_training_performed": False,
            "hyperparameter_tuning_performed": False,
            "test_predictive_evaluation_performed": False,
            "clinical_assessment": False,
            "probability_calibration": "NOT_EVALUATED",
            "complete_target_leakage_prevention": (
                "NOT_ESTABLISHED"
            ),
            "external_generalization": "NOT_EVALUATED",
            "actual_shap_generated": False,
            "actual_lime_generated": False,
            "integrated_gradients_generated": False,
        },
    }

    report["report_digest"] = stable_digest(report)

    return report


def render_markdown(report):

    results = report["model_results"]

    selection = report["model_selection"]

    bootstrap = report["participant_bootstrap"]

    lines = [
        "# C4 Comparative Reference Model Evaluation",
        "",
        f"- Dataset: {report['dataset_id']}",
        f"- Overall status: {report['overall_status']}",
        f"- Candidate models: {len(results)}",
        "",
        "## Validation performance",
        "",
        "| Model | Accuracy | F1 | ROC-AUC | AP | Brier | Log loss |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for model_id in selection["ranking"]:

        metrics = results[model_id]["metrics"]["validation"]

        lines.append(
            f"| {model_id} | "
            f"{metrics['accuracy']:.6f} | "
            f"{metrics['f1']:.6f} | "
            f"{metrics['roc_auc']:.6f} | "
            f"{metrics['average_precision']:.6f} | "
            f"{metrics['brier_score']:.6f} | "
            f"{metrics['log_loss']:.6f} |"
        )

    lines.extend([
        "",
        "## Training-validation gaps",
        "",
        "| Model | Accuracy gap | F1 gap | ROC-AUC gap |",
        "|---|---:|---:|---:|",
    ])

    for model_id in selection["ranking"]:

        gaps = results[model_id]["generalization_gaps"]

        lines.append(
            f"| {model_id} | "
            f"{gaps['accuracy_train_minus_validation']:.6f} | "
            f"{gaps['f1_train_minus_validation']:.6f} | "
            f"{gaps['roc_auc_train_minus_validation']:.6f} |"
        )

    lines.extend([
        "",
        "## Participant bootstrap ROC-AUC intervals",
        "",
        f"- Participants: {bootstrap['participant_count']}",
        f"- Valid repetitions: {bootstrap['valid_repetitions']}",
        f"- Skipped repetitions: {bootstrap['skipped_repetitions']}",
        "- Nominal confidence level: 95%",
        "",
        "| Model | ROC-AUC | Lower | Upper |",
        "|---|---:|---:|---:|",
    ])

    for model_id in selection["ranking"]:

        interval = bootstrap["roc_auc_intervals"][model_id]

        lines.append(
            f"| {model_id} | "
            f"{interval['point_estimate']:.6f} | "
            f"{interval['lower']:.6f} | "
            f"{interval['upper']:.6f} |"
        )

    lines.extend([
        "",
        "## Paired ROC-AUC differences",
        "",
        "| First model | Second model | Difference | Lower | Upper | Contains zero |",
        "|---|---|---:|---:|---:|---|",
    ])

    for pair in bootstrap["paired_auc_differences"]:

        lines.append(
            f"| {pair['first_model_id']} | "
            f"{pair['second_model_id']} | "
            f"{pair['auc_difference_first_minus_second']:.6f} | "
            f"{pair['lower']:.6f} | "
            f"{pair['upper']:.6f} | "
            f"{pair['interval_contains_zero']} |"
        )

    lines.extend([
        "",
        "## Permutation importance",
        "",
        "Mean validation ROC-AUC decrease after "
        "shuffling one preprocessed feature.",
        "",
    ])

    for model_id in selection["ranking"]:

        lines.extend([
            f"### {model_id}",
            "",
            "| Feature | Mean AUC drop | SD |",
            "|---|---:|---:|",
        ])

        for row in report["permutation_importance"][
            "feature_importances"
        ][model_id]:

            lines.append(
                f"| {row['feature_name']} | "
                f"{row['mean_auc_drop']:.6f} | "
                f"{row['std_auc_drop']:.6f} |"
            )

        lines.append("")

    lines.extend([
        "",
        "## Training diagnostics",
        "",
    ])

    for model_id in selection["ranking"]:

        result = results[model_id]

        lines.extend([
            f"- {model_id}: "
            f"{result['training_stop_status']}",
            f"  - Recorded convergence warnings: "
            f"{result['convergence_warnings']}",
        ])

    lines.extend([
        "",
        "## Provisional reference model selection",
        "",
        f"- Selected model: {selection['selected_model_id']}",
        "- Primary metric: validation ROC-AUC",
        "- Secondary metric: lower validation Brier score",
        "- Statistical superiority: not established",
        "",
        "## Research limitations",
        "",
        "- Synthetic benchmark only.",
        "- Bootstrap uncertainty is conditional on fitted models.",
        "- Paired intervals are exploratory and are not "
        "adjusted for multiple comparisons.",
        "- Permutation importance is descriptive, global, "
        "and not a causal or local attribution.",
        "- Observation-level permutation may disrupt "
        "feature and participant dependencies.",
        "- Test predictive evaluation: not performed.",
        "- Hyperparameter tuning: not performed.",
        "- Clinical validity: not established.",
        "",
        "## Report integrity",
        "",
        f"- Report digest: `{report['report_digest']}`",
        "",
    ])

    return "\n".join(lines)


def write_reports(report, output_dir=REPORT_DIR):

    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = (
        output_dir / "reference_comparison_report.json"
    )

    markdown_path = (
        output_dir / "reference_comparison_report.md"
    )

    write_json(json_path, report)

    markdown_path.write_text(
        render_markdown(report),
        encoding="utf-8",
    )

    return json_path, markdown_path


def print_summary(report):

    print("\nVALIDATION PERFORMANCE")

    for model_id in report["model_selection"]["ranking"]:

        metrics = report["model_results"][model_id][
            "metrics"
        ]["validation"]

        print(
            f"{model_id}: "
            f"Accuracy={metrics['accuracy']:.6f}, "
            f"F1={metrics['f1']:.6f}, "
            f"AUC={metrics['roc_auc']:.6f}, "
            f"Brier={metrics['brier_score']:.6f}"
        )

    bootstrap = report["participant_bootstrap"]

    print(
        "\nValid bootstrap repetitions:",
        bootstrap["valid_repetitions"],
    )

    print(
        "Paired comparisons:",
        len(bootstrap["paired_auc_differences"]),
    )

    print("Model-agnostic permutation importance: PASSED")

    print(
        "Provisional reference model:",
        report["model_selection"]["selected_model_id"],
    )

    print("Source preservation: PASSED")
    print("Artifact preservation: PASSED")
    print("Input preservation: PASSED")
    print("Test predictive evaluation: false")
    print("Clinical assessment: false")

    print(
        "Overall status:",
        report["overall_status"],
    )


def main():

    print("=" * 65)
    print("C4 - COMPARATIVE REFERENCE MODEL EVALUATION")
    print("=" * 65)

    try:

        if sys.argv[1:] == ["--preflight"]:

            preflight()

            print("\nComparison preflight: PASSED")

            return 0

        require(
            not sys.argv[1:],
            "Unsupported comparison arguments.",
        )

        preflight()

        report = assess_comparison()

        json_path, markdown_path = write_reports(report)

        print_summary(report)

        print("\nJSON report:", json_path)

        print("Markdown report:", markdown_path)

        return 0

    except Exception as error:

        print(
            f"COMPARISON FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())