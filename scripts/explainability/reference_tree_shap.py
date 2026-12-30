from __future__ import annotations

import argparse
import sys

from importlib.metadata import version

import numpy as np
import shap

from packaging.requirements import Requirement

from scipy.special import expit

from reference_explanation_model import (
    INTERFACE_VERSION as MODEL_INTERFACE_VERSION,
    ReferenceExplanationContext,
    validate_matrix,
    verify_embedded_digest,
)

from reference_explanation_samples import (
    ROOT_DIR,
    FEATURE_COUNT,
    BACKGROUND_SIZE,
    EVALUATION_SIZE,
    digest,
    file_digest,
    read_json,
)

from reference_linear_attributions import (
    attribution_direction,
    write_attribution_artifact,
)


INTERFACE_VERSION = "reference-tree-shap-v1.0.0"

METHOD_ID = "tree_shap"

MODEL_VERSION = "1.0.0"

FEATURE_PERTURBATION = "interventional"

OUTPUT_DIR = (
    ROOT_DIR
    / "artifacts/explainability"
    / "reference_tree_shap/v1.0.0"
)

ARTIFACT_PATH = OUTPUT_DIR / "attributions.json"

MODEL_REPORT_PATH = (
    ROOT_DIR
    / "reports/explainability"
    / "reference_explanation_model_report.json"
)

XAI_LOCK_PATH = (
    ROOT_DIR
    / "requirements-xai-lock.txt"
)

MODEL_SPECS = {
    "c4-reference-random-forest": {
        "shap_model_output": "probability",
        "output_space": "probability",
        "tolerance": 1e-5,
    },
    "c4-reference-xgboost": {
        "shap_model_output": "raw",
        "output_space": "raw_margin",
        "tolerance": 1e-4,
    },
}

MODEL_IDS = tuple(MODEL_SPECS)


class TreeShapError(ValueError):
    pass


def require(condition, message):

    if not condition:

        raise TreeShapError(message)


def assert_close(
    actual,
    expected,
    tolerance,
    message,
):

    actual = np.asarray(actual)

    expected = np.asarray(expected)

    require(
        actual.shape == expected.shape
        and np.isfinite(actual).all()
        and np.isfinite(expected).all()
        and np.allclose(
            actual,
            expected,
            rtol=0.0,
            atol=tolerance,
        ),
        message,
    )


def verify_xai_runtime():

    # The XAI lock extends the original runtime.
    # Existing pinned packages must remain unchanged.

    for line in XAI_LOCK_PATH.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        line = line.strip()

        if not line or line.startswith("#"):

            continue

        requirement = Requirement(line)

        pins = list(
            requirement.specifier
        )

        require(
            requirement.url is None
            and len(pins) == 1
            and pins[0].operator == "=="
            and "*" not in pins[0].version,
            f"Unsupported XAI lock entry: {line}",
        )

        installed = version(
            requirement.name
        )

        require(
            requirement.specifier.contains(
                installed,
                prereleases=True,
            ),
            f"XAI runtime version mismatch: "
            f"{requirement.name}",
        )

    return {
        name: version(name)
        for name in (
            "shap",
            "numpy",
            "scipy",
            "scikit-learn",
            "xgboost",
            "joblib",
        )
    }


def normalize_tree_shap_output(
    model_id,
    shap_values,
    expected_value,
    observation_count,
):

    require(
        model_id in MODEL_SPECS,
        "Unsupported TreeSHAP model.",
    )

    # Modern SHAP returns NumPy arrays for
    # both single-output and multi-output models.
    #
    # Reject unknown shapes instead of guessing
    # which axis represents the positive class.

    require(
        isinstance(shap_values, np.ndarray),
        "Unsupported SHAP return representation.",
    )

    values = np.asarray(
        shap_values,
        dtype=np.float64,
    )

    baseline = np.asarray(
        expected_value,
        dtype=np.float64,
    )

    require(
        np.isfinite(values).all()
        and np.isfinite(baseline).all(),
        "Nonfinite SHAP output.",
    )

    if model_id == "c4-reference-random-forest":

        require(
            values.shape == (
                observation_count,
                FEATURE_COUNT,
                2,
            ),
            f"Unexpected Random Forest SHAP shape: "
            f"{values.shape}",
        )

        require(
            baseline.shape == (2,),
            f"Unexpected Random Forest baseline shape: "
            f"{baseline.shape}",
        )

        # Class ordering was verified in Step 3.3:
        # column 0 = class 0,
        # column 1 = class 1.

        contributions = values[:, :, 1].copy()

        positive_baseline = float(
            baseline[1]
        )

    else:

        require(
            values.shape == (
                observation_count,
                FEATURE_COUNT,
            ),
            f"Unexpected XGBoost SHAP shape: "
            f"{values.shape}",
        )

        require(
            baseline.shape in (
                (),
                (1,),
            ),
            f"Unexpected XGBoost baseline shape: "
            f"{baseline.shape}",
        )

        contributions = values.copy()

        positive_baseline = float(
            baseline.reshape(-1)[0]
        )

    return {
        "contributions": contributions,
        "baseline_output": positive_baseline,
        "original_shap_shape": list(
            values.shape
        ),
        "original_baseline_shape": list(
            baseline.shape
        ),
    }


def calculate_tree_shap(
    model,
    background,
    evaluation,
):

    description = model.describe()

    model_id = description["model_id"]

    require(
        model_id in MODEL_SPECS,
        "Unknown TreeSHAP model.",
    )

    require(
        description["model_version"] == MODEL_VERSION
        and description["classes"] == [0, 1]
        and description["positive_class"] == 1
        and description["tree_access"] is True,
        "Incompatible tree model interface.",
    )

    spec = MODEL_SPECS[model_id]

    tolerance = spec["tolerance"]

    B = validate_matrix(
        background
    )

    X = validate_matrix(
        evaluation
    )

    require(
        B.shape == (
            BACKGROUND_SIZE,
            FEATURE_COUNT,
        ),
        "Unexpected TreeSHAP background dimensions.",
    )

    original_background = B.copy()

    original_evaluation = X.copy()

    # The model interface provides a detached
    # estimator, preserving the frozen original.

    estimator = model.copy_tree_estimator()

    require(
        np.asarray(
            estimator.classes_
        ).tolist() == [0, 1],
        "Tree estimator class ordering mismatch.",
    )

    explainer = shap.TreeExplainer(
        estimator,
        data=B.copy(),
        model_output=spec["shap_model_output"],
        feature_perturbation=FEATURE_PERTURBATION,
        feature_names=description["feature_names"],
    )

    require(
        explainer.feature_perturbation
        == FEATURE_PERTURBATION,
        "Unexpected SHAP perturbation mode.",
    )

    # Ensure all 64 background observations
    # were retained in the configured explainer.

    require(
        np.array_equal(
            np.asarray(explainer.data),
            B,
        ),
        "SHAP background changed or was subsampled.",
    )

    raw_values = explainer.shap_values(
        X.copy(),
        approximate=False,
        check_additivity=True,
    )

    expected_value = explainer.expected_value

    normalized = normalize_tree_shap_output(
        model_id,
        raw_values,
        expected_value,
        len(X),
    )

    contributions = normalized[
        "contributions"
    ]

    baseline = normalized[
        "baseline_output"
    ]

    actual_output = model.predict_output(
        X,
        spec["output_space"],
    )

    actual_probabilities = (
        model.predict_positive(X)
    )

    background_output = model.predict_output(
        B,
        spec["output_space"],
    )

    mean_background_output = float(
        background_output.mean()
    )

    assert_close(
        baseline,
        mean_background_output,
        tolerance,
        "TreeSHAP expected value does not match "
        "the background mean model output.",
    )

    # Do not rely exclusively on the library's
    # internal additivity check.

    reconstructed = (
        baseline
        + contributions.sum(axis=1)
    )

    assert_close(
        reconstructed,
        actual_output,
        tolerance,
        f"TreeSHAP output reconstruction failed: "
        f"{model_id}",
    )

    if model_id == "c4-reference-random-forest":

        # Independently verify BOTH class outputs
        # before retaining positive-class contributions.

        all_class_reconstructed = (
            np.asarray(
                expected_value,
                dtype=np.float64,
            )
            + np.asarray(
                raw_values,
                dtype=np.float64,
            ).sum(axis=1)
        )

        assert_close(
            all_class_reconstructed,
            model.predict_proba(X),
            tolerance,
            "Random Forest class-wise reconstruction failed.",
        )

        assert_close(
            actual_output,
            actual_probabilities,
            tolerance,
            "Random Forest positive probability mismatch.",
        )

    else:

        # The XGBoost attribution unit is raw margin,
        # not probability. Sigmoid provides the link.

        assert_close(
            expit(actual_output),
            actual_probabilities,
            1e-6,
            "XGBoost margin/probability link mismatch.",
        )

    residuals = (
        actual_output - reconstructed
    )

    require(
        np.isfinite(residuals).all()
        and np.all(
            np.abs(residuals) <= tolerance
        ),
        "TreeSHAP additivity tolerance exceeded.",
    )

    require(
        np.array_equal(
            B,
            original_background,
        )
        and np.array_equal(
            X,
            original_evaluation,
        ),
        "TreeSHAP numerical inputs changed.",
    )

    return {
        **normalized,
        "mean_background_output": (
            mean_background_output
        ),
        "actual_output": actual_output,
        "actual_probabilities": actual_probabilities,
        "reconstructed_output": reconstructed,
        "residuals": residuals,
    }


def build_feature_attribution(
    feature_name,
    feature_index,
    row,
    contribution,
):

    available = row[
        "availability_mask"
    ][feature_index]

    raw_value = row[
        "raw_values"
    ][feature_index]

    imputed = (
        feature_name
        in row["imputed_feature_names"]
    )

    require(
        type(available) is int
        and available in (0, 1)
        and bool(available) == (raw_value is not None)
        and imputed == (available == 0),
        "Inconsistent original feature provenance.",
    )

    contribution = float(contribution)

    require(
        np.isfinite(contribution),
        "Nonfinite feature contribution.",
    )

    return {
        "feature_index": feature_index,
        "feature_name": feature_name,
        "raw_value": raw_value,
        "preprocessed_value": float(
            row["transformed_values"][
                "random_forest"
            ][feature_index]
        ),
        "attribution_value": contribution,
        "absolute_attribution_value": abs(
            contribution
        ),
        "direction": attribution_direction(
            contribution
        ),
        "source_value_available": bool(
            available
        ),
        "is_imputed": imputed,
        "input_provenance": (
            "training_median_imputed"
            if imputed
            else "observed_synthetic_value"
        ),
        "real_world_evidence": False,
    }


def verify_model_interface_report(
    report,
    context,
    model,
):

    report_digest = verify_embedded_digest(
        report,
        "report_digest",
    )

    require(
        report["interface_version"]
        == MODEL_INTERFACE_VERSION
        and report["overall_status"]
        == "PASS_WITH_LIMITATIONS"
        and report["model_count"] == 4,
        "Step 3.3 model validation gate failed.",
    )

    require(
        report["registry_digest"]
        == context.registry_digest
        and report["sample_digest"]
        == context.sample_digest
        and report["preprocessing_parameters_digest"]
        == context.preprocessing_digest,
        "Model interface report provenance mismatch.",
    )

    require(
        report["source_preservation"] == "PASS"
        and report["artifact_preservation"] == "PASS",
        "Model interface source integrity gate failed.",
    )

    description = model.describe()

    model_id = description["model_id"]

    results = [
        result
        for result in report["models"]
        if result["model"]["model_id"] == model_id
    ]

    require(
        len(results) == 1,
        "Tree model interface validation missing.",
    )

    result = results[0]

    require(
        result["model"] == description
        and result["status"] == "PASS"
        and result["batch_consistency"] == "PASS"
        and result["deterministic_execution"] == "PASS"
        and result["output_validation"][
            "detached_tree_probability_equivalence"
        ] == "PASS",
        "Tree model interface evidence mismatch.",
    )

    if model_id == "c4-reference-xgboost":

        require(
            result["output_validation"][
                "raw_margin_link"
            ] == "PASS",
            "XGBoost margin validation evidence missing.",
        )

    boundaries = report["research_boundaries"]

    require(
        boundaries["data_origin"] == "synthetic"
        and boundaries["test_predictive_evaluation"] is False
        and boundaries["clinical_assessment"] is False,
        "Unexpected model research scope.",
    )

    return report_digest


def prepare_experiment_context():

    lock_digest = file_digest(
        XAI_LOCK_PATH
    )

    runtime_versions = verify_xai_runtime()

    context = ReferenceExplanationContext()

    report_file_digest = file_digest(
        MODEL_REPORT_PATH
    )

    report = read_json(
        MODEL_REPORT_PATH
    )

    models = {
        model_id: context.model(model_id)
        for model_id in MODEL_IDS
    }

    for model in models.values():

        verify_model_interface_report(
            report,
            context,
            model,
        )

    return (
        context,
        models,
        runtime_versions,
        lock_digest,
        report,
        report_file_digest,
    )


def check_source_preservation(
    context,
    lock_digest,
    report_file_digest,
):

    require(
        file_digest(XAI_LOCK_PATH) == lock_digest,
        "XAI environment lock changed.",
    )

    require(
        file_digest(MODEL_REPORT_PATH)
        == report_file_digest,
        "Model interface report changed.",
    )

    context.assert_sources_preserved()


def check_compatibility():

    (
        context,
        models,
        runtime_versions,
        lock_digest,
        report,
        report_file_digest,
    ) = prepare_experiment_context()

    results = []

    for model_id, model in models.items():

        background = context.matrix(
            model_id,
            "background",
        )

        evaluation = context.matrix(
            model_id,
            "evaluation",
        )[:2]

        output = calculate_tree_shap(
            model,
            background,
            evaluation,
        )

        results.append({
            "model_id": model_id,
            "output_space": MODEL_SPECS[
                model_id
            ]["output_space"],
            "shap_shape": output[
                "original_shap_shape"
            ],
            "normalized_shape": list(
                output["contributions"].shape
            ),
            "maximum_additivity_error": float(
                np.abs(
                    output["residuals"]
                ).max()
            ),
            "status": "PASS",
        })

    check_source_preservation(
        context,
        lock_digest,
        report_file_digest,
    )

    return runtime_versions, results


def build_model_experiment(
    context,
    model,
):

    model_id = model.describe()["model_id"]

    spec = MODEL_SPECS[model_id]

    background = context.matrix(
        model_id,
        "background",
    )

    evaluation = context.matrix(
        model_id,
        "evaluation",
    )

    rows = context.rows(
        "evaluation"
    )

    require(
        evaluation.shape == (
            EVALUATION_SIZE,
            FEATURE_COUNT,
        )
        and len(rows) == EVALUATION_SIZE,
        "Unexpected TreeSHAP evaluation dimensions.",
    )

    output = calculate_tree_shap(
        model,
        background,
        evaluation,
    )

    explanations = []

    for index, row in enumerate(rows):

        require(
            row["partition"] == "validation",
            "Non-validation explanation input rejected.",
        )

        require(
            np.array_equal(
                evaluation[index],
                np.asarray(
                    row["transformed_values"][
                        "random_forest"
                    ],
                    dtype=np.float64,
                ),
            ),
            "TreeSHAP evaluation row ordering mismatch.",
        )

        values = output[
            "contributions"
        ][index]

        baseline = output[
            "baseline_output"
        ]

        features = [
            build_feature_attribution(
                name,
                feature_index,
                row,
                values[feature_index],
            )
            for feature_index, name in enumerate(
                context.feature_names
            )
        ]

        residual = float(
            output["residuals"][index]
        )

        explanations.append({
            "observation_id": row["observation_id"],
            "participant_id": row["participant_id"],
            "partition": "validation",
            "method": METHOD_ID,
            "output_space": spec["output_space"],
            "baseline_output": baseline,
            "model_output": float(
                output["actual_output"][index]
            ),
            "model_probability": float(
                output["actual_probabilities"][index]
            ),
            "attribution_sum": float(
                values.sum()
            ),
            "reconstructed_output": float(
                output[
                    "reconstructed_output"
                ][index]
            ),
            "additivity_residual": residual,
            "additivity_absolute_error": abs(
                residual
            ),
            "additivity_passed": True,
            "feature_attributions": features,
            "data_origin": "synthetic",
            "clinical_assessment": False,
        })

    return {
        "model": model.describe(),
        "method": METHOD_ID,
        "shap_model_output": spec[
            "shap_model_output"
        ],
        "output_space": spec["output_space"],
        "feature_perturbation": FEATURE_PERTURBATION,
        "approximate": False,
        "positive_class": 1,
        "original_shap_shape": output[
            "original_shap_shape"
        ],
        "original_baseline_shape": output[
            "original_baseline_shape"
        ],
        "normalized_attribution_shape": [
            EVALUATION_SIZE,
            FEATURE_COUNT,
        ],
        "reference_baseline": {
            "strategy": (
                "interventional_background_expectation"
            ),
            "baseline_output": output[
                "baseline_output"
            ],
            "mean_background_model_output": output[
                "mean_background_output"
            ],
        },
        "additivity_absolute_tolerance": spec[
            "tolerance"
        ],
        "explanations": explanations,
    }


def build_tree_shap_artifact():

    (
        context,
        models,
        runtime_versions,
        lock_digest,
        report,
        report_file_digest,
    ) = prepare_experiment_context()

    experiments = [
        build_model_experiment(
            context,
            models[model_id],
        )
        for model_id in MODEL_IDS
    ]

    check_source_preservation(
        context,
        lock_digest,
        report_file_digest,
    )

    artifact = {
        "interface_version": INTERFACE_VERSION,
        "method": METHOD_ID,
        "dataset_id": "DS11",
        "dataset_version": "1.0.0",
        "split_version": "1.0.0",
        "registry_digest": context.registry_digest,
        "sample_digest": context.sample_digest,
        "preprocessing_parameters_digest": (
            context.preprocessing_digest
        ),
        "model_interface_report_digest": report[
            "report_digest"
        ],
        "model_interface_report_file_digest": (
            report_file_digest
        ),
        "xai_lock_digest": lock_digest,
        "runtime_versions": runtime_versions,
        "feature_names": list(
            context.feature_names
        ),
        "background_partition": "train",
        "background_count": BACKGROUND_SIZE,
        "background_observation_ids": [
            row["observation_id"]
            for row in context.rows("background")
        ],
        "evaluation_partition": "validation",
        "evaluation_count_per_model": EVALUATION_SIZE,
        "model_count": len(experiments),
        "model_experiments": experiments,
        "research_boundaries": {
            "data_origin": "synthetic",
            "execution_mode": "standalone",
            "original_ds11_feature_file_loaded": False,
            "target_labels_loaded": False,
            "test_predictive_evaluation": False,
            "model_training_performed": False,
            "preprocessing_refitted": False,
            "trained_model_execution": True,
            "actual_explanation_generation": True,
            "shap_library_executed": True,
            "tree_shap_executed": True,
            "automatic_model_fallback": False,
            "canonical_explanation_integration": False,
            "causal_interpretation_established": False,
            "clinical_assessment": False,
        },
    }

    artifact["artifact_digest"] = digest(
        artifact
    )

    return artifact


def write_tree_shap_artifact(
    artifact,
    path=ARTIFACT_PATH,
):

    return write_attribution_artifact(
        artifact,
        path,
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--compatibility-only",
        action="store_true",
    )

    args = parser.parse_args()

    print("=" * 65)
    print("C4 - TREE SHAP EXPLANATIONS")
    print("=" * 65)

    try:

        if args.compatibility_only:

            runtime, results = check_compatibility()

            print("Mode: compatibility validation")

            print("SHAP version:", runtime["shap"])

            for result in results:

                print()

                for name, value in result.items():

                    print(f"{name}: {value}")

            print()

            print("Full experiment artifact generated: false")

            print("Compatibility: PASS")

            return 0

        artifact = build_tree_shap_artifact()

        status = write_tree_shap_artifact(
            artifact
        )

    except Exception as error:

        print(
            f"TREE SHAP FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1

    print("Artifact status:", status)

    print(
        "SHAP version:",
        artifact["runtime_versions"]["shap"],
    )

    for experiment in artifact[
        "model_experiments"
    ]:

        records = experiment["explanations"]

        print()

        print(
            "Model:",
            experiment["model"]["model_id"],
        )

        print(
            "Output space:",
            experiment["output_space"],
        )

        print(
            "SHAP shape:",
            experiment["original_shap_shape"],
        )

        print(
            "Generated explanations:",
            len(records),
        )

        print(
            "Maximum additivity error:",
            max(
                row["additivity_absolute_error"]
                for row in records
            ),
        )

    print()

    print("Models explained:", artifact["model_count"])
    print("Actual SHAP execution: true")
    print("Model training performed: false")
    print("Test predictive evaluation: false")
    print("Clinical assessment: false")

    print(
        "Artifact digest:",
        artifact["artifact_digest"],
    )

    print("Artifact:", ARTIFACT_PATH)
    print("Overall status: PASS_WITH_LIMITATIONS")

    return 0


if __name__ == "__main__":

    sys.exit(main())