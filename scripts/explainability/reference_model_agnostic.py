from __future__ import annotations

import argparse
import math
import sys
import traceback

from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import numpy as np

from reference_explanation_samples import digest, file_digest, read_json
from reference_explanation_model import ReferenceExplanationContext
from reference_linear_attributions import (
    attribution_direction,
    write_attribution_artifact,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
INTERFACE_VERSION = "reference-model-agnostic-v1.0.0"
ARTIFACT_PATH = (
    ROOT_DIR / "artifacts" / "explainability"
    / "reference_model_agnostic" / "v1.0.0" / "attributions.json"
)
MODEL_REPORT_PATH = (
    ROOT_DIR / "reports" / "explainability"
    / "reference_explanation_model_report.json"
)
PROTOCOL_PATH = (
    ROOT_DIR / "configs" / "explainability"
    / "reference_explanation_protocol.json"
)
LOCK_PATHS = (
    ROOT_DIR / "requirements-lock.txt",
    ROOT_DIR / "requirements-xai-lock.txt",
    ROOT_DIR / "requirements-model-agnostic-lock.txt",
)
MODEL_IDS = (
    "c4-reference-logistic",
    "c4-reference-random-forest",
    "c4-reference-xgboost",
    "c4-reference-mlp",
)
METHOD_IDS = ("kernel_shap", "lime")
FEATURE_COUNT = 12
BACKGROUND_SIZE = 64
EVALUATION_SIZE = 32
SEED = 42
KERNEL_NSAMPLES = 512
KERNEL_TOLERANCE = 1e-4
LIME_NSAMPLES = 2048
LIME_R2_REFERENCE = 0.8
LIME_ERROR_REFERENCE = 0.05
RECONSTRUCTION_TOLERANCE = 1e-9
BATCH_LIMIT = 4096


class ModelAgnosticError(ValueError):
    """Invalid model-agnostic experiment or explanation."""


def require(condition, message):
    if not condition:
        raise ModelAgnosticError(message)


def numeric(value, shape, label):
    arr = np.asarray(value)
    require(arr.shape == shape, f"{label}: expected {shape}, got {arr.shape}.")
    require(arr.dtype.kind in "iuf", f"{label}: real numeric values required.")
    arr = np.array(arr, dtype=np.float64, copy=True)
    require(np.isfinite(arr).all(), f"{label}: non-finite values.")
    return arr


def scalar(value, label):
    arr = np.asarray(value)
    require(arr.size == 1, f"{label}: expected a scalar.")
    value = float(arr.reshape(-1)[0])
    require(math.isfinite(value), f"{label}: non-finite value.")
    return value


def verify_digest(document, field):
    require(field in document, f"Missing {field}.")
    payload = {k: v for k, v in document.items() if k != field}
    require(digest(payload) == document[field], f"{field} mismatch.")


def verify_runtime():
    from packaging.requirements import Requirement

    installed = {}
    for path in LOCK_PATHS:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            req = Requirement(line)
            if req.marker and not req.marker.evaluate():
                continue
            specs = list(req.specifier)
            require(
                req.url is None and len(specs) == 1
                and specs[0].operator == "==" and "*" not in specs[0].version,
                f"Non-exact package pin in {path.name}: {line}",
            )
            actual = version(req.name)
            require(
                actual in req.specifier,
                f"{req.name}: expected {req.specifier}, found {actual}.",
            )
            installed[req.name.lower()] = actual
    # LIME must be pinned in the separate full environment lock.
    for package in ("shap", "lime", "numpy", "scikit-learn", "scipy"):
        require(package in installed, f"Missing frozen dependency: {package}")
    require(installed["lime"] == "0.2.0.1", "Unexpected LIME release.")
    return dict(sorted(installed.items()))


def capture_sources():
    paths = (MODEL_REPORT_PATH, PROTOCOL_PATH, *LOCK_PATHS)
    return {p.relative_to(ROOT_DIR).as_posix(): file_digest(p) for p in paths}


def preserve_sources(before, context):
    require(capture_sources() == before, "A frozen report, protocol or lock changed.")
    context.assert_sources_preserved()


def verify_model_report(context, model):
    report = read_json(MODEL_REPORT_PATH)
    verify_digest(report, "report_digest")
    require(report["overall_status"] == "PASS_WITH_LIMITATIONS", "Model report failed.")
    require(report["registry_digest"] == context.registry_digest, "Registry mismatch.")
    require(report["sample_digest"] == context.sample_digest, "Sample mismatch.")
    description = model.describe()
    matches = [
        item for item in report["models"]
        if item["model"]["model_id"] == description["model_id"]
    ]
    require(len(matches) == 1, "Expected exactly one model report entry.")
    entry = matches[0]
    require(entry["status"] == "PASS", "Previous model access validation failed.")
    # These names are confirmed by the actual Step 3.3 model descriptor.
    for field in (
        "model_id", "model_version", "model_digest", "registry_digest",
        "sample_digest", "preprocessing_profile",
        "preprocessing_parameters_digest", "feature_names", "positive_class",
    ):
        require(entry["model"][field] == description[field], f"Model report {field} mismatch.")
    require(description["classes"] == [0, 1], "Unexpected class order.")
    require(description["positive_class"] == 1, "Unexpected positive class.")
    require("probability" in description["output_spaces"], "Probability unavailable.")
    return description


def probability_callback(predict_positive):
    """Expose a read-only, batched black-box positive-class adapter."""
    def predict(X):
        arr = np.asarray(X)
        require(arr.ndim == 2 and arr.shape[1] == FEATURE_COUNT and len(arr) > 0,
                "Invalid prediction matrix.")
        arr = numeric(arr, arr.shape, "Prediction matrix")
        pieces = []
        for start in range(0, len(arr), BATCH_LIMIT):
            block = arr[start:start + BATCH_LIMIT]
            p = numeric(predict_positive(block.copy()), (len(block),), "Probabilities")
            require(((p >= 0.0) & (p <= 1.0)).all(), "Probability out of range.")
            pieces.append(p)
        return np.concatenate(pieces)
    return predict


@contextmanager
def numpy_seed(seed):
    """Scope SHAP legacy NumPy random state to one explanation."""
    old = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(old)


def kernel_explanation(predict, background, observation, seed=SEED):
    import shap

    B = numeric(background, (BACKGROUND_SIZE, FEATURE_COUNT), "Background")
    x = numeric(observation, (FEATURE_COUNT,), "Observation")
    with numpy_seed(seed):
        explainer = shap.KernelExplainer(predict, B.copy(), link="identity")
        raw = explainer.shap_values(
            x.reshape(1, -1),
            nsamples=KERNEL_NSAMPLES,
            l1_reg=0.0,
            silent=True,
        )
    # A scalar positive-class output has a single explanation vector.
    values = np.asarray(raw)
    if values.shape == (1, FEATURE_COUNT, 1):
        values = values[:, :, 0]
    elif values.shape == (1, 1, FEATURE_COUNT):
        values = values[0]
    values = numeric(values, (1, FEATURE_COUNT), "Kernel SHAP values")[0]
    baseline = scalar(explainer.expected_value, "Kernel SHAP baseline")
    expected = float(np.mean(predict(B)))
    require(abs(baseline - expected) <= RECONSTRUCTION_TOLERANCE,
            "Kernel SHAP baseline is not the background mean output.")
    output = float(predict(x.reshape(1, -1))[0])
    total = math.fsum(values.tolist())
    reconstructed = baseline + total
    residual = output - reconstructed
    require(abs(residual) <= KERNEL_TOLERANCE,
            f"Kernel SHAP additivity failed: {abs(residual):.12g}.")
    return {
        "method": "kernel_shap",
        "output_space": "probability",
        "attribution_semantics": "shapley_probability_contribution",
        "seed": seed,
        "baseline_output": baseline,
        "baseline_semantics": "mean_background_model_probability",
        "model_output": output,
        "model_probability": output,
        "attribution_values": values.tolist(),
        "attribution_sum": total,
        "reconstructed_output": reconstructed,
        "additivity_residual": residual,
        "additivity_absolute_error": abs(residual),
        "additivity_passed": True,
        "coalition_sampling_budget": KERNEL_NSAMPLES,
    }


def lime_explanation(predict, background, observation, names, seed=SEED):
    from lime.lime_tabular import LimeTabularExplainer

    B = numeric(background, (BACKGROUND_SIZE, FEATURE_COUNT), "Background")
    x = numeric(observation, (FEATURE_COUNT,), "Observation")
    require(len(names) == FEATURE_COUNT, "Invalid feature names.")

    def predict_proba(X):
        p = predict(X)
        return np.column_stack((1.0 - p, p))

    explainer = LimeTabularExplainer(
        B.copy(),
        feature_names=list(names),
        class_names=["0", "1"],
        mode="classification",
        categorical_features=[],
        discretize_continuous=False,
        feature_selection="none",
        sample_around_instance=True,
        kernel_width=0.75 * math.sqrt(FEATURE_COUNT),
        random_state=seed,
    )
    explanation = explainer.explain_instance(
        x.copy(),
        predict_proba,
        labels=(1,),
        top_labels=None,
        num_features=FEATURE_COUNT,
        num_samples=LIME_NSAMPLES,
        distance_metric="euclidean",
    )
    pairs = explanation.local_exp[1]
    require(len(pairs) == FEATURE_COUNT, "LIME did not return all features.")
    require({int(i) for i, _ in pairs} == set(range(FEATURE_COUNT)),
            "LIME feature identity mismatch.")
    coefficients = np.zeros(FEATURE_COUNT, dtype=np.float64)
    for index, weight in pairs:
        coefficients[int(index)] = float(weight)
    coefficients = numeric(coefficients, (FEATURE_COUNT,), "LIME coefficients")
    mean = numeric(explainer.scaler.mean_, (FEATURE_COUNT,), "LIME scaler mean")
    scale = numeric(explainer.scaler.scale_, (FEATURE_COUNT,), "LIME scaler scale")
    require((scale > 0.0).all(), "Invalid LIME scale.")
    z = (x - mean) / scale
    contributions = numeric(coefficients * z, (FEATURE_COUNT,), "LIME contributions")
    intercept = scalar(explanation.intercept[1], "LIME intercept")
    surrogate_prediction = scalar(explanation.local_pred, "LIME local prediction")
    score = scalar(explanation.score, "LIME weighted R-squared")
    require(score <= 1.0 + RECONSTRUCTION_TOLERANCE, "Invalid LIME R-squared.")
    total = math.fsum(contributions.tolist())
    reconstructed = intercept + total
    require(abs(reconstructed - surrogate_prediction) <= RECONSTRUCTION_TOLERANCE,
            "LIME surrogate reconstruction failed.")
    output = float(predict(x.reshape(1, -1))[0])
    require(abs(float(explanation.predict_proba[1]) - output) <= RECONSTRUCTION_TOLERANCE,
            "LIME original model probability mismatch.")
    error = abs(output - surrogate_prediction)
    return {
        "method": "lime",
        "output_space": "probability",
        "attribution_semantics": "local_surrogate_standardized_contribution",
        "seed": seed,
        "baseline_output": intercept,
        "baseline_semantics": "local_surrogate_intercept_not_model_baseline",
        "model_output": output,
        "model_probability": output,
        "local_coefficients": coefficients.tolist(),
        "standardized_values": z.tolist(),
        "surrogate_center": mean.tolist(),
        "surrogate_scale": scale.tolist(),
        "attribution_values": contributions.tolist(),
        "attribution_sum": total,
        "reconstructed_output": reconstructed,
        "local_surrogate_output": surrogate_prediction,
        "surrogate_reconstruction_error": abs(reconstructed - surrogate_prediction),
        "local_prediction_absolute_error": error,
        "local_r2": score,
        "r2_reference_passed": score >= LIME_R2_REFERENCE,
        "prediction_error_reference_passed": error <= LIME_ERROR_REFERENCE,
        "quality_reference_passed": (
            score >= LIME_R2_REFERENCE and error <= LIME_ERROR_REFERENCE
        ),
        "neighborhood_sample_count": LIME_NSAMPLES,
    }


def explain_record(method, predict, B, x, row, names, seed=SEED):
    if method == "kernel_shap":
        result = kernel_explanation(predict, B, x, seed)
    elif method == "lime":
        result = lime_explanation(predict, B, x, names, seed)
    else:
        raise ModelAgnosticError(f"Unknown method: {method}")
    raw = row["raw_values"]
    availability = row["availability_mask"]
    require(len(raw) == len(availability) == FEATURE_COUNT, "Feature count mismatch.")
    require(all(v in (0, 1) for v in availability), "Invalid availability mask.")
    require(
        {names[i] for i, v in enumerate(availability) if not v}
        == set(row["imputed_feature_names"]),
        "Imputation metadata mismatch.",
    )
    values = result.pop("attribution_values")
    coefficients = result.pop("local_coefficients", None)
    standardized = result.pop("standardized_values", None)
    feature_records = []
    for i, name in enumerate(names):
        available = bool(availability[i])
        require(available == (raw[i] is not None), "Raw feature availability mismatch.")
        value = float(values[i])
        feature = {
            "feature_index": i,
            "feature_name": name,
            "raw_value": raw[i],
            "preprocessed_value": float(x[i]),
            "source_value_available": available,
            "is_imputed": not available,
            "input_provenance": (
                "observed_synthetic_value" if available else "training_median_imputed"
            ),
            "attribution_value": value,
            "absolute_attribution_value": abs(value),
            "direction": attribution_direction(value),
            "real_world_evidence": False,
        }
        if method == "lime":
            feature.update(
                local_coefficient=float(coefficients[i]),
                standardized_value=float(standardized[i]),
            )
        feature_records.append(feature)
    return {
        "observation_id": row["observation_id"],
        "participant_id": row["participant_id"],
        "partition": row["partition"],
        **result,
        "feature_attributions": feature_records,
        "data_origin": "synthetic",
        "is_clinical_assessment": False,
    }


def experiment_inputs(context, model_id):
    model = context.model(model_id)
    info = verify_model_report(context, model)
    names = list(context.feature_names)
    require(names == info["feature_names"] and len(set(names)) == FEATURE_COUNT,
            "Frozen feature order mismatch.")
    rows = context.rows("evaluation")
    background_rows = context.rows("background")
    require(len(rows) == EVALUATION_SIZE and len(background_rows) == BACKGROUND_SIZE,
            "Frozen sample count mismatch.")
    require(all(row["partition"] == "train" for row in background_rows), "Training baseline required.")
    require(all(row["partition"] == "validation" for row in rows), "Validation-only evaluation required.")
    require(not ({r["participant_id"] for r in background_rows} &
                 {r["participant_id"] for r in rows}), "Participant split overlap.")
    require(len({r["observation_id"] for r in rows}) == EVALUATION_SIZE,
            "Duplicate observation IDs.")
    B = numeric(context.matrix(model_id, "background"),
                (BACKGROUND_SIZE, FEATURE_COUNT), "Background")
    X = numeric(context.matrix(model_id, "evaluation"),
                (EVALUATION_SIZE, FEATURE_COUNT), "Evaluation")
    return info, names, background_rows, rows, B, X, probability_callback(model.predict_positive)


def build_model_agnostic_artifact():
    source_hashes = capture_sources()
    runtime = verify_runtime()
    context = ReferenceExplanationContext()
    experiments = []
    for model_id in MODEL_IDS:
        info, names, background_rows, rows, B, X, predict = experiment_inputs(context, model_id)
        before_B, before_X = B.copy(), X.copy()
        for method in METHOD_IDS:
            explanations = []
            print(f"Executing {model_id} / {method}", flush=True)
            for index, (row, x) in enumerate(zip(rows, X, strict=True), start=1):
                try:
                    record = explain_record(method, predict, B, x, row, names)
                except Exception as error:
                    raise ModelAgnosticError(
                        f"{model_id}/{method}/{row['observation_id']}: {error}"
                    ) from error
                record["model_id"] = model_id
                explanations.append(record)
                if index % 8 == 0:
                    print(f"  {index}/{EVALUATION_SIZE}", flush=True)
            experiments.append({
                "model": info,
                "method": method,
                "output_space": "probability",
                "background_partition": "train",
                "background_observation_ids": [r["observation_id"] for r in background_rows],
                "evaluation_partition": "validation",
                "explanations": explanations,
            })
        require(np.array_equal(B, before_B) and np.array_equal(X, before_X),
                "Frozen matrices were modified.")
    preserve_sources(source_hashes, context)
    artifact = {
        "interface_version": INTERFACE_VERSION,
        "dataset_id": "DS11",
        "registry_digest": context.registry_digest,
        "sample_digest": context.sample_digest,
        "source_file_digests": source_hashes,
        "runtime_versions": runtime,
        "feature_names": list(context.feature_names),
        "positive_class": 1,
        "background_count": BACKGROUND_SIZE,
        "evaluation_count": EVALUATION_SIZE,
        "method_parameters": {
            "kernel_shap": {
                "seed": SEED, "link": "identity", "nsamples": KERNEL_NSAMPLES,
                "l1_reg": 0.0, "additivity_tolerance": KERNEL_TOLERANCE,
            },
            "lime": {
                "seed": SEED, "num_samples": LIME_NSAMPLES,
                "num_features": FEATURE_COUNT, "discretize_continuous": False,
                "feature_selection": "none", "sample_around_instance": True,
                "kernel_width": 0.75 * math.sqrt(FEATURE_COUNT),
                "distance_metric": "euclidean",
                "r2_reference": LIME_R2_REFERENCE,
                "local_prediction_error_reference": LIME_ERROR_REFERENCE,
            },
        },
        "model_experiments": experiments,
        "total_explanations": sum(len(e["explanations"]) for e in experiments),
        "total_feature_attributions": sum(
            len(r["feature_attributions"]) for e in experiments for r in e["explanations"]
        ),
        "boundaries": {
            "data_origin": "synthetic", "execution_mode": "standalone",
            "trained_model_execution": True, "actual_explanation_generation": True,
            "kernel_shap_executed": True, "lime_executed": True,
            "model_training_performed": False, "preprocessing_refitted": False,
            "target_labels_loaded": False, "original_ds11_feature_file_loaded": False,
            "test_predictive_evaluation": False,
            "canonical_explanation_integration": False, "is_clinical_assessment": False,
        },
    }
    artifact["artifact_digest"] = digest(artifact)
    return artifact


def check_compatibility():
    runtime = verify_runtime()
    rng = np.random.default_rng(SEED)
    B = rng.normal(size=(BACKGROUND_SIZE, FEATURE_COUNT))
    x = rng.normal(size=FEATURE_COUNT)
    weights = np.linspace(-0.08, 0.08, FEATURE_COUNT)
    def fixture(X):
        return 1.0 / (1.0 + np.exp(-(X @ weights)))
    predict = probability_callback(fixture)
    names = [f"fixture_{i}" for i in range(FEATURE_COUNT)]
    kernel = kernel_explanation(predict, B, x)
    lime = lime_explanation(predict, B, x, names)
    print("SHAP version:", runtime["shap"])
    print("LIME version:", runtime["lime"])
    print("Kernel SHAP additivity:", kernel["additivity_absolute_error"])
    print("LIME surrogate reconstruction:", lime["surrogate_reconstruction_error"])
    print("LIME local R2:", lime["local_r2"])
    print("LIME local prediction error:", lime["local_prediction_absolute_error"])
    print("Synthetic compatibility: PASS")
    print("DS11 experiment executed: false")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    print("=" * 65)
    print("C4 - MODEL-AGNOSTIC EXPLANATIONS")
    print("=" * 65)
    try:
        if args.check:
            check_compatibility()
            return 0
        artifact = build_model_agnostic_artifact()
        status = write_attribution_artifact(artifact, ARTIFACT_PATH)
        print("Artifact:", ARTIFACT_PATH)
        print("Write status:", status)
        print("Explanations:", artifact["total_explanations"])
        print("Feature attributions:", artifact["total_feature_attributions"])
        print("Source preservation: PASS")
        print("Test predictive evaluation: false")
        print("Clinical assessment: false")
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
