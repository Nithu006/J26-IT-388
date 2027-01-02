from __future__ import annotations

import math
import sys
import traceback

from pathlib import Path

import numpy as np

from reference_explanation_samples import digest, file_digest, read_json
from reference_linear_attributions import attribution_direction, write_attribution_artifact
from reference_model_agnostic import (
    ROOT_DIR, ARTIFACT_PATH, INTERFACE_VERSION, MODEL_IDS, METHOD_IDS,
    FEATURE_COUNT, EVALUATION_SIZE, BACKGROUND_SIZE, SEED,
    KERNEL_NSAMPLES, KERNEL_TOLERANCE, LIME_NSAMPLES,
    LIME_R2_REFERENCE, LIME_ERROR_REFERENCE, RECONSTRUCTION_TOLERANCE,
    ReferenceExplanationContext, require, verify_digest, verify_runtime,
    capture_sources, preserve_sources, experiment_inputs, explain_record,
    numeric,
)

REPORT_JSON = ROOT_DIR / "reports" / "explainability" / "reference_model_agnostic_report.json"
REPORT_MD = ROOT_DIR / "reports" / "explainability" / "reference_model_agnostic_report.md"


def close(a, b, tolerance=RECONSTRUCTION_TOLERANCE):
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tolerance)


def equivalent(a, b):
    """Strict structure, narrow numerical tolerance for replay."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return close(a, b)
    return a == b


def validate_record(record, method, model_id, names, row, x, probability, background_mean):
    require(record["method"] == method and record["model_id"] == model_id, "Record route mismatch.")
    require(record["output_space"] == "probability" and record["seed"] == SEED, "Record configuration mismatch.")
    require(record["partition"] == "validation" and record["observation_id"] == row["observation_id"]
            and record["participant_id"] == row["participant_id"], "Record identity mismatch.")
    require(record["data_origin"] == "synthetic" and record["is_clinical_assessment"] is False,
            "Research provenance mismatch.")
    require(0.0 <= record["model_probability"] <= 1.0, "Invalid model probability.")
    require(close(record["model_probability"], probability)
            and close(record["model_output"], probability), "Model probability mismatch.")
    features = record["feature_attributions"]
    require(len(features) == FEATURE_COUNT, "Feature attribution count mismatch.")
    values = []
    coefficients = []
    standardized = []
    for index, feature in enumerate(features):
        require(feature["feature_index"] == index and feature["feature_name"] == names[index],
                "Feature order mismatch.")
        available = bool(row["availability_mask"][index])
        require(feature["raw_value"] == row["raw_values"][index]
                and close(feature["preprocessed_value"], x[index]), "Feature source mismatch.")
        require(feature["source_value_available"] is available
                and feature["is_imputed"] is (not available), "Feature availability mismatch.")
        require(feature["input_provenance"] ==
                ("observed_synthetic_value" if available else "training_median_imputed"),
                "Feature provenance mismatch.")
        require(feature["real_world_evidence"] is False, "Invalid evidence claim.")
        value = float(feature["attribution_value"])
        require(math.isfinite(value) and close(abs(value), feature["absolute_attribution_value"]),
                "Invalid attribution magnitude.")
        require(feature["direction"] == attribution_direction(value), "Attribution direction mismatch.")
        values.append(value)
        if method == "lime":
            coefficient = float(feature["local_coefficient"])
            z = float(feature["standardized_value"])
            require(math.isfinite(coefficient) and math.isfinite(z) and close(value, coefficient * z),
                    "LIME coefficient/contribution mismatch.")
            coefficients.append(coefficient)
            standardized.append(z)
    total = math.fsum(values)
    baseline = float(record["baseline_output"])
    reconstruct = baseline + total
    require(math.isfinite(baseline) and close(record["attribution_sum"], total)
            and close(record["reconstructed_output"], reconstruct), "Attribution reconstruction mismatch.")
    if method == "kernel_shap":
        require(record["attribution_semantics"] == "shapley_probability_contribution"
                and record["baseline_semantics"] == "mean_background_model_probability"
                and record["coalition_sampling_budget"] == KERNEL_NSAMPLES,
                "Kernel SHAP semantics mismatch.")
        require(close(baseline, background_mean), "Kernel SHAP baseline mismatch.")
        residual = probability - reconstruct
        require(close(residual, record["additivity_residual"])
                and close(abs(residual), record["additivity_absolute_error"])
                and abs(residual) <= KERNEL_TOLERANCE
                and record["additivity_passed"] is True, "Kernel SHAP additivity mismatch.")
        return {"error": abs(residual)}
    require(method == "lime", "Unknown method.")
    require(record["attribution_semantics"] == "local_surrogate_standardized_contribution"
            and record["baseline_semantics"] == "local_surrogate_intercept_not_model_baseline"
            and record["neighborhood_sample_count"] == LIME_NSAMPLES, "LIME semantics mismatch.")
    center = numeric(record["surrogate_center"], (FEATURE_COUNT,), "LIME center")
    scale = numeric(record["surrogate_scale"], (FEATURE_COUNT,), "LIME scale")
    require((scale > 0.0).all(), "Invalid LIME scale.")
    require(np.allclose(standardized, (x-center)/scale, atol=RECONSTRUCTION_TOLERANCE, rtol=0.0),
            "LIME standardized observation mismatch.")
    surrogate = float(record["local_surrogate_output"])
    r2 = float(record["local_r2"])
    error = abs(probability-surrogate)
    require(math.isfinite(r2) and r2 <= 1.0 + RECONSTRUCTION_TOLERANCE
            and math.isfinite(surrogate), "Invalid LIME local metrics.")
    require(close(surrogate, reconstruct)
            and close(abs(reconstruct-surrogate), record["surrogate_reconstruction_error"])
            and close(error, record["local_prediction_absolute_error"]),
            "LIME local reconstruction mismatch.")
    r2_pass = r2 >= LIME_R2_REFERENCE
    error_pass = error <= LIME_ERROR_REFERENCE
    require(record["r2_reference_passed"] is r2_pass
            and record["prediction_error_reference_passed"] is error_pass
            and record["quality_reference_passed"] is (r2_pass and error_pass),
            "LIME fidelity status mismatch.")
    return {"error": error, "r2": r2, "quality_reference_passed": r2_pass and error_pass}


def assess_model_agnostic(artifact_path=ARTIFACT_PATH):
    before_hash = file_digest(artifact_path)
    artifact = read_json(artifact_path)
    verify_digest(artifact, "artifact_digest")
    require(artifact["interface_version"] == INTERFACE_VERSION, "Interface mismatch.")
    require(artifact["dataset_id"] == "DS11" and artifact["positive_class"] == 1, "Dataset or class mismatch.")
    require(artifact["background_count"] == BACKGROUND_SIZE and artifact["evaluation_count"] == EVALUATION_SIZE,
            "Experiment sample count mismatch.")
    sources = capture_sources()
    require(sources == artifact["source_file_digests"], "Source file identity mismatch.")
    require(verify_runtime() == artifact["runtime_versions"], "Runtime identity mismatch.")
    context = ReferenceExplanationContext()
    require(artifact["registry_digest"] == context.registry_digest
            and artifact["sample_digest"] == context.sample_digest
            and artifact["feature_names"] == list(context.feature_names), "Registry/sample linkage mismatch.")
    params = artifact["method_parameters"]
    require(params["kernel_shap"] == {
        "seed": SEED, "link": "identity", "nsamples": KERNEL_NSAMPLES, "l1_reg": 0.0,
        "additivity_tolerance": KERNEL_TOLERANCE,
    }, "Kernel SHAP parameters mismatch.")
    require(params["lime"] == {
        "seed": SEED, "num_samples": LIME_NSAMPLES, "num_features": FEATURE_COUNT,
        "discretize_continuous": False, "feature_selection": "none",
        "sample_around_instance": True, "kernel_width": 0.75*math.sqrt(FEATURE_COUNT),
        "distance_metric": "euclidean", "r2_reference": LIME_R2_REFERENCE,
        "local_prediction_error_reference": LIME_ERROR_REFERENCE,
    }, "LIME parameters mismatch.")
    boundaries = artifact["boundaries"]
    require(boundaries["data_origin"] == "synthetic" and boundaries["execution_mode"] == "standalone",
            "Research scope mismatch.")
    for key in ("trained_model_execution", "actual_explanation_generation", "kernel_shap_executed", "lime_executed"):
        require(boundaries[key] is True, f"Missing execution claim: {key}")
    for key in ("model_training_performed", "preprocessing_refitted", "target_labels_loaded",
                "original_ds11_feature_file_loaded", "test_predictive_evaluation",
                "canonical_explanation_integration", "is_clinical_assessment"):
        require(boundaries[key] is False, f"Invalid research claim: {key}")
    experiments = artifact["model_experiments"]
    expected_routes = [(m, method) for m in MODEL_IDS for method in METHOD_IDS]
    require([(e["model"]["model_id"], e["method"]) for e in experiments] == expected_routes,
            "Experiment coverage or ordering mismatch.")
    summaries = []
    total_records = 0
    total_features = 0
    for experiment in experiments:
        model_id = experiment["model"]["model_id"]
        method = experiment["method"]
        print(f"Validating {model_id} / {method}", flush=True)
        info, names, background_rows, rows, B, X, predict = experiment_inputs(context, model_id)
        require(experiment["model"] == info and experiment["output_space"] == "probability",
                "Experiment model mismatch.")
        require(experiment["background_partition"] == "train"
                and experiment["evaluation_partition"] == "validation"
                and experiment["background_observation_ids"] == [r["observation_id"] for r in background_rows],
                "Experiment sample mismatch.")
        records = experiment["explanations"]
        require(len(records) == EVALUATION_SIZE, "Incomplete explanation coverage.")
        probabilities = predict(X)
        background_mean = float(np.mean(predict(B)))
        metrics = [
            validate_record(record, method, model_id, names, row, x, float(p), background_mean)
            for record, row, x, p in zip(records, rows, X, probabilities, strict=True)
        ]
        # Full experiment numerical validation above; deterministic replay is
        # deliberately restricted to one frozen observation per route.
        replay = explain_record(method, predict, B, X[0], rows[0], names)
        replay["model_id"] = model_id
        require(equivalent(replay, records[0]), f"Seeded replay failed: {model_id}/{method}.")
        summary = {
            "model_id": model_id, "method": method, "explanations": len(records),
            "feature_attributions": len(records)*FEATURE_COUNT,
            "maximum_error": max(m["error"] for m in metrics),
            "mean_error": math.fsum(m["error"] for m in metrics)/len(metrics),
            "replayed_observation_id": records[0]["observation_id"],
            "seeded_replay": "PASS",
        }
        if method == "lime":
            summary.update(
                mean_local_r2=math.fsum(m["r2"] for m in metrics)/len(metrics),
                minimum_local_r2=min(m["r2"] for m in metrics),
                quality_reference_passed=sum(m["quality_reference_passed"] for m in metrics),
                quality_reference_not_met=sum(not m["quality_reference_passed"] for m in metrics),
            )
        summaries.append(summary)
        total_records += len(records)
        total_features += len(records)*FEATURE_COUNT
    require(total_records == artifact["total_explanations"] == 256, "Explanation count mismatch.")
    require(total_features == artifact["total_feature_attributions"] == 3072, "Feature count mismatch.")
    preserve_sources(sources, context)
    require(file_digest(artifact_path) == before_hash, "Artifact modified.")
    report = {
        "interface_version": INTERFACE_VERSION,
        "overall_status": "PASS_WITH_LIMITATIONS",
        "artifact_digest": artifact["artifact_digest"],
        "artifact_file_digest": before_hash,
        "registry_digest": context.registry_digest,
        "sample_digest": context.sample_digest,
        "total_explanations": total_records,
        "total_feature_attributions": total_features,
        "model_method_results": summaries,
        "lime_quality_reference_passed": sum(
            s["quality_reference_passed"] for s in summaries if s["method"] == "lime"
        ),
        "lime_quality_reference_not_met": sum(
            s["quality_reference_not_met"] for s in summaries if s["method"] == "lime"
        ),
        "artifact_integrity": "PASS",
        "numeric_validation_all_observations": "PASS",
        "model_probability_reproduction_all_observations": "PASS",
        "explanation_replay_count": len(expected_routes),
        "seeded_replay_one_observation_per_route": "PASS",
        "source_preservation": "PASS",
        "artifact_preservation": "PASS",
        "boundaries": boundaries,
        "limitations": [
            "Synthetic experiment; no clinical or real-world validation.",
            "Kernel SHAP uses a finite coalition sampling budget.",
            "LIME fits approximate local surrogate models; low-fidelity results are retained.",
            "LIME contributions and SHAP values have different baseline semantics.",
            "Seeded replay checks one observation per model and method, not all explanations.",
            "Multi-seed stability evaluation is pending.",
        ],
    }
    report["report_digest"] = digest(report)
    return report


def render_markdown(report):
    lines = [
        "# C4 Model-Agnostic Explanation Validation", "",
        f"- Status: {report['overall_status']}",
        f"- Total explanations: {report['total_explanations']}",
        f"- Total feature attributions: {report['total_feature_attributions']}",
        f"- LIME fidelity reference met: {report['lime_quality_reference_passed']}",
        f"- LIME fidelity reference not met: {report['lime_quality_reference_not_met']}",
        "", "## Model-method results", "",
        "| Model | Method | Explanations | Mean error | Maximum error | Mean local R2 | LIME reference met |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for s in report["model_method_results"]:
        r2 = f'{s["mean_local_r2"]:.6g}' if s["method"] == "lime" else "N/A"
        count = str(s["quality_reference_passed"]) if s["method"] == "lime" else "N/A"
        lines.append(
            f"| {s['model_id']} | {s['method']} | {s['explanations']} | "
            f"{s['mean_error']:.8g} | {s['maximum_error']:.8g} | {r2} | {count} |"
        )
    lines.extend([
        "", "Kernel SHAP error is absolute additive reconstruction error.",
        "LIME error is absolute surrogate-versus-original probability error.",
        "These error measures are not equivalent explanation-quality metrics.",
        "", "## Verification", "",
        "- Every explanation numerically validated.",
        "- Original model probabilities reproduced for all observations.",
        "- Seeded explanation replay: one observation for each of eight routes.",
        "- Source and artifact preservation: PASS.",
        "", "## Limitations", "",
    ])
    lines.extend(f"- {x}" for x in report["limitations"])
    return "\n".join(lines) + "\n"


def write_markdown_once(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_text(encoding="utf-8") == text, "Existing Markdown report differs.")
        return
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def main():
    try:
        report = assess_model_agnostic()
        write_attribution_artifact(report, REPORT_JSON)
        write_markdown_once(REPORT_MD, render_markdown(report))
        print("Numerical validation: PASS")
        print("Original model probability reproduction: PASS")
        print("Seeded replay:", report["explanation_replay_count"], "explanations")
        print("Total explanations:", report["total_explanations"])
        print("Feature attributions:", report["total_feature_attributions"])
        print("LIME quality reference met:", report["lime_quality_reference_passed"])
        print("LIME quality reference not met:", report["lime_quality_reference_not_met"])
        print("Source preservation: PASS")
        print("Overall status:", report["overall_status"])
        print("JSON report:", REPORT_JSON)
        print("Markdown report:", REPORT_MD)
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
