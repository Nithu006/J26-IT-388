from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import traceback

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
INTERFACE_VERSION = "reference-modality-aggregation-v1.0.0"
ARTIFACT_PATH = (
    ROOT_DIR / "artifacts" / "explainability"
    / "reference_modality_aggregation" / "v1.0.0" / "aggregations.json"
)
REGISTRY_PATH = ROOT_DIR / "artifacts" / "modeling" / "reference_registry" / "v1.0.0" / "registry.json"
SOURCE_NAMES = (
    "reference_linear_attributions", "reference_tree_shap",
    "reference_integrated_gradients", "reference_model_agnostic",
)
MODEL_IDS = (
    "c4-reference-logistic", "c4-reference-random-forest",
    "c4-reference-xgboost", "c4-reference-mlp",
)
SOURCES = {
    name: {
        "artifact": ROOT_DIR / "artifacts" / "explainability" / name / "v1.0.0" / "attributions.json",
        "report": ROOT_DIR / "reports" / "explainability" / (name + "_report.json"),
    }
    for name in SOURCE_NAMES
}
MODALITY_FEATURES = {
    "text": (
        "text_sentiment_score", "text_negative_affect_score",
        "text_positive_affect_score", "text_topic_variability",
    ),
    "image": (
        "image_ocr_sentiment_score", "image_visual_affect_score",
        "image_content_variability", "image_ocr_text_density",
    ),
    "behavior": (
        "behavior_posting_frequency", "behavior_activity_variability",
        "behavior_interaction_frequency", "behavior_posting_regularity",
    ),
}
FEATURE_NAMES = tuple(name for group in MODALITY_FEATURES.values() for name in group)
ROUTES = {
    "reference_linear_attributions": ((MODEL_IDS[0], "exact_linear_attribution", "log_odds"),),
    "reference_tree_shap": (
        (MODEL_IDS[1], "tree_shap", "probability"), (MODEL_IDS[2], "tree_shap", "raw_margin"),
    ),
    "reference_integrated_gradients": ((MODEL_IDS[3], "integrated_gradients", "probability"),),
    "reference_model_agnostic": tuple(
        (model, method, "probability") for model in MODEL_IDS for method in ("kernel_shap", "lime")
    ),
}
EXPECTED_ROUTE_COUNT = 12
EVALUATION_SIZE = 32
FEATURE_COUNT = 12
TOLERANCE = 1e-9
SHARE_TIE_TOLERANCE = 1e-12


class ModalityAggregationError(ValueError):
    """Invalid source explanation or modality aggregation."""


def require(condition, message):
    if not condition:
        raise ModalityAggregationError(message)


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                         allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def verify_digest(document, field):
    require(isinstance(document, dict) and field in document, f"Missing {field}.")
    require(document[field] == digest({k: v for k, v in document.items() if k != field}),
            f"{field} mismatch.")


def number(value, label):
    require(type(value) in (int, float) and math.isfinite(value), f"{label}: finite real number required.")
    return float(value)


def close(a, b, tolerance=TOLERANCE):
    return math.isclose(float(a), float(b), abs_tol=tolerance, rel_tol=0.0)


def direction(value):
    return "increases_output" if value > 0 else "decreases_output" if value < 0 else "no_change"


def sha_fields(document, names):
    """Recognize explicit source linkage fields without assuming nested namespaces."""
    return [document[k] for k in names if k in document]


def source_snapshot():
    paths = [REGISTRY_PATH]
    for spec in SOURCES.values():
        paths.extend(spec.values())
    return {str(path): file_digest(path) for path in paths}


def verify_source(name, context, registry):
    spec = SOURCES[name]
    artifact = read_json(spec["artifact"])
    report = read_json(spec["report"])
    verify_digest(artifact, "artifact_digest")
    verify_digest(report, "report_digest")
    require(report["overall_status"] in ("PASS", "PASS_WITH_LIMITATIONS"),
            f"{name}: source report has not passed.")
    require(artifact["registry_digest"] == context.registry_digest, f"{name}: registry mismatch.")
    require(artifact["sample_digest"] == context.sample_digest, f"{name}: sample mismatch.")
    require(list(artifact["feature_names"]) == list(FEATURE_NAMES), f"{name}: feature order mismatch.")
    for field, expected in (("registry_digest", context.registry_digest),
                            ("sample_digest", context.sample_digest)):
        if field in report:
            require(report[field] == expected, f"{name}: report {field} mismatch.")
    # Existing versions may use different explicit names for the source digest.
    content_links = sha_fields(report, (
        "artifact_digest", "attribution_artifact_digest", "attributions_digest",
        "source_artifact_digest",
    ))
    byte_links = sha_fields(report, (
        "artifact_file_digest", "attribution_artifact_file_digest", "attributions_file_digest",
        "source_artifact_file_digest",
    ))
    for value in content_links:
        require(value == artifact["artifact_digest"], f"{name}: artifact/report content linkage mismatch.")
    for value in byte_links:
        require(value == file_digest(spec["artifact"]), f"{name}: artifact/report file linkage mismatch.")
    # If the previous report did not publish a direct artifact-link field,
    # retain that limitation explicitly; all source records are validated below.
    report_linkage = "declared_digest_verified" if content_links or byte_links else "not_declared"
    groups = artifact["model_experiments"] if "model_experiments" in artifact else [artifact]
    expected = ROUTES[name]
    require(len(groups) == len(expected), f"{name}: source route count mismatch.")
    found = {}
    for group in groups:
        descriptor = group.get("model", {})
        if not isinstance(descriptor, dict):
            descriptor = {}
        model_id = group.get("model_id", descriptor.get("model_id"))
        require(model_id in MODEL_IDS, f"{name}: missing or unsupported model identity.")
        method = group.get("method", artifact.get("method"))
        output = group.get("output_space", artifact.get("output_space"))
        records = group["explanations"]
        require(len(records) == EVALUATION_SIZE, f"{name}: explanation count mismatch.")
        # Older source artifacts may put method/output only on the records.
        if method is None:
            method = records[0]["method"]
        if output is None:
            output = records[0]["output_space"]
        key = (model_id, method, output)
        require(key in expected, f"{name}: unexpected model-method-output route {key}.")
        require(key not in found, f"{name}: duplicate route {key}.")
        registered = registry["models"][model_id]
        for doc in (group, descriptor):
            for field in ("model_id", "model_version", "model_digest", "preprocessing_profile"):
                if field in doc:
                    require(doc[field] == registered[field], f"{name}: {field} mismatch.")
        found[key] = records
    require(set(found) == set(expected), f"{name}: incomplete expected route coverage.")
    return found, {
        "source_name": name,
        "artifact_path": spec["artifact"].relative_to(ROOT_DIR).as_posix(),
        "report_path": spec["report"].relative_to(ROOT_DIR).as_posix(),
        "artifact_digest": artifact["artifact_digest"],
        "artifact_file_digest": file_digest(spec["artifact"]),
        "report_digest": report["report_digest"],
        "report_file_digest": file_digest(spec["report"]),
        "report_status": report["overall_status"],
        "report_artifact_linkage": report_linkage,
    }


def check_source_record(record, model_id, method, output, row, transformed):
    for field, value in (
        ("observation_id", row["observation_id"]), ("participant_id", row["participant_id"]),
        ("partition", "validation"), ("method", method), ("output_space", output),
    ):
        require(record[field] == value, f"Source record {field} mismatch.")
    if "model_id" in record:
        require(record["model_id"] == model_id, "Source record model identity mismatch.")
    require(record["data_origin"] == "synthetic", "Source record is not synthetic.")
    clinical_fields = sha_fields(record, ("is_clinical_assessment", "clinical_assessment"))
    require(bool(clinical_fields) and all(v is False for v in clinical_fields), "Invalid clinical claim.")
    features = record["feature_attributions"]
    require(len(features) == FEATURE_COUNT, "Incomplete source feature coverage.")
    for i, feature in enumerate(features):
        require(feature["feature_index"] == i and feature["feature_name"] == FEATURE_NAMES[i],
                "Source feature order mismatch.")
        available = bool(row["availability_mask"][i])
        require(feature["raw_value"] == row["raw_values"][i]
                and close(feature["preprocessed_value"], transformed[i]), "Frozen feature value mismatch.")
        require(feature["source_value_available"] is available and feature["is_imputed"] is (not available),
                "Source feature availability mismatch.")
        require(feature["input_provenance"] ==
                ("observed_synthetic_value" if available else "training_median_imputed"),
                "Source imputation provenance mismatch.")
        require(feature["real_world_evidence"] is False, "Invalid source evidence claim.")
        value = number(feature["attribution_value"], "Attribution")
        require(close(abs(value), feature["absolute_attribution_value"])
                and feature["direction"] == direction(value), "Source attribution magnitude or direction mismatch.")
    values = [number(f["attribution_value"], "Attribution") for f in features]
    total = math.fsum(values)
    baseline = number(record["baseline_output"], "Source baseline")
    target = number(record["model_output"], "Source model output")
    probability = number(record["model_probability"], "Source model probability")
    require(0.0 <= probability <= 1.0, "Source probability is out of range.")
    require(close(total, record["attribution_sum"]), "Source attribution sum mismatch.")
    reconstruction = baseline + total
    require(close(reconstruction, record["reconstructed_output"]), "Source reconstruction mismatch.")
    if method == "lime":
        surrogate = number(record["local_surrogate_output"], "Source surrogate output")
        require(close(reconstruction, surrogate), "LIME surrogate reconstruction mismatch.")
        require(close(abs(target-surrogate), record["local_prediction_absolute_error"]), "LIME fidelity error mismatch.")
        require(type(record["quality_reference_passed"]) is bool, "LIME fidelity flag missing.")
    else:
        error = abs(target - reconstruction)
        require(close(error, record["additivity_absolute_error"]) and record["additivity_passed"] is True,
                "Source additive reconstruction metadata mismatch.")
        tolerance = {
            "exact_linear_attribution": 1e-10,
            "tree_shap": 1e-5 if output == "probability" else 1e-4,
            "integrated_gradients": 0.001,
            "kernel_shap": 1e-4,
        }[method]
        require(error <= tolerance, "Source reconstruction tolerance exceeded.")
    return features


def aggregate_features(features):
    """Aggregate the exact ordered 12 feature records, without inference."""
    require(len(features) == FEATURE_COUNT, "Need exactly 12 feature attributions.")
    require([f["feature_name"] for f in features] == list(FEATURE_NAMES), "Feature order mismatch.")
    grouped = {modality: [] for modality in MODALITY_FEATURES}
    for i, feature in enumerate(features):
        require(feature["feature_index"] == i, "Feature index mismatch.")
        value = number(feature["attribution_value"], "Attribution")
        available = feature["source_value_available"]
        require(type(available) is bool and feature["is_imputed"] is (not available),
                "Invalid source availability.")
        modality = FEATURE_NAMES[i].split("_", 1)[0]
        grouped[modality].append((feature["feature_name"], value, available))
    all_values = [number(f["attribution_value"], "Attribution") for f in features]
    total_signed = math.fsum(all_values)
    total_mass = math.fsum(abs(v) for v in all_values)
    modalities = []
    for modality, group in grouped.items():
        observed = [(name, v) for name, v, available in group if available]
        imputed = [(name, v) for name, v, available in group if not available]
        values = [v for _, v, _ in group]
        signed = math.fsum(values)
        mass = math.fsum(abs(v) for v in values)
        positive = math.fsum(v for v in values if v > 0.0)
        negative = math.fsum(-v for v in values if v < 0.0)
        observed_signed = math.fsum(v for _, v in observed)
        imputed_signed = math.fsum(v for _, v in imputed)
        observed_mass = math.fsum(abs(v) for _, v in observed)
        imputed_mass = math.fsum(abs(v) for _, v in imputed)
        modalities.append({
            "modality": modality,
            "feature_names": list(MODALITY_FEATURES[modality]),
            "feature_count": len(group),
            "observed_feature_names": [name for name, _ in observed],
            "imputed_feature_names": [name for name, _ in imputed],
            "observed_feature_count": len(observed),
            "imputed_feature_count": len(imputed),
            "feature_availability_fraction": len(observed)/len(group),
            "availability_status": (
                "all_observed" if not imputed else "all_imputed" if not observed else "partially_imputed"
            ),
            "signed_contribution": signed,
            "direction": direction(signed),
            "absolute_attribution_mass": mass,
            "absolute_net_contribution": abs(signed),
            "positive_attribution_mass": positive,
            "negative_attribution_mass": negative,
            "normalized_attribution_share": mass/total_mass if total_mass else None,
            "cancellation_fraction": max(0.0, min(1.0, 1.0-abs(signed)/mass)) if mass else None,
            "observed_signed_contribution": observed_signed,
            "imputed_signed_contribution": imputed_signed,
            "observed_absolute_mass": observed_mass,
            "imputed_absolute_mass": imputed_mass,
            "imputed_mass_fraction": imputed_mass/mass if mass else None,
            "real_world_evidence": False,
        })
    require(close(math.fsum(m["signed_contribution"] for m in modalities), total_signed),
            "Signed modality conservation failed.")
    require(close(math.fsum(m["absolute_attribution_mass"] for m in modalities), total_mass),
            "Absolute modality conservation failed.")
    if total_mass:
        shares = [m["normalized_attribution_share"] for m in modalities]
        require(close(math.fsum(shares), 1.0), "Modality shares do not sum to one.")
        maximum = max(shares)
        dominant = [m["modality"] for m in modalities
                    if close(m["normalized_attribution_share"], maximum, SHARE_TIE_TOLERANCE)]
    else:
        dominant = []
    return {
        "total_signed_contribution": total_signed,
        "total_absolute_attribution_mass": total_mass,
        "share_defined": bool(total_mass),
        "dominant_modalities_by_absolute_share": dominant,
        "modality_records": modalities,
    }


def semantics(method, output):
    if method == "lime":
        return "local_surrogate_standardized_contribution", "local_surrogate_intercept_not_model_baseline"
    if method in ("tree_shap", "kernel_shap"):
        return f"shapley_{output}_contribution", "mean_background_model_output"
    if method == "integrated_gradients":
        return "integrated_gradients_probability_contribution", "model_output_at_background_mean_input"
    return "exact_linear_log_odds_contribution", "model_output_at_background_mean_input"


def aggregate_record(record, route, source_name, row, transformed):
    model_id, method, output = route
    features = check_source_record(record, model_id, method, output, row, transformed)
    aggregation = aggregate_features(features)
    attribution_semantics, baseline_semantics = semantics(method, output)
    reconstruction = number(record["baseline_output"], "Source baseline") + aggregation["total_signed_contribution"]
    require(close(reconstruction, record["reconstructed_output"]), "Modality reconstruction failed.")
    return {
        "model_id": model_id, "method": method, "output_space": output,
        "source_name": source_name, "source_record_digest": digest(record),
        "observation_id": row["observation_id"], "participant_id": row["participant_id"],
        "partition": "validation", "attribution_semantics": attribution_semantics,
        "baseline_semantics": baseline_semantics,
        "baseline_output": record["baseline_output"],
        "model_output": record["model_output"], "model_probability": record["model_probability"],
        "source_reconstructed_output": record["reconstructed_output"],
        "modality_reconstructed_output": reconstruction,
        "aggregation_reconstruction_absolute_error": abs(reconstruction-record["reconstructed_output"]),
        "source_additivity_absolute_error": record.get("additivity_absolute_error") if method != "lime" else None,
        "source_local_r2": record["local_r2"] if method == "lime" else None,
        "source_local_prediction_absolute_error": record["local_prediction_absolute_error"] if method == "lime" else None,
        "source_quality_reference_passed": record["quality_reference_passed"] if method == "lime" else None,
        **aggregation,
        "data_origin": "synthetic", "is_clinical_assessment": False,
    }


def summarize_route(records):
    result = []
    for modality in MODALITY_FEATURES:
        rows = [next(m for m in r["modality_records"] if m["modality"] == modality) for r in records]
        shares = [m["normalized_attribution_share"] for m in rows if m["normalized_attribution_share"] is not None]
        shares_fidelity = [
            m["normalized_attribution_share"]
            for r, m in zip(records, rows, strict=True)
            if r["source_quality_reference_passed"] is True and m["normalized_attribution_share"] is not None
        ]
        result.append({
            "modality": modality, "observation_count": len(rows), "share_defined_count": len(shares),
            "mean_normalized_attribution_share": math.fsum(shares)/len(shares) if shares else None,
            "mean_signed_contribution": math.fsum(m["signed_contribution"] for m in rows)/len(rows),
            "mean_absolute_attribution_mass": math.fsum(m["absolute_attribution_mass"] for m in rows)/len(rows),
            "mean_feature_availability_fraction": math.fsum(m["feature_availability_fraction"] for m in rows)/len(rows),
            "all_imputed_observation_count": sum(m["availability_status"] == "all_imputed" for m in rows),
            "dominant_or_tied_observation_count": sum(modality in r["dominant_modalities_by_absolute_share"] for r in records),
            "lime_fidelity_passed_share_count": len(shares_fidelity),
            "lime_fidelity_passed_mean_share": math.fsum(shares_fidelity)/len(shares_fidelity) if shares_fidelity else None,
        })
    return result


def build_modality_aggregation():
    # Reuse the validated frozen sample context only. No model() call.
    from reference_explanation_model import ReferenceExplanationContext

    before = source_snapshot()
    context = ReferenceExplanationContext()
    require(list(context.feature_names) == list(FEATURE_NAMES), "Frozen feature schema mismatch.")
    registry = read_json(REGISTRY_PATH)
    verify_digest(registry, "registry_digest")
    require(registry["registry_digest"] == context.registry_digest, "Frozen registry mismatch.")
    rows = context.rows("evaluation")
    require(len(rows) == EVALUATION_SIZE and all(r["partition"] == "validation" for r in rows),
            "Evaluation partition mismatch.")
    ids = [r["observation_id"] for r in rows]
    require(len(set(ids)) == EVALUATION_SIZE, "Duplicate frozen evaluation IDs.")
    matrices = {model_id: context.matrix(model_id, "evaluation").tolist() for model_id in MODEL_IDS}
    sources, experiments = [], []
    for name in SOURCE_NAMES:
        found, metadata = verify_source(name, context, registry)
        sources.append(metadata)
        for route in ROUTES[name]:
            model_id, method, output = route
            source_records = found[route]
            by_id = {record["observation_id"]: record for record in source_records}
            require(len(by_id) == EVALUATION_SIZE and set(by_id) == set(ids),
                    f"{name}/{model_id}/{method}: frozen observation coverage mismatch.")
            records = []
            for row, transformed in zip(rows, matrices[model_id], strict=True):
                try:
                    records.append(aggregate_record(by_id[row["observation_id"]], route, name, row, transformed))
                except Exception as error:
                    raise ModalityAggregationError(
                        f"{name}/{model_id}/{method}/{row['observation_id']}: {error}"
                    ) from error
            experiments.append({
                "model_id": model_id, "model_version": registry["models"][model_id]["model_version"],
                "model_digest": registry["models"][model_id]["model_digest"],
                "method": method, "output_space": output, "source_name": name,
                "observations": records, "modality_summary": summarize_route(records),
            })
    require(len(experiments) == EXPECTED_ROUTE_COUNT, "Route count mismatch.")
    require(source_snapshot() == before, "Source artifact, report or registry changed.")
    context.assert_sources_preserved()
    records = [r for e in experiments for r in e["observations"]]
    artifact = {
        "interface_version": INTERFACE_VERSION, "dataset_id": "DS11",
        "registry_digest": context.registry_digest, "sample_digest": context.sample_digest,
        "feature_names": list(FEATURE_NAMES),
        "modality_feature_mapping": {m: list(names) for m, names in MODALITY_FEATURES.items()},
        "sources": sources, "model_method_experiments": experiments,
        "route_count": len(experiments), "evaluation_count_per_route": EVALUATION_SIZE,
        "total_explanations": len(records),
        "total_source_feature_attributions": len(records)*FEATURE_COUNT,
        "total_modality_records": sum(len(r["modality_records"]) for r in records),
        "boundaries": {
            "data_origin": "synthetic", "execution_mode": "standalone",
            "source_explanations_reused": True, "modality_aggregation_performed": True,
            "new_trained_model_execution": False, "new_feature_explanation_generation": False,
            "model_training_performed": False, "preprocessing_refitted": False,
            "target_labels_loaded": False, "original_ds11_feature_file_loaded": False,
            "test_predictive_evaluation": False, "canonical_explanation_integration": False,
            "is_clinical_assessment": False,
        },
    }
    artifact["artifact_digest"] = digest(artifact)
    return artifact


def write_json_once(document, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(read_json(path) == document, f"Existing artifact differs: {path}.")
        return "EXISTING_VERIFIED"
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(document, handle, indent=2, ensure_ascii=True, allow_nan=False)
        handle.write("\n")
    return "CREATED"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    print("="*65)
    print("C4 - MULTIMODAL ATTRIBUTION AGGREGATION")
    print("="*65)
    try:
        if args.check:
            for name, spec in SOURCES.items():
                a, r = read_json(spec["artifact"]), read_json(spec["report"])
                print(name, "artifact fields:", sorted(a), flush=True)
                print(name, "report fields:", sorted(r), flush=True)
        artifact = build_modality_aggregation()
        for item in artifact["sources"]:
            print(item["source_name"], "source integrity: PASS;",
                  "report linkage:", item["report_artifact_linkage"])
        print("Model-method routes:", artifact["route_count"])
        print("Source explanations:", artifact["total_explanations"])
        print("Source feature attributions:", artifact["total_source_feature_attributions"])
        print("Generated modality records:", artifact["total_modality_records"])
        print("Source preservation: PASS")
        print("New trained-model execution: false")
        if args.check:
            print("Source contract preflight: PASS; no artifact written.")
        else:
            print("Artifact write:", write_json_once(artifact, ARTIFACT_PATH))
            print("Artifact:", ARTIFACT_PATH)
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
