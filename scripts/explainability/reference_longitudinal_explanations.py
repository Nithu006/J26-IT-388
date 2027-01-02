"""C4 Step 3.9: time-ordered comparisons of already validated synthetic attributions."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
SOURCE_PATH = ROOT_DIR / "artifacts/explainability/reference_modality_aggregation/v1.0.0/aggregations.json"
SOURCE_REPORT_PATH = ROOT_DIR / "reports/explainability/reference_modality_aggregation_report.json"
ARTIFACT_PATH = ROOT_DIR / "artifacts/explainability/reference_longitudinal_explanations/v1.0.0/longitudinal_explanations.json"
INTERFACE_VERSION = "reference-longitudinal-explanations-v1.0.0"
SOURCE_VERSION = "reference-modality-aggregation-v1.0.0"
MODALITIES = ("text", "image", "behavior")
MODELS = ("c4-reference-logistic", "c4-reference-random-forest", "c4-reference-xgboost", "c4-reference-mlp")
ROUTES = {
    (MODELS[0], "exact_linear_attribution", "log_odds"),
    (MODELS[1], "tree_shap", "probability"),
    (MODELS[2], "tree_shap", "raw_margin"),
    (MODELS[3], "integrated_gradients", "probability"),
    *((m, method, "probability") for m in MODELS for method in ("kernel_shap", "lime")),
}
EVALUATION_COUNT = 32
TOLERANCE = 1e-9
ORDINAL_PATTERN = re.compile(r"DS11-(P[0-9]+)-W([0-9]+)")
HASH_PATTERN = re.compile(r"[0-9a-f]{64}")


class LongitudinalExplanationError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise LongitudinalExplanationError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode("utf-8")).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def verify_digest(document, field):
    require(isinstance(document, dict), "Expected a JSON object.")
    value = document.get(field)
    require(isinstance(value, str) and HASH_PATTERN.fullmatch(value), f"Invalid {field}.")
    require(digest({k: v for k, v in document.items() if k != field}) == value,
            f"Digest mismatch: {field}.")
    return value


def number(value, label):
    require(type(value) in (float, int) and math.isfinite(value), f"Invalid numeric value: {label}.")
    return float(value)


def close(a, b):
    return abs(a - b) <= TOLERANCE


def relative(path):
    try:
        return Path(path).resolve().relative_to(ROOT_DIR).as_posix()
    except ValueError:
        return Path(path).name


def window_identity(observation_id):
    require(isinstance(observation_id, str), "Observation ID must be a string.")
    match = ORDINAL_PATTERN.fullmatch(observation_id)
    require(match is not None, f"Unsupported DS11 observation ID: {observation_id}")
    index = int(match.group(2))
    require(index > 0, f"Invalid window ordinal: {observation_id}")
    return match.group(1), index


def route_key(record):
    return tuple(record[k] for k in ("model_id", "method", "output_space"))


def source_snapshot(source_path, report_path):
    return {"source_artifact_file_digest": file_digest(source_path),
            "source_report_file_digest": file_digest(report_path)}


def verify_source(source, report, snapshot):
    artifact_hash = verify_digest(source, "artifact_digest")
    verify_digest(report, "report_digest")
    require(source["interface_version"] == SOURCE_VERSION and source["dataset_id"] == "DS11",
            "Unexpected source interface or dataset.")
    require(source["boundaries"]["data_origin"] == "synthetic" and
            source["boundaries"]["is_clinical_assessment"] is False,
            "Only synthetic, nonclinical artifacts are supported.")
    require(report["overall_status"] == "PASS_WITH_LIMITATIONS", "Source report has not passed.")
    require(report["artifact_digest"] == artifact_hash and
            report["artifact_file_digest"] == snapshot["source_artifact_file_digest"],
            "Source report does not refer to the exact source artifact.")
    for field in ("registry_digest", "sample_digest"):
        require(isinstance(source[field], str) and HASH_PATTERN.fullmatch(source[field]) and
                report[field] == source[field], f"Source/report mismatch: {field}")
    for check in ("signed_conservation", "absolute_conservation", "normalized_share_validation",
                  "availability_provenance", "source_reconstruction_preservation",
                  "deterministic_aggregation_reproduction", "source_preservation",
                  "artifact_preservation"):
        require(report[check] == "PASS", f"Upstream validation failed: {check}")
    expected_counts = {"route_count": len(ROUTES), "total_explanations": len(ROUTES)*EVALUATION_COUNT,
                       "total_modality_records": len(ROUTES)*EVALUATION_COUNT*len(MODALITIES)}
    for field, expected in expected_counts.items():
        require(source[field] == expected and report[field] == expected, f"Invalid count: {field}")
    require(source["evaluation_count_per_route"] == EVALUATION_COUNT, "Evaluation count mismatch.")


def make_point(record, route):
    """Copy only comparison-relevant fields from a verified modality record."""
    require(route_key(record) == route, "Observation route mismatch.")
    require(record["partition"] == "validation" and record["data_origin"] == "synthetic" and
            record["is_clinical_assessment"] is False, "Ineligible observation.")
    observation_id = record["observation_id"]
    token, ordinal = window_identity(observation_id)
    participant_id = record["participant_id"]
    require(isinstance(participant_id, str) and bool(participant_id.strip()), "Invalid participant ID.")
    # If the canonical participant ID uses a recognized DS11 token, verify directly.
    if re.fullmatch(r"(?:DS11-)?P[0-9]+", participant_id):
        require(participant_id.removeprefix("DS11-") == token, "Participant/observation ID mismatch.")
    modalities = {}
    require(len(record["modality_records"]) == len(MODALITIES), "Incorrect modality count.")
    for item in record["modality_records"]:
        name = item["modality"]
        require(name in MODALITIES and name not in modalities, "Duplicate or unknown modality.")
        group = {k: number(item[k], k) for k in
                 ("signed_contribution", "absolute_attribution_mass",
                  "observed_absolute_mass", "imputed_absolute_mass")}
        require(group["absolute_attribution_mass"] >= 0 and
                group["observed_absolute_mass"] >= 0 and group["imputed_absolute_mass"] >= 0 and
                close(group["absolute_attribution_mass"],
                      group["observed_absolute_mass"] + group["imputed_absolute_mass"]),
                "Invalid absolute attribution mass.")
        require(abs(group["signed_contribution"]) <= group["absolute_attribution_mass"] + TOLERANCE,
                "Signed contribution exceeds absolute mass.")
        for field in ("observed_feature_count", "imputed_feature_count"):
            value = item[field]
            require(type(value) is int and 0 <= value <= 4, f"Invalid {field}.")
            group[field] = value
        require(group["observed_feature_count"] + group["imputed_feature_count"] == 4 and
                item["feature_count"] == 4, "Feature availability count mismatch.")
        share = item["normalized_attribution_share"]
        group["normalized_attribution_share"] = None if share is None else number(share, "share")
        if share is not None:
            require(0 <= group["normalized_attribution_share"] <= 1, "Share outside [0,1].")
        modalities[name] = group
    require(set(modalities) == set(MODALITIES), "Missing modality.")
    groups = {m: modalities[m] for m in MODALITIES}
    total_mass = math.fsum(m["absolute_attribution_mass"] for m in groups.values())
    for group in groups.values():
        share = group["normalized_attribution_share"]
        if total_mass == 0:
            require(share is None, "Zero total mass must have undefined shares.")
        else:
            require(share is not None and close(share, group["absolute_attribution_mass"]/total_mass),
                    "Normalized mass share mismatch.")
    require(record["share_defined"] is (total_mass > 0), "Share availability mismatch.")
    require(close(number(record["total_absolute_attribution_mass"], "total_mass"), total_mass),
            "Source absolute mass mismatch.")
    dominant = record["dominant_modalities_by_absolute_share"]
    expected_dominant = ([] if total_mass == 0 else [
        m for m in MODALITIES if abs(groups[m]["normalized_attribution_share"] -
                                     max(g["normalized_attribution_share"] for g in groups.values())) <= 1e-12])
    require(isinstance(dominant, list) and len(dominant) == len(set(dominant)) and
            set(dominant) == set(expected_dominant), "Dominant modality mismatch.")
    baseline = number(record["baseline_output"], "baseline")
    reconstructed = number(record["modality_reconstructed_output"], "reconstructed")
    source_reconstructed = number(record["source_reconstructed_output"], "source_reconstructed")
    signed_sum = math.fsum(g["signed_contribution"] for g in groups.values())
    require(close(signed_sum, number(record["total_signed_contribution"], "total_signed")) and
            close(baseline + signed_sum, reconstructed) and close(reconstructed, source_reconstructed),
            "Point reconstruction failed.")
    probability = number(record["model_probability"], "model_probability")
    require(0 <= probability <= 1, "Invalid model probability.")
    quality = record["source_quality_reference_passed"]
    require(type(quality) is bool if route[1] == "lime" else quality is None,
            "Unexpected LIME quality flag.")
    source_hash = record["source_record_digest"]
    require(isinstance(source_hash, str) and HASH_PATTERN.fullmatch(source_hash), "Invalid source record digest.")
    return {
        "observation_id": observation_id, "participant_id": participant_id,
        "observation_participant_token": token, "window_ordinal": ordinal,
        "source_record_digest": source_hash,
        "baseline_output": baseline,
        "model_output": number(record["model_output"], "model_output"),
        "model_probability": probability,
        "reconstructed_output": reconstructed,
        "total_absolute_attribution_mass": total_mass,
        "dominant_modalities": expected_dominant,
        "share_defined": total_mass > 0,
        "lime_quality_reference_passed": quality,
        "modalities": groups,
    }


def compare_points(before, after):
    require(before["participant_id"] == after["participant_id"], "Cross-participant comparison prohibited.")
    gap = after["window_ordinal"] - before["window_ordinal"]
    require(gap > 0, "Duplicate or non-increasing ordinal.")
    share_defined = before["share_defined"] and after["share_defined"]
    modal_changes = {}
    for name in MODALITIES:
        a, b = before["modalities"][name], after["modalities"][name]
        changes = {f"{field}_delta": b[field] - a[field] for field in (
            "signed_contribution", "absolute_attribution_mass", "observed_absolute_mass",
            "imputed_absolute_mass", "observed_feature_count", "imputed_feature_count")}
        changes["normalized_share_delta"] = (
            b["normalized_attribution_share"] - a["normalized_attribution_share"] if share_defined else None)
        modal_changes[name] = changes
    if share_defined:
        share_delta_sum = math.fsum(m["normalized_share_delta"] for m in modal_changes.values())
        require(close(share_delta_sum, 0.0), "Transition share differences do not sum to zero.")
        share_shift = 0.5 * math.fsum(abs(m["normalized_share_delta"]) for m in modal_changes.values())
        require(0 <= share_shift <= 1 + TOLERANCE, "Invalid share redistribution.")
    else:
        share_shift = None
    baseline_delta = after["baseline_output"] - before["baseline_output"]
    contribution_delta = math.fsum(m["signed_contribution_delta"] for m in modal_changes.values())
    reconstructed_delta = after["reconstructed_output"] - before["reconstructed_output"]
    model_delta = after["model_output"] - before["model_output"]
    require(close(baseline_delta + contribution_delta, reconstructed_delta),
            "Transition reconstruction failed.")
    quality_a, quality_b = before["lime_quality_reference_passed"], after["lime_quality_reference_passed"]
    require((quality_a is None) == (quality_b is None), "Mixed LIME/non-LIME points.")
    return {
        "from_observation_id": before["observation_id"], "to_observation_id": after["observation_id"],
        "from_window_ordinal": before["window_ordinal"], "to_window_ordinal": after["window_ordinal"],
        "window_gap": gap, "consecutive_windows": gap == 1,
        "unobserved_intermediate_window_count": gap - 1,
        "baseline_output_delta": baseline_delta, "total_signed_contribution_delta": contribution_delta,
        "reconstructed_output_delta": reconstructed_delta, "model_output_delta": model_delta,
        "model_probability_delta": after["model_probability"] - before["model_probability"],
        "model_minus_reconstruction_delta": model_delta - reconstructed_delta,
        "delta_reconstruction_absolute_error": abs(baseline_delta + contribution_delta - reconstructed_delta),
        "share_redistribution": share_shift,
        "dominant_modality_set_changed": (set(before["dominant_modalities"]) !=
                                          set(after["dominant_modalities"]) if share_defined else None),
        "lime_both_endpoints_quality_passed": (quality_a and quality_b if quality_a is not None else None),
        "modality_changes": modal_changes,
    }


def mean(values):
    return math.fsum(values)/len(values) if values else None


def summarize(timelines):
    changes = [t for group in timelines for t in group["transitions"]]
    consecutive = [t for t in changes if t["consecutive_windows"]]
    gapped = [t for t in changes if not t["consecutive_windows"]]
    fidelity = [t for t in changes if t["lime_both_endpoints_quality_passed"] is True]

    def group_stats(items):
        shifts = [t["share_redistribution"] for t in items if t["share_redistribution"] is not None]
        return {"comparison_count": len(items), "defined_share_comparison_count": len(shifts),
                "mean_share_redistribution": mean(shifts),
                "dominant_modality_set_change_count": sum(t["dominant_modality_set_changed"] is True for t in items)}
    return {
        "participant_count": len(timelines),
        "repeated_participant_count": sum(len(t["points"]) >= 2 for t in timelines),
        "singleton_participant_count": sum(len(t["points"]) == 1 for t in timelines),
        "observation_count": sum(len(t["points"]) for t in timelines),
        "all_available_comparisons": group_stats(changes),
        "consecutive_comparisons": group_stats(consecutive),
        "gapped_comparisons": group_stats(gapped),
        "lime_both_endpoints_passed_comparisons": group_stats(fidelity),
        "maximum_delta_reconstruction_error": max((t["delta_reconstruction_absolute_error"] for t in changes), default=None),
    }


def build_route(experiment):
    key = route_key(experiment)
    require(key in ROUTES, f"Unrecognized explanation route: {key}")
    require(len(experiment["observations"]) == EVALUATION_COUNT, "Wrong frozen sample size.")
    grouped = defaultdict(list)
    identities = {}
    tokens = {}
    participant_tokens = {}
    for record in experiment["observations"]:
        point = make_point(record, key)
        obs, participant, token = (point[k] for k in ("observation_id", "participant_id", "observation_participant_token"))
        require(obs not in identities, f"Duplicate observation: {obs}")
        require(tokens.setdefault(token, participant) == participant and
                participant_tokens.setdefault(participant, token) == token,
                "Ambiguous participant-to-observation-token mapping.")
        availability = tuple((m, point["modalities"][m]["observed_feature_count"]) for m in MODALITIES)
        identities[obs] = (participant, point["window_ordinal"], availability)
        grouped[participant].append(point)
    timelines = []
    for participant in sorted(grouped):
        points = sorted(grouped[participant], key=lambda p: p["window_ordinal"])
        require(len({p["window_ordinal"] for p in points}) == len(points), "Duplicate participant window ordinal.")
        transitions = [compare_points(a, b) for a, b in zip(points, points[1:])]
        timelines.append({"participant_id": participant, "points": points, "transitions": transitions})
    result = dict(zip(("model_id", "method", "output_space"), key))
    result.update(model_version=experiment["model_version"], model_digest=experiment["model_digest"],
                  source_name=experiment["source_name"], timelines=timelines, summary=summarize(timelines))
    return result, identities


def build_longitudinal_explanations(source_path=SOURCE_PATH, report_path=SOURCE_REPORT_PATH):
    snapshot = source_snapshot(source_path, report_path)
    source, report = read_json(source_path), read_json(report_path)
    verify_source(source, report, snapshot)
    experiments, seen, common = [], set(), None
    for experiment in source["model_method_experiments"]:
        key = route_key(experiment)
        require(key not in seen, "Duplicate model-method route.")
        seen.add(key)
        result, identities = build_route(experiment)
        require(common is None or common == identities, "Frozen observation alignment mismatch across routes.")
        common = identities
        experiments.append(result)
    require(seen == ROUTES, "Missing explanation routes.")
    first = experiments[0]["summary"]
    pair_count = first["all_available_comparisons"]["comparison_count"]
    consecutive = first["consecutive_comparisons"]["comparison_count"]
    gapped = first["gapped_comparisons"]["comparison_count"]
    require(pair_count == EVALUATION_COUNT - first["participant_count"] and
            pair_count == consecutive + gapped, "Unexpected coverage count.")
    coverage_status = ("NO_REPEATED_PARTICIPANTS" if pair_count == 0 else
                       "GAPPED_ONLY" if consecutive == 0 else "PARTIAL_SAMPLED_WINDOWS")
    require(snapshot == source_snapshot(source_path, report_path), "Source files changed during generation.")
    artifact = {
        "interface_version": INTERFACE_VERSION, "dataset_id": "DS11",
        "partition": "validation", "registry_digest": source["registry_digest"],
        "sample_digest": source["sample_digest"],
        "source": {"artifact_path": relative(source_path), "report_path": relative(report_path),
                   "artifact_digest": source["artifact_digest"], "report_digest": report["report_digest"], **snapshot},
        "temporal_order_source": "DS11_observation_id_window_ordinal",
        "temporal_coverage_status": coverage_status,
        "observation_count_per_route": EVALUATION_COUNT,
        "route_count": len(experiments), "participant_count": first["participant_count"],
        "repeated_participant_count": first["repeated_participant_count"],
        "singleton_participant_count": first["singleton_participant_count"],
        "comparison_count_per_route": pair_count, "consecutive_comparison_count_per_route": consecutive,
        "gapped_comparison_count_per_route": gapped, "total_timeline_points": len(experiments)*EVALUATION_COUNT,
        "total_route_comparisons": len(experiments)*pair_count,
        "model_method_experiments": experiments,
        "boundaries": {"data_origin": "synthetic", "execution_mode": "standalone",
                       "source_explanations_reused": True, "new_trained_model_execution": False,
                       "new_feature_explanation_generation": False, "target_labels_loaded": False,
                       "test_predictive_evaluation": False, "timestamps_inferred": False,
                       "missing_windows_interpolated": False, "cross_route_attributions_pooled": False,
                       "canonical_explanation_integration": False, "is_clinical_assessment": False},
    }
    artifact["artifact_digest"] = digest(artifact)
    return artifact


def write_text_once(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == content.encode("utf-8"), f"Existing file differs; preserve it: {path}")
        return "UNCHANGED"
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
    return "CREATED"


def write_json_once(path, document):
    return write_text_once(path, json.dumps(document, indent=2, ensure_ascii=True, allow_nan=False) + "\n")


def print_summary(artifact):
    for key in ("route_count", "total_timeline_points", "participant_count",
                "repeated_participant_count", "singleton_participant_count",
                "comparison_count_per_route", "consecutive_comparison_count_per_route",
                "gapped_comparison_count_per_route", "total_route_comparisons", "temporal_coverage_status"):
        print(f"{key}: {artifact[key]}")
    print("Source preservation: PASS")
    print("New trained-model execution: false")
    print("Clinical assessment: false")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify and calculate without writing artifacts.")
    args = parser.parse_args()
    print("="*65 + "\nC4 - LONGITUDINAL EXPLANATION GENERATION\n" + "="*65)
    try:
        artifact = build_longitudinal_explanations()
        print_summary(artifact)
        if args.check:
            print("Read-only preflight: PASS; no file written.")
        else:
            print("Artifact:", write_json_once(ARTIFACT_PATH, artifact), ARTIFACT_PATH)
        return 0
    except Exception as error:
        print(f"GENERATION FAILED: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
