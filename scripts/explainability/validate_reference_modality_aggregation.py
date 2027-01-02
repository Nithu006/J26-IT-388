from __future__ import annotations

import math
import sys
import traceback
from pathlib import Path

from reference_modality_aggregation import (
    ROOT_DIR, ARTIFACT_PATH, INTERFACE_VERSION, EXPECTED_ROUTE_COUNT,
    EVALUATION_SIZE, FEATURE_COUNT, SOURCE_NAMES, ROUTES,
    MODALITY_FEATURES, FEATURE_NAMES, SHARE_TIE_TOLERANCE,
    digest, file_digest, read_json, require, close, number, direction,
    verify_digest, build_modality_aggregation, write_json_once,
)

REPORT_JSON = ROOT_DIR / "reports" / "explainability" / "reference_modality_aggregation_report.json"
REPORT_MD = ROOT_DIR / "reports" / "explainability" / "reference_modality_aggregation_report.md"


def validate_modality_record(record):
    """Independent scalar checks of recorded modality decomposition."""
    groups = record["modality_records"]
    require([g["modality"] for g in groups] == list(MODALITY_FEATURES), "Modality order mismatch.")
    signed = number(record["total_signed_contribution"], "Total signed contribution")
    total_mass = number(record["total_absolute_attribution_mass"], "Total absolute attribution mass")
    require(total_mass >= 0 and abs(signed) <= total_mass + 1e-9, "Invalid total attribution mass.")
    require(record["share_defined"] is (total_mass > 0.0), "Share definition mismatch.")
    signed_groups, masses, shares = [], [], []
    for g in groups:
        modality = g["modality"]
        names = list(MODALITY_FEATURES[modality])
        require(g["feature_names"] == names and g["feature_count"] == len(names), "Modality feature mapping mismatch.")
        observed = g["observed_feature_names"]
        imputed = g["imputed_feature_names"]
        require(len(set(observed)) == len(observed) and len(set(imputed)) == len(imputed)
                and not set(observed) & set(imputed) and set(observed) | set(imputed) == set(names),
                "Feature provenance partition mismatch.")
        require(g["observed_feature_count"] == len(observed) and g["imputed_feature_count"] == len(imputed),
                "Feature provenance count mismatch.")
        require(close(g["feature_availability_fraction"], len(observed)/len(names)), "Availability fraction mismatch.")
        expected_status = "all_observed" if not imputed else "all_imputed" if not observed else "partially_imputed"
        require(g["availability_status"] == expected_status and g["real_world_evidence"] is False,
                "Availability or evidence status mismatch.")
        value = number(g["signed_contribution"], "Modality signed contribution")
        mass = number(g["absolute_attribution_mass"], "Modality attribution mass")
        positive = number(g["positive_attribution_mass"], "Positive mass")
        negative = number(g["negative_attribution_mass"], "Negative mass")
        require(min(mass, positive, negative) >= 0.0, "Negative absolute mass.")
        require(close(positive + negative, mass) and close(positive - negative, value),
                "Positive/negative decomposition mismatch.")
        require(close(abs(value), g["absolute_net_contribution"])
                and g["direction"] == direction(value), "Net contribution mismatch.")
        observed_mass = number(g["observed_absolute_mass"], "Observed mass")
        imputed_mass = number(g["imputed_absolute_mass"], "Imputed mass")
        observed_value = number(g["observed_signed_contribution"], "Observed net contribution")
        imputed_value = number(g["imputed_signed_contribution"], "Imputed net contribution")
        require(min(observed_mass, imputed_mass) >= 0.0 and close(observed_mass + imputed_mass, mass)
                and close(observed_value + imputed_value, value), "Observed/imputed conservation mismatch.")
        require(abs(observed_value) <= observed_mass + 1e-9 and abs(imputed_value) <= imputed_mass + 1e-9,
                "Observed/imputed net contribution exceeds mass.")
        if not observed:
            require(observed_mass == 0 and observed_value == 0, "No observed features, but observed mass recorded.")
        if not imputed:
            require(imputed_mass == 0 and imputed_value == 0, "No imputed features, but imputed mass recorded.")
        if mass == 0:
            require(g["cancellation_fraction"] is None and g["imputed_mass_fraction"] is None,
                    "Undefined zero-mass fraction must be null.")
        else:
            expected_cancellation = max(0.0, min(1.0, 1.0-abs(value)/mass))
            require(close(g["cancellation_fraction"], expected_cancellation)
                    and close(g["imputed_mass_fraction"], imputed_mass/mass), "Modality fraction mismatch.")
        share = g["normalized_attribution_share"]
        if total_mass == 0:
            require(share is None, "Zero-total share must be null.")
        else:
            require(type(share) in (int, float) and 0.0 <= share <= 1.0 and close(share, mass/total_mass),
                    "Normalized modality share mismatch.")
            shares.append(share)
        signed_groups.append(value)
        masses.append(mass)
    require(close(math.fsum(signed_groups), signed), "Signed conservation failed.")
    require(close(math.fsum(masses), total_mass), "Absolute conservation failed.")
    if total_mass > 0:
        require(close(math.fsum(shares), 1.0), "Shares must sum to one.")
        expected_dominant = [g["modality"] for g in groups
                             if close(g["normalized_attribution_share"], max(shares), SHARE_TIE_TOLERANCE)]
    else:
        expected_dominant = []
    require(record["dominant_modalities_by_absolute_share"] == expected_dominant, "Dominant modality tie handling mismatch.")
    reconstructed = number(record["baseline_output"], "Baseline") + math.fsum(signed_groups)
    require(close(reconstructed, record["modality_reconstructed_output"])
            and close(reconstructed, record["source_reconstructed_output"])
            and close(abs(reconstructed-record["source_reconstructed_output"]),
                      record["aggregation_reconstruction_absolute_error"]),
            "Source output conservation failed.")
    require(record["partition"] == "validation" and record["data_origin"] == "synthetic"
            and record["is_clinical_assessment"] is False, "Research boundary mismatch.")
    if record["method"] == "lime":
        require(record["source_additivity_absolute_error"] is None
                and type(record["source_quality_reference_passed"]) is bool,
                "LIME reconstruction semantics mismatch.")
    else:
        require(record["source_quality_reference_passed"] is None and record["source_local_r2"] is None
                and record["source_local_prediction_absolute_error"] is None,
                "Unexpected LIME quality fields on non-LIME record.")
        require(close(abs(record["model_output"]-record["source_reconstructed_output"]),
                      record["source_additivity_absolute_error"]), "Source additive error mismatch.")
    return abs(reconstructed-record["source_reconstructed_output"])


def assess_modality_aggregation(artifact_path=ARTIFACT_PATH):
    stored_hash = file_digest(artifact_path)
    artifact = read_json(artifact_path)
    verify_digest(artifact, "artifact_digest")
    require(artifact["interface_version"] == INTERFACE_VERSION, "Interface mismatch.")
    require(artifact["feature_names"] == list(FEATURE_NAMES), "Feature schema mismatch.")
    require(artifact["modality_feature_mapping"] == {k:list(v) for k,v in MODALITY_FEATURES.items()},
            "Modality mapping mismatch.")
    experiments = artifact["model_method_experiments"]
    expected_routes = [(name, *route) for name in SOURCE_NAMES for route in ROUTES[name]]
    require([(e["source_name"], e["model_id"], e["method"], e["output_space"]) for e in experiments]
            == expected_routes, "Model-method coverage mismatch.")
    errors, summaries, all_records = [], [], []
    for experiment in experiments:
        records = experiment["observations"]
        require(len(records) == EVALUATION_SIZE and len({r["observation_id"] for r in records}) == EVALUATION_SIZE,
                "Incomplete or duplicate observations.")
        for record in records:
            require((record["model_id"], record["method"], record["output_space"])
                    == (experiment["model_id"], experiment["method"], experiment["output_space"]),
                    "Observation route mismatch.")
            errors.append(validate_modality_record(record))
        all_records.extend(records)
        summaries.append({
            "model_id": experiment["model_id"], "method": experiment["method"],
            "output_space": experiment["output_space"],
            "modality_summary": experiment["modality_summary"],
        })
    require(len(experiments) == artifact["route_count"] == EXPECTED_ROUTE_COUNT, "Route count mismatch.")
    require(len(all_records) == artifact["total_explanations"] == 384, "Explanation count mismatch.")
    require(sum(len(r["modality_records"]) for r in all_records) == artifact["total_modality_records"] == 1152,
            "Modality record count mismatch.")
    require(artifact["total_source_feature_attributions"] == len(all_records)*FEATURE_COUNT,
            "Source attribution count mismatch.")
    # Full deterministic rebuild of the aggregation, not of the source explainers.
    regenerated = build_modality_aggregation()
    require(regenerated == artifact, "Artifact-only aggregation reproduction failed.")
    require(file_digest(artifact_path) == stored_hash, "Stored artifact modified.")
    report = {
        "interface_version": INTERFACE_VERSION, "overall_status": "PASS_WITH_LIMITATIONS",
        "artifact_digest": artifact["artifact_digest"], "artifact_file_digest": stored_hash,
        "registry_digest": artifact["registry_digest"], "sample_digest": artifact["sample_digest"],
        "sources": artifact["sources"], "route_count": EXPECTED_ROUTE_COUNT,
        "total_explanations": len(all_records), "total_source_feature_attributions": len(all_records)*FEATURE_COUNT,
        "total_modality_records": artifact["total_modality_records"],
        "zero_total_mass_explanations": sum(not r["share_defined"] for r in all_records),
        "maximum_aggregation_reconstruction_error": max(errors),
        "route_summaries": summaries,
        "signed_conservation": "PASS", "absolute_conservation": "PASS",
        "normalized_share_validation": "PASS", "availability_provenance": "PASS",
        "source_reconstruction_preservation": "PASS", "deterministic_aggregation_reproduction": "PASS",
        "source_preservation": "PASS", "artifact_preservation": "PASS",
        "boundaries": artifact["boundaries"],
        "limitations": [
            "Synthetic numerical explanation experiment only.",
            "Grouping features does not produce game-theoretic group Shapley values.",
            "Normalized shares are descriptive attribution proportions, not probabilities or causal effects.",
            "Different output spaces and method-specific baseline semantics are not pooled.",
            "Imputed input contributions are retained but are not observed evidence.",
            "LIME fidelity failures remain present in all-observation summaries.",
            "Dominance counts include ties and need not sum to the number of observations.",
            "No new predictive evaluation, explanation generation or clinical validation.",
        ],
    }
    report["report_digest"] = digest(report)
    return report


def fmt(value):
    return "N/A" if value is None else f"{value:.6f}"


def render_markdown(report):
    lines = [
        "# C4 Multimodal Attribution Aggregation", "",
        f"- Status: {report['overall_status']}",
        f"- Model-method routes: {report['route_count']}",
        f"- Source explanations: {report['total_explanations']}",
        f"- Source feature attributions: {report['total_source_feature_attributions']}",
        f"- Modality records: {report['total_modality_records']}",
        f"- Zero-total-mass explanations: {report['zero_total_mass_explanations']}",
        f"- Maximum reconstruction error: {report['maximum_aggregation_reconstruction_error']:.12g}",
        "", "## Source verification", "",
    ]
    lines.extend(f"- {s['source_name']}: {s['report_status']}; report linkage: {s['report_artifact_linkage']}"
                 for s in report["sources"])
    lines += [
        "", "## Mean modality shares within each route", "",
        "Shares are proportions of absolute attribution mass, not signed effects.",
        "No numerical outputs are pooled across different explanation routes.",
        "", "| Model | Method | Output space | Text | Image | Behavior |",
        "|---|---|---|---:|---:|---:|",
    ]
    for route in report["route_summaries"]:
        shares = [fmt(m["mean_normalized_attribution_share"]) for m in route["modality_summary"]]
        lines.append(f"| {route['model_id']} | {route['method']} | {route['output_space']} | {' | '.join(shares)} |")
    lines += [
        "", "## LIME fidelity-passed subset", "",
        "All LIME records remain in the main summary. The following describes only records meeting both fidelity references.",
        "", "| Model | Count with defined share | Text | Image | Behavior |",
        "|---|---:|---:|---:|---:|",
    ]
    for route in report["route_summaries"]:
        if route["method"] == "lime":
            rows = route["modality_summary"]
            shares = [fmt(m["lime_fidelity_passed_mean_share"]) for m in rows]
            lines.append(f"| {route['model_id']} | {rows[0]['lime_fidelity_passed_share_count']} | {' | '.join(shares)} |")
    lines += ["", "## Validation", "",
              "- Signed and absolute attribution conservation: PASS",
              "- Normalized attribution share and missing-feature provenance: PASS",
              "- Source output reconstruction preserved: PASS",
              "- Full aggregation reproduction: PASS",
              "- Source and artifact preservation: PASS",
              "", "## Limitations", ""]
    lines.extend(f"- {item}" for item in report["limitations"])
    return "\n".join(lines) + "\n"


def write_markdown_once(path: Path, content: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_text(encoding="utf-8") == content, "Existing Markdown report differs.")
        return
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def main():
    print("="*65)
    print("C4 - MULTIMODAL AGGREGATION VALIDATION")
    print("="*65)
    try:
        report = assess_modality_aggregation()
        write_json_once(report, REPORT_JSON)
        write_markdown_once(REPORT_MD, render_markdown(report))
        print("Signed contribution conservation: PASSED")
        print("Absolute attribution conservation: PASSED")
        print("Normalized shares: PASSED")
        print("Availability and imputation provenance: PASSED")
        print("Source reconstruction: PASSED")
        print("Deterministic aggregation reproduction: PASSED")
        print("Source and artifact preservation: PASSED")
        print("Model-method routes:", report["route_count"])
        print("Source explanations:", report["total_explanations"])
        print("Modality records:", report["total_modality_records"])
        print("Zero-total-mass explanations:", report["zero_total_mass_explanations"])
        print("Maximum reconstruction error:", report["maximum_aggregation_reconstruction_error"])
        print("Overall status:", report["overall_status"])
        print("JSON report:", REPORT_JSON)
        print("Markdown report:", REPORT_MD)
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
