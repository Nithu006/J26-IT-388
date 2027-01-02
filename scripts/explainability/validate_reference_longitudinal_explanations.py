"""Validate full reproducibility and temporal invariants of the Step 3.9 artifact."""
from __future__ import annotations

import math
from pathlib import Path
import sys

from reference_longitudinal_explanations import (
    ARTIFACT_PATH, SOURCE_PATH, SOURCE_REPORT_PATH, ROOT_DIR, INTERFACE_VERSION,
    MODALITIES, ROUTES, EVALUATION_COUNT, require, digest, verify_digest, read_json,
    file_digest, source_snapshot, build_longitudinal_explanations, close,
    write_json_once, write_text_once, route_key, window_identity,
)

REPORT_JSON_PATH = ROOT_DIR / "reports/explainability/reference_longitudinal_explanations_report.json"
REPORT_MD_PATH = ROOT_DIR / "reports/explainability/reference_longitudinal_explanations_report.md"


def validate_temporal_invariants(artifact):
    """Independent arithmetic and ordering checks, before exact source replay."""
    require(artifact["interface_version"] == INTERFACE_VERSION, "Unexpected longitudinal interface.")
    require(artifact["dataset_id"] == "DS11" and artifact["partition"] == "validation",
            "Unexpected dataset or partition.")
    require(artifact["boundaries"]["data_origin"] == "synthetic" and
            artifact["boundaries"]["is_clinical_assessment"] is False, "Invalid research boundary.")
    require(artifact["route_count"] == len(ROUTES), "Invalid route count.")
    total_points = total_pairs = 0
    route_identities = None
    seen = set()
    for experiment in artifact["model_method_experiments"]:
        key = route_key(experiment)
        require(key in ROUTES and key not in seen, "Duplicate or unknown route.")
        seen.add(key)
        participants, observations = set(), {}
        consecutive = gapped = 0
        for timeline in experiment["timelines"]:
            participant = timeline["participant_id"]
            require(participant not in participants, "Duplicate participant timeline.")
            participants.add(participant)
            points, changes = timeline["points"], timeline["transitions"]
            require(bool(points) and len(changes) == len(points)-1, "Incorrect transition count.")
            ordinals = []
            for point in points:
                obs = point["observation_id"]
                token, ordinal = window_identity(obs)
                require(point["participant_id"] == participant and token == point["observation_participant_token"]
                        and ordinal == point["window_ordinal"] and obs not in observations,
                        "Timeline identity mismatch.")
                ordinals.append(ordinal)
                observations[obs] = (participant, ordinal)
            require(ordinals == sorted(set(ordinals)), "Invalid chronological order.")
            for before, after, transition in zip(points, points[1:], changes):
                gap = after["window_ordinal"] - before["window_ordinal"]
                require(transition["from_observation_id"] == before["observation_id"] and
                        transition["to_observation_id"] == after["observation_id"] and
                        transition["from_window_ordinal"] == before["window_ordinal"] and
                        transition["to_window_ordinal"] == after["window_ordinal"], "Transition endpoint mismatch.")
                require(gap == transition["window_gap"] and
                        transition["consecutive_windows"] is (gap == 1) and
                        transition["unobserved_intermediate_window_count"] == gap-1, "Incorrect gap accounting.")
                consecutive += gap == 1
                gapped += gap > 1
                modal = transition["modality_changes"]
                require(set(modal) == set(MODALITIES), "Missing delta modality.")
                sum_delta = math.fsum(m["signed_contribution_delta"] for m in modal.values())
                require(close(sum_delta, transition["total_signed_contribution_delta"]), "Signed delta mismatch.")
                actual_reconstruction = (after["reconstructed_output"] - before["reconstructed_output"])
                require(close(transition["baseline_output_delta"] + sum_delta, actual_reconstruction) and
                        close(transition["reconstructed_output_delta"], actual_reconstruction),
                        "Transition reconstruction mismatch.")
                require(close(transition["model_output_delta"], after["model_output"]-before["model_output"]) and
                        close(transition["model_probability_delta"], after["model_probability"]-before["model_probability"]) and
                        close(transition["model_minus_reconstruction_delta"],
                              transition["model_output_delta"]-actual_reconstruction), "Model/surrogate delta mismatch.")
                for m in MODALITIES:
                    a, b = before["modalities"][m], after["modalities"][m]
                    for field in ("signed_contribution", "absolute_attribution_mass",
                                  "observed_absolute_mass", "imputed_absolute_mass",
                                  "observed_feature_count", "imputed_feature_count"):
                        require(close(modal[m][field+"_delta"], b[field]-a[field]), f"Incorrect {m} {field} delta.")
                if before["share_defined"] and after["share_defined"]:
                    expected = [after["modalities"][m]["normalized_attribution_share"] -
                                before["modalities"][m]["normalized_attribution_share"] for m in MODALITIES]
                    for m, expected_delta in zip(MODALITIES, expected):
                        require(close(modal[m]["normalized_share_delta"], expected_delta), "Incorrect share delta.")
                    require(close(math.fsum(expected), 0) and
                            close(transition["share_redistribution"], .5*math.fsum(abs(x) for x in expected)),
                            "Share redistribution mismatch.")
                else:
                    require(transition["share_redistribution"] is None and
                            all(m["normalized_share_delta"] is None for m in modal.values()),
                            "Undefined shares must remain undefined.")
        require(len(observations) == EVALUATION_COUNT, "Wrong route observation count.")
        require(route_identities is None or route_identities == observations, "Cross-route alignment failed.")
        route_identities = observations
        require(len(participants) == artifact["participant_count"] and
                consecutive == artifact["consecutive_comparison_count_per_route"] and
                gapped == artifact["gapped_comparison_count_per_route"] and
                consecutive+gapped == artifact["comparison_count_per_route"] == EVALUATION_COUNT-len(participants),
                "Route coverage mismatch.")
        total_points += len(observations)
        total_pairs += consecutive+gapped
    require(seen == ROUTES and total_points == artifact["total_timeline_points"] and
            total_pairs == artifact["total_route_comparisons"], "Global coverage mismatch.")


def assess_longitudinal_explanations(artifact_path=ARTIFACT_PATH,
                                     source_path=SOURCE_PATH, report_path=SOURCE_REPORT_PATH):
    before = source_snapshot(source_path, report_path)
    artifact_before = file_digest(artifact_path)
    artifact = read_json(artifact_path)
    verify_digest(artifact, "artifact_digest")
    validate_temporal_invariants(artifact)
    rebuilt = build_longitudinal_explanations(source_path, report_path)
    require(artifact == rebuilt, "Exact deterministic reconstruction from verified Step 3.8 source failed.")
    require(before == source_snapshot(source_path, report_path) and
            artifact_before == file_digest(artifact_path), "Source or longitudinal artifact changed.")
    coverage_fields = ("temporal_coverage_status", "route_count", "participant_count",
                       "repeated_participant_count", "singleton_participant_count",
                       "observation_count_per_route", "comparison_count_per_route",
                       "consecutive_comparison_count_per_route", "gapped_comparison_count_per_route",
                       "total_timeline_points", "total_route_comparisons")
    report = {
        "interface_version": INTERFACE_VERSION,
        "overall_status": "PASS_WITH_LIMITATIONS",
        "artifact_digest": artifact["artifact_digest"], "artifact_file_digest": artifact_before,
        "registry_digest": artifact["registry_digest"], "sample_digest": artifact["sample_digest"],
        "source": artifact["source"], **{k: artifact[k] for k in coverage_fields},
        "route_summaries": [{**dict(zip(("model_id", "method", "output_space"), route_key(r))),
                            **r["summary"]} for r in artifact["model_method_experiments"]],
        "checks": {name: "PASS" for name in (
            "artifact_integrity", "source_report_linkage", "participant_alignment", "window_order",
            "transition_gap_accounting", "signed_delta_conservation", "share_redistribution",
            "missing_feature_provenance", "source_output_preservation",
            "deterministic_reconstruction", "source_preservation", "artifact_preservation")},
        "boundaries": artifact["boundaries"],
        "limitations": [
            "Synthetic frozen validation sample; not necessarily complete participant trajectories.",
            "Window ordinals are derived from DS11 IDs, not verified calendar timestamps.",
            "Adjacent available observations can have gaps. No missing windows were reconstructed.",
            "All route comparison counts repeat the same participant-window pairs; not independent samples.",
            "Attribution changes describe model explanations, not causal or clinical changes.",
            "Output spaces are kept separate; LIME reconstructed outputs are local surrogate values.",
            "LIME fidelity failures are retained; both-endpoint fidelity is reported separately.",
            "No held-out test evaluation, new training, new inference, or clinical validation.",
        ],
    }
    if artifact["comparison_count_per_route"] == 0:
        for name in ("transition_gap_accounting", "signed_delta_conservation", "share_redistribution"):
            report["checks"][name] = "NOT_EVALUATED"
    elif not any(r["summary"]["all_available_comparisons"]["defined_share_comparison_count"]
                 for r in artifact["model_method_experiments"]):
        report["checks"]["share_redistribution"] = "NOT_EVALUATED"
    report["report_digest"] = digest(report)
    return report


def render_markdown(report):
    lines = ["# C4 Longitudinal Explanation Generation", "",
             f"- Status: {report['overall_status']}",
             f"- Temporal coverage: {report['temporal_coverage_status']}"]
    for field in ("route_count", "participant_count", "repeated_participant_count", "singleton_participant_count",
                  "observation_count_per_route", "comparison_count_per_route", "consecutive_comparison_count_per_route",
                  "gapped_comparison_count_per_route", "total_timeline_points", "total_route_comparisons"):
        lines.append(f"- {field.replace('_', ' ').capitalize()}: {report[field]}")
    if not report["comparison_count_per_route"]:
        lines += ["", "**No actual repeated-window comparison is available in this frozen sample.**",
                  "Timeline structure is validated, but longitudinal comparison evidence remains pending."]
    elif not report["consecutive_comparison_count_per_route"]:
        lines += ["", "**Only gapped comparisons are available.** No consecutive-window comparison is supported."]
    lines += ["", "## Per-route descriptive results", "",
              "Redistribution is half the sum of absolute modality-share changes; ranges from 0 to 1 when defined.",
              "Counts repeat the same frozen pairs across routes; gapped comparisons are separate.", "",
              "| Model | Method | Output space | Pairs | Consecutive | Gapped | Mean shift: consecutive | Mean shift: gapped | LIME both-endpoint passes |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    fmt = lambda x: "N/A" if x is None else f"{x:.6f}"
    for row in report["route_summaries"]:
        con, gap = row["consecutive_comparisons"], row["gapped_comparisons"]
        lime = row["lime_both_endpoints_passed_comparisons"]["comparison_count"] if row["method"] == "lime" else "N/A"
        lines.append(f"| {row['model_id']} | {row['method']} | {row['output_space']} | "
                     f"{row['all_available_comparisons']['comparison_count']} | {con['comparison_count']} | "
                     f"{gap['comparison_count']} | {fmt(con['mean_share_redistribution'])} | "
                     f"{fmt(gap['mean_share_redistribution'])} | {lime} |")
    lines += ["", "## Validation", ""] + [f"- {k.replace('_', ' ')}: {v}" for k,v in report["checks"].items()]
    lines += ["", "## Limitations", ""] + [f"- {item}" for item in report["limitations"]]
    return "\n".join(lines) + "\n"


def main():
    print("="*65 + "\nC4 - LONGITUDINAL EXPLANATION VALIDATION\n" + "="*65)
    try:
        report = assess_longitudinal_explanations()
        for name, value in report["checks"].items():
            print(f"{name}: {value}")
        for name in ("participant_count", "repeated_participant_count", "comparison_count_per_route",
                     "consecutive_comparison_count_per_route", "gapped_comparison_count_per_route",
                     "total_route_comparisons", "temporal_coverage_status", "overall_status"):
            print(f"{name}: {report[name]}")
        print("JSON report:", write_json_once(REPORT_JSON_PATH, report), REPORT_JSON_PATH)
        print("Markdown report:", write_text_once(REPORT_MD_PATH, render_markdown(report)), REPORT_MD_PATH)
        return 0
    except Exception as error:
        print(f"VALIDATION FAILED: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
