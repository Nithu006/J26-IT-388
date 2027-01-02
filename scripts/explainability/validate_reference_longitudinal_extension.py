"""Independent numerics, exact aggregation/timeline rebuild and seeded route replay."""
from __future__ import annotations

import argparse
import math
import sys

import reference_longitudinal_extension as ext
import reference_longitudinal_explanations as lg
import reference_explanation_samples as es

OUTPUT_TOLERANCE=1e-6
REPLAY_TOLERANCE=1e-8


def assert_replay(saved,replayed):
    import numpy as np
    ext.require(saved["observation_id"]==replayed["observation_id"] and
                saved["method"]==replayed["method"] and saved["output_space"]==replayed["output_space"],
                "Explanation replay identity mismatch.")
    for key in ("baseline_output","model_output","model_probability","reconstructed_output","attribution_sum"):
        ext.require(math.isclose(saved[key],replayed[key],rel_tol=0,abs_tol=REPLAY_TOLERANCE),
                    f"Explanation replay mismatch: {key}.")
    a=[f["attribution_value"] for f in saved["feature_attributions"]]
    b=[f["attribution_value"] for f in replayed["feature_attributions"]]
    ext.require(np.allclose(a,b,rtol=0,atol=REPLAY_TOLERANCE),"Feature attribution replay mismatch.")
    for key in ("seed","integration_intervals","quality_reference_passed"):
        if key in saved:
            ext.require(saved[key]==replayed[key],f"Replay metadata mismatch: {key}.")
    return max(abs(x-y) for x,y in zip(a,b,strict=True))


def assess_extension(acknowledge_shared_source_scan=False):
    import numpy as np
    from reference_explanation_model import ReferenceExplanationContext
    before=ext.source_snapshot()
    cohort_hash=lg.file_digest(ext.COHORT_PATH)
    artifact_hash=lg.file_digest(ext.ARTIFACT_PATH)
    cohort=ext.read_verified_cohort(acknowledge_shared_source_scan)
    artifact=lg.read_json(ext.ARTIFACT_PATH)
    lg.verify_digest(artifact,"artifact_digest")
    ext.require(artifact["interface_version"]==ext.INTERFACE_VERSION and artifact["dataset_id"]=="DS11"
                and artifact["partition"]=="validation" and artifact["data_origin"]=="synthetic"
                and artifact["is_clinical_assessment"] is False,"Unexpected extension identity.")
    ext.require(artifact["cohort_digest"]==cohort["cohort_digest"] and
                artifact["cohort_file_digest"]==cohort_hash and
                artifact["source_file_digests"]==before,"Frozen source linkage mismatch.")
    context=ReferenceExplanationContext()
    ext.verify_original(context)
    ext.require(artifact["registry_digest"]==context.registry_digest and
                artifact["original_sample_digest"]==context.sample_digest,
                "Frozen model access identity mismatch.")
    models,runtime=ext.create_models(context)
    ext.require(runtime==artifact["runtime_versions"],"Runtime mismatch.")
    rows=cohort["evaluation"]
    coverage=ext.verify_coverage(rows)
    for key,value in coverage.items():
        ext.require(artifact[key]==value,f"Coverage mismatch: {key}.")
    counts={"route_count":len(ext.ROUTES),"total_explanations":len(ext.ROUTES)*ext.OBSERVATIONS,
            "total_feature_attributions":len(ext.ROUTES)*ext.OBSERVATIONS*12,
            "total_modality_records":len(ext.ROUTES)*ext.OBSERVATIONS*3,
            "total_route_comparisons":len(ext.ROUTES)*ext.PAIRS}
    for key,value in counts.items():
        ext.require(artifact[key]==value,f"Count mismatch: {key}.")
    ext.require(artifact["temporal_coverage_status"]=="CONSECUTIVE_SUPPLEMENTARY_COHORT",
                "Unexpected coverage status.")
    for key in ("model_training_performed","preprocessing_refitted","target_label_file_opened",
                "test_feature_records_decoded","test_predictive_evaluation","missing_windows_interpolated",
                "calendar_timestamps_inferred","canonical_explanation_integration","is_clinical_assessment"):
        ext.require(artifact["boundaries"][key] is False,f"Unsupported research boundary: {key}.")
    ext.require(artifact["boundaries"]["new_trained_model_execution"] is True and
                artifact["boundaries"]["new_feature_explanation_generation"] is True,
                "Actual execution provenance missing.")
    seen=set()
    common=None
    summaries=[]
    replay_errors=[]
    max_model_error=0.0
    for experiment in artifact["model_method_experiments"]:
        route=lg.route_key(experiment)
        ext.require(route in ext.ROUTES and route not in seen,"Duplicate or unknown route.")
        seen.add(route)
        model=models[route[0]]
        records=experiment["feature_explanations"]
        # Rebuild EVERY modality record, trajectory and transition from stored feature vectors.
        rebuilt,identities=ext.assemble_route(route,model.describe(),rows,records)
        ext.require(rebuilt==experiment,"Exact modality/temporal reconstruction mismatch.")
        ext.require(common is None or common==identities,"Cross-route identity mismatch.")
        common=identities
        for timeline in experiment["timelines"]:
            ext.require(len(timeline["points"])==4 and len(timeline["transitions"])==3 and
                        all(t["window_gap"]==1 and t["consecutive_windows"] is True
                            for t in timeline["transitions"]),"Incomplete consecutive trajectory.")
        B,X=ext.route_inputs(context,model,rows)
        outputs=model.predict_output(X,route[2])
        probabilities=model.predict_positive(X)
        actual_outputs=np.asarray([r["model_output"] for r in records])
        actual_probabilities=np.asarray([r["model_probability"] for r in records])
        delta=max(float(np.max(np.abs(actual_outputs-outputs))),
                  float(np.max(np.abs(actual_probabilities-probabilities))))
        ext.require(delta<=OUTPUT_TOLERANCE,"Stored model output does not match verified inference.")
        max_model_error=max(max_model_error,delta)
        # 1 deterministic observation per route, not a claim of full algorithm replay.
        first=ext.calculate_route(context,model,route,rows[:1])[0]
        replay_errors.append(assert_replay(records[0],first))
        summaries.append({**dict(zip(("model_id","method","output_space"),route)),
                          **experiment["summary"]})
        print("PASS:",route,flush=True)
    ext.require(seen==set(ext.ROUTES),"Missing explanation routes.")
    context.assert_sources_preserved()
    ext.require(before==ext.source_snapshot() and cohort_hash==lg.file_digest(ext.COHORT_PATH) and
                artifact_hash==lg.file_digest(ext.ARTIFACT_PATH),"Source or result changed during validation.")
    report={"interface_version":ext.INTERFACE_VERSION,"overall_status":"PASS_WITH_LIMITATIONS",
            "temporal_coverage_status":artifact["temporal_coverage_status"],
            "registry_digest":context.registry_digest,"original_sample_digest":context.sample_digest,
            "cohort_digest":cohort["cohort_digest"],"cohort_file_digest":cohort_hash,
            "artifact_digest":artifact["artifact_digest"],"artifact_file_digest":artifact_hash,
            "original_evaluation_participant_overlap_count":cohort["original_evaluation_participant_overlap_count"],
            "original_evaluation_observation_overlap_count":cohort["original_evaluation_observation_overlap_count"],
            **coverage,**counts,"route_summaries":summaries,
            "new_model_output_reproduction_count":counts["total_explanations"],
            "seeded_explanation_replay_count":len(replay_errors),
            "maximum_model_output_reproduction_error":max_model_error,
            "maximum_replayed_attribution_error":max(replay_errors),
            "checks":{k:"PASS" for k in ("cohort_integrity","source_linkage","deterministic_cohort_reconstruction",
                      "consecutive_coverage","participant_isolation","route_alignment","feature_provenance",
                      "method_numeric_validation","model_output_reproduction","modality_timeline_reconstruction",
                      "seeded_replay_one_observation_per_route","source_and_artifact_preservation")},
            "boundaries":artifact["boundaries"],
            "limitations":["Eight synthetic participants and four ordered windows each; exploratory experiment only.",
                           "The supplementary cohort may overlap the original validation sample; not independent evidence.",
                           "Window ordinals are not verified calendar times.",
                           "288 records correspond to the same 24 temporal pairs evaluated across twelve routes.",
                           "Different explanation methods/output spaces are not pooled.",
                           "LIME quality failures remain retained and separately reported.",
                           "All stored records received numerical and model-output checks, but only one observation per route was algorithmically replayed.",
                           "No model fitting, held-out test predictive evaluation, actual upstream integration, causal or clinical validation."]}
    report["report_digest"]=es.digest(report)
    return report


def render_markdown(report):
    lines=["# C4 Supplementary Longitudinal Explanation Experiment","",
           f"- Status: {report['overall_status']}",f"- Coverage: {report['temporal_coverage_status']}"]
    for key in ("participant_count","observation_count","consecutive_comparison_count_per_route",
                "gapped_comparison_count_per_route","route_count","total_explanations","total_feature_attributions",
                "total_modality_records","total_route_comparisons","original_evaluation_participant_overlap_count",
                "original_evaluation_observation_overlap_count","seeded_explanation_replay_count",
                "maximum_model_output_reproduction_error","maximum_replayed_attribution_error"):
        lines.append(f"- {key.replace('_',' ').capitalize()}: {report[key]}")
    lines.extend(["","## Per-route consecutive-window results","",
                  "Redistribution is half the sum of absolute modality-share changes.",
                  "LIME both-endpoint passes refer to both local fidelity references.","",
                  "| Model | Method | Output space | Pairs | Mean redistribution | Dominance changes | LIME both-endpoint passes |",
                  "|---|---|---|---:|---:|---:|---:|"])
    for r in report["route_summaries"]:
        c=r["consecutive_comparisons"]
        mean=c["mean_share_redistribution"]
        value="N/A" if mean is None else f"{mean:.6f}"
        lime=r["lime_both_endpoints_passed_comparisons"]["comparison_count"] if r["method"]=="lime" else "N/A"
        lines.append(f"| {r['model_id']} | {r['method']} | {r['output_space']} | {c['comparison_count']} | "
                     f"{value} | {c['dominant_modality_set_change_count']} | {lime} |")
    lines.extend(["","## Checks",""])
    lines.extend(f"- {k}: {v}" for k,v in report["checks"].items())
    lines.extend(["","## Limitations",""])
    lines.extend(f"- {x}" for x in report["limitations"])
    return "\n".join(lines)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acknowledge-shared-source-scan",action="store_true")
    args=parser.parse_args()
    try:
        report=assess_extension(args.acknowledge_shared_source_scan)
        for key in ("overall_status","temporal_coverage_status","participant_count","observation_count",
                    "consecutive_comparison_count_per_route","gapped_comparison_count_per_route",
                    "total_route_comparisons","seeded_explanation_replay_count"):
            print(f"{key}: {report[key]}")
        print("JSON:",lg.write_json_once(ext.REPORT_JSON,report),ext.REPORT_JSON)
        print("Markdown:",lg.write_text_once(ext.REPORT_MD,render_markdown(report)),ext.REPORT_MD)
        return 0
    except Exception as error:
        print(f"VALIDATION FAILED: {type(error).__name__}: {error}",file=sys.stderr)
        return 1


if __name__=="__main__":
    sys.exit(main())
