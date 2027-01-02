"""Automated synthetic fixture tests for Step 3.9; no trained model or DS11 data needed."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

import pytest

# In the user's repository, tests/explainability sits two levels below root.
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts/explainability"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import reference_longitudinal_explanations as lg
import validate_reference_longitudinal_explanations as val


def row(route, p, w, *, zero=False, quality=True):
    names = lg.MODALITIES
    masses = [0.0]*3 if zero else [float(w), 2., 3.]
    total = sum(masses)
    model, method, space = route
    groups = [{"modality": m, "signed_contribution": a, "absolute_attribution_mass": a,
               "observed_absolute_mass": a if m != "image" else 0.,
               "imputed_absolute_mass": a if m == "image" else 0.,
               "observed_feature_count": 0 if m == "image" else 4,
               "imputed_feature_count": 4 if m == "image" else 0, "feature_count": 4,
               "normalized_attribution_share": a/total if total else None}
              for m, a in zip(names, masses)]
    # Toy values in each route's output space; LIME has a distinct surrogate.
    baseline = 0.1
    for g in groups:
        for field in ("signed_contribution", "absolute_attribution_mass", "observed_absolute_mass", "imputed_absolute_mass"):
            g[field] *= .01
    total *= .01
    reconstructed = baseline+total
    model_output = reconstructed + (.02 if method == "lime" else 0)
    return {
        "model_id": model, "method": method, "output_space": space,
        "participant_id": f"DS11-P{p:04d}", "observation_id": f"DS11-P{p:04d}-W{w:02d}",
        "partition": "validation", "data_origin": "synthetic", "is_clinical_assessment": False,
        "share_defined": total > 0, "total_absolute_attribution_mass": total,
        "total_signed_contribution": total, "baseline_output": baseline,
        "modality_reconstructed_output": reconstructed, "source_reconstructed_output": reconstructed,
        "model_output": model_output, "model_probability": model_output,
        "source_quality_reference_passed": quality if method == "lime" else None,
        "source_record_digest": lg.digest([route,p,w]), "modality_records": groups,
        "dominant_modalities_by_absolute_share": [m for m,a in zip(names,masses) if total and a == max(masses)],
    }


def sign(document, field):
    document.pop(field, None)
    document[field] = lg.digest(document)
    return document


def source_fixture(tmp_path, *, singletons=False):
    pairs = ([(p, 1) for p in range(1,33)] if singletons else
             [(1,4),(1,1),(1,2),(2,5),(2,3)] + [(p, 1) for p in range(3,30)])
    experiments = []
    for route in sorted(lg.ROUTES):
        experiments.append({**dict(zip(("model_id","method","output_space"),route)),
                            "model_version": "1.0.0", "model_digest": "a"*64, "source_name": "fixture",
                            "observations": [row(route,p,w,quality=w != 4) for p,w in pairs]})
    source = {"interface_version": lg.SOURCE_VERSION, "dataset_id": "DS11",
              "registry_digest": "b"*64, "sample_digest": "c"*64,
              "boundaries": {"data_origin":"synthetic","is_clinical_assessment":False},
              "route_count": 12,"total_explanations":384,"total_modality_records":1152,
              "evaluation_count_per_route":32, "model_method_experiments": experiments}
    a, r = tmp_path/"aggregations.json", tmp_path/"aggregation_report.json"
    lg.write_json_once(a, sign(source, "artifact_digest"))
    report = {"overall_status":"PASS_WITH_LIMITATIONS","artifact_digest":source["artifact_digest"],
              "artifact_file_digest":lg.file_digest(a),"registry_digest":source["registry_digest"],
              "sample_digest":source["sample_digest"],"route_count":12,"total_explanations":384,
              "total_modality_records":1152}
    for key in ("signed_conservation","absolute_conservation","normalized_share_validation",
                "availability_provenance","source_reconstruction_preservation",
                "deterministic_aggregation_reproduction","source_preservation","artifact_preservation"):
        report[key] = "PASS"
    lg.write_json_once(r, sign(report,"report_digest"))
    return a,r


@pytest.fixture
def sources(tmp_path):
    return source_fixture(tmp_path)


@pytest.fixture
def artifact(sources):
    return lg.build_longitudinal_explanations(*sources)


def test_coverage_and_order(artifact):
    assert artifact["route_count"] == 12
    assert artifact["total_timeline_points"] == 384
    assert artifact["participant_count"] == 29
    assert artifact["repeated_participant_count"] == 2
    assert artifact["comparison_count_per_route"] == 3
    assert artifact["consecutive_comparison_count_per_route"] == 1
    assert artifact["gapped_comparison_count_per_route"] == 2
    assert artifact["total_route_comparisons"] == 36
    timeline = artifact["model_method_experiments"][0]["timelines"][0]
    assert [p["window_ordinal"] for p in timeline["points"]] == [1,2,4]
    assert [t["window_gap"] for t in timeline["transitions"]] == [1,2]
    assert timeline["transitions"][1]["unobserved_intermediate_window_count"] == 1


def test_singletons_are_retained(tmp_path):
    artifact = lg.build_longitudinal_explanations(*source_fixture(tmp_path, singletons=True))
    assert artifact["temporal_coverage_status"] == "NO_REPEATED_PARTICIPANTS"
    assert artifact["total_route_comparisons"] == 0
    assert artifact["participant_count"] == 32
    assert all(not t["transitions"] for r in artifact["model_method_experiments"] for t in r["timelines"])
    val.validate_temporal_invariants(artifact)


def test_deterministic_and_sources_preserved(sources):
    before = lg.source_snapshot(*sources)
    assert lg.build_longitudinal_explanations(*sources) == lg.build_longitudinal_explanations(*sources)
    assert lg.source_snapshot(*sources) == before


def test_validator_reconstructs_and_report(tmp_path,sources,artifact):
    path = tmp_path/"longitudinal.json"
    lg.write_json_once(path,artifact)
    report = val.assess_longitudinal_explanations(path,*sources)
    assert report["overall_status"] == "PASS_WITH_LIMITATIONS"
    assert set(report["checks"].values()) == {"PASS"}
    assert "Consecutive" in val.render_markdown(report)
    lg.verify_digest(report,"report_digest")


def test_tampered_artifact_rejected_even_if_resigned(tmp_path,sources,artifact):
    path=tmp_path/"longitudinal.json"
    artifact["model_method_experiments"][0]["timelines"][0]["transitions"][0]["window_gap"] = 4
    lg.write_json_once(path,sign(artifact,"artifact_digest"))
    with pytest.raises(lg.LongitudinalExplanationError):
        val.assess_longitudinal_explanations(path,*sources)


def test_source_file_linkage(sources):
    a,r=sources
    a.write_bytes(a.read_bytes()+b" ")
    with pytest.raises(lg.LongitudinalExplanationError,match="exact source"):
        lg.build_longitudinal_explanations(a,r)


@pytest.mark.parametrize("bad",["DS11-P0001-W00","DS11-P0001-W-1","other","DS11-P0001-W01x"])
def test_bad_ordinal(bad):
    with pytest.raises(lg.LongitudinalExplanationError):
        lg.window_identity(bad)


def test_participant_mismatch():
    route=sorted(lg.ROUTES)[0]
    r=row(route,1,1)
    r["participant_id"]="DS11-P0002"
    with pytest.raises(lg.LongitudinalExplanationError,match="Participant"):
        lg.make_point(r,route)


def test_cross_participant_rejected():
    route=sorted(lg.ROUTES)[0]
    a,b=(lg.make_point(row(route,p,p),route) for p in (1,2))
    with pytest.raises(lg.LongitudinalExplanationError,match="Cross-participant"):
        lg.compare_points(a,b)


def test_duplicate_ordinal():
    route=sorted(lg.ROUTES)[0]
    a=lg.make_point(row(route,1,1),route)
    with pytest.raises(lg.LongitudinalExplanationError,match="ordinal"):
        lg.compare_points(a,a)


def test_zero_mass_share_null():
    route=sorted(lg.ROUTES)[0]
    a=lg.make_point(row(route,1,1,zero=True),route)
    b=lg.make_point(row(route,1,2),route)
    t=lg.compare_points(a,b)
    assert t["share_redistribution"] is None
    assert t["dominant_modality_set_changed"] is None
    assert all(m["normalized_share_delta"] is None for m in t["modality_changes"].values())


def test_lime_quality_and_reconstruction():
    route=(lg.MODELS[0],"lime","probability")
    a=lg.make_point(row(route,1,1,quality=True),route)
    b=lg.make_point(row(route,1,2,quality=False),route)
    b["model_output"] += .03
    t=lg.compare_points(a,b)
    assert t["lime_both_endpoints_quality_passed"] is False
    assert t["model_minus_reconstruction_delta"] == pytest.approx(.03)
    assert t["delta_reconstruction_absolute_error"] <= lg.TOLERANCE


def test_baseline_delta_preserved():
    route=sorted(lg.ROUTES)[0]
    a,b=(lg.make_point(row(route,1,w),route) for w in (1,2))
    b["baseline_output"]+=.1
    b["reconstructed_output"]+=.1
    t=lg.compare_points(a,b)
    assert t["baseline_output_delta"] == pytest.approx(.1)
    assert t["delta_reconstruction_absolute_error"] <= lg.TOLERANCE


@pytest.mark.parametrize("field,value", [
    ("partition","test"), ("data_origin","observed"), ("is_clinical_assessment",True),
    ("model_probability",1.1), ("total_signed_contribution",100), ("share_defined",False),
])
def test_reject_invalid_source_point(field,value):
    route=sorted(lg.ROUTES)[0]
    r=row(route,1,1)
    r[field]=value
    with pytest.raises(lg.LongitudinalExplanationError):
        lg.make_point(r,route)


def test_no_overwrite(tmp_path):
    path=tmp_path/"output.json"
    assert lg.write_json_once(path,{"a":1})=="CREATED"
    assert lg.write_json_once(path,{"a":1})=="UNCHANGED"
    with pytest.raises(lg.LongitudinalExplanationError,match="Existing file differs"):
        lg.write_json_once(path,{"a":2})
    assert lg.read_json(path)=={"a":1}


def test_singleton_report_does_not_claim_temporal_validation(tmp_path):
    sources = source_fixture(tmp_path, singletons=True)
    artifact = lg.build_longitudinal_explanations(*sources)
    path = tmp_path/"longitudinal.json"
    lg.write_json_once(path, artifact)
    report = val.assess_longitudinal_explanations(path,*sources)
    assert report["checks"]["signed_delta_conservation"] == "NOT_EVALUATED"
    assert report["checks"]["share_redistribution"] == "NOT_EVALUATED"
    assert "No actual repeated-window comparison" in val.render_markdown(report)


def test_same_observations_across_routes(artifact):
    modified = deepcopy(artifact)
    timeline = modified["model_method_experiments"][1]["timelines"][0]
    timeline["points"][0]["observation_id"] = "DS11-P0001-W99"
    with pytest.raises(lg.LongitudinalExplanationError):
        val.validate_temporal_invariants(modified)
