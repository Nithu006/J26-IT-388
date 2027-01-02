"""Step 3.9A — supplementary synthetic longitudinal cohort and explanation artifact."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
import sys

import reference_explanation_samples as es
import reference_longitudinal_explanations as lg
import reference_modality_aggregation as agg

ROOT_DIR = es.ROOT_DIR
OUTPUT_DIR = ROOT_DIR / "artifacts/explainability/reference_longitudinal_extension/v1.0.0"
COHORT_PATH = OUTPUT_DIR / "cohort.json"
ARTIFACT_PATH = OUTPUT_DIR / "longitudinal_extension.json"
COHORT_VERSION = "reference-longitudinal-cohort-v1.0.0"
INTERFACE_VERSION = "reference-longitudinal-extension-v1.0.0"
PARTICIPANTS = 8
WINDOWS = 4
OBSERVATIONS = PARTICIPANTS * WINDOWS
PAIRS = PARTICIPANTS * (WINDOWS - 1)
SEED = 42
ROUTES = tuple(route for routes in agg.ROUTES.values() for route in routes)
ORIGINAL_SAMPLE_DIGEST = "c2c1df4da957cddc03cd0aca19e302e0006c7b995ef56f336c26848e097ed5ef"
ORIGINAL_LONG_REPORT = ROOT_DIR / "reports/explainability/reference_longitudinal_explanations_report.json"
ORIGINAL_MODEL_REPORT = ROOT_DIR / "reports/explainability/reference_explanation_model_report.json"
SOURCE_NAME = "reference_longitudinal_extension"
REPORT_JSON = ROOT_DIR / "reports/explainability/reference_longitudinal_extension_report.json"
REPORT_MD = ROOT_DIR / "reports/explainability/reference_longitudinal_extension_report.md"


class ExtensionError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ExtensionError(message)


def select_cohort(observations, participant_count=PARTICIPANTS, window_count=WINDOWS):
    """Use ONLY eligibility, partition and identity; no values, labels or predictions."""
    grouped = defaultdict(dict)
    tokens, participant_tokens, seen = {}, {}, set()
    for row in observations:
        if row["partition"] != "validation" or row["supervised_eligible"] is not True:
            continue
        require(row["data_origin"] == "synthetic" and row["is_clinical_assessment"] is False,
                "Only synthetic eligible validation assignments are supported.")
        obs, p = row["observation_id"], row["participant_id"]
        token, ordinal = lg.window_identity(obs)
        require(isinstance(p, str) and bool(p), "Invalid participant.")
        if p.startswith("DS11-P") or (p.startswith("P") and p[1:].isdigit()):
            require(p.removeprefix("DS11-") == token, "Participant token mismatch.")
        require(tokens.setdefault(token,p)==p and participant_tokens.setdefault(p,token)==token,
                "Ambiguous participant mapping.")
        require(obs not in seen and ordinal not in grouped[p], "Duplicate observation or window.")
        seen.add(obs)
        grouped[p][ordinal] = row
    starts = {}
    for p, windows in grouped.items():
        for start in sorted(windows):
            if all(w in windows for w in range(start,start+window_count)):
                starts[p] = start
                break
    require(len(starts) >= participant_count,
            f"Only {len(starts)} participants have {window_count} consecutive eligible windows; "
            f"need {participant_count}. Do not substitute windows or change the protocol silently.")
    chosen = sorted(starts, key=lambda p: es.rank_key(
        "longitudinal_participant_v1", SEED, "validation", p))[:participant_count]
    selection = [grouped[p][w] for p in chosen for w in range(starts[p],starts[p]+window_count)]
    return deepcopy(selection), len(starts), len(grouped), len(seen)


def verify_coverage(rows):
    require(len(rows) == OBSERVATIONS, "Unexpected supplementary observation count.")
    grouped, ids = defaultdict(list), set()
    tokens, participant_tokens = {}, {}
    for row in rows:
        require(row["partition"] == "validation", "Non-validation observation.")
        obs, p = row["observation_id"], row["participant_id"]
        token, ordinal = lg.window_identity(obs)
        require(obs not in ids, "Duplicate observation.")
        require(tokens.setdefault(token,p)==p and participant_tokens.setdefault(p,token)==token,
                "Ambiguous participant mapping.")
        if p.startswith("DS11-P") or (p.startswith("P") and p[1:].isdigit()):
            require(p.removeprefix("DS11-") == token, "Participant token mismatch.")
        ids.add(obs)
        grouped[p].append(ordinal)
    require(len(grouped) == PARTICIPANTS, "Unexpected participant count.")
    for windows in grouped.values():
        require(len(windows)==WINDOWS and sorted(windows)==list(range(min(windows),min(windows)+WINDOWS)),
                "A participant lacks exactly four consecutive windows.")
    return {"participant_count": PARTICIPANTS, "observation_count": OBSERVATIONS,
            "consecutive_comparison_count_per_route": PAIRS, "gapped_comparison_count_per_route": 0}


def prior_paths():
    from reference_explanation_model import SAMPLE_REPORT_PATH
    from reference_model_agnostic import PROTOCOL_PATH, LOCK_PATHS
    paths = [es.SAMPLE_PATH, SAMPLE_REPORT_PATH, ORIGINAL_MODEL_REPORT,
             lg.SOURCE_PATH, lg.SOURCE_REPORT_PATH, lg.ARTIFACT_PATH, ORIGINAL_LONG_REPORT,
             PROTOCOL_PATH, *LOCK_PATHS,
             es.SPLIT_DIR/"split_manifest.json", es.SPLIT_DIR/"participant_assignments.jsonl",
             es.SPLIT_DIR/"observation_assignments.jsonl", es.BENCHMARK_DIR/"feature_records.jsonl"]
    for source in agg.SOURCES.values():
        paths.extend((source["artifact"],source["report"]))
    # Bind any change to the reused implementation to a new experiment revision.
    for name in ("reference_explanation_samples", "reference_explanation_model",
                 "reference_linear_attributions", "reference_tree_shap",
                 "reference_integrated_gradients", "reference_model_agnostic",
                 "reference_modality_aggregation", "reference_longitudinal_explanations",
                 "reference_longitudinal_extension"):
        paths.append(ROOT_DIR/"scripts/explainability"/(name+".py"))
    return tuple(dict.fromkeys(paths))


def source_snapshot():
    return {p.relative_to(ROOT_DIR).as_posix(): es.file_digest(p) for p in prior_paths()}


def verify_original(context):
    require(context.sample_digest == ORIGINAL_SAMPLE_DIGEST, "Unexpected original frozen sample.")
    original = lg.read_json(lg.ARTIFACT_PATH)
    report = lg.read_json(ORIGINAL_LONG_REPORT)
    lg.verify_digest(original,"artifact_digest")
    lg.verify_digest(report,"report_digest")
    require(report["artifact_digest"] == original["artifact_digest"] and
            report["artifact_file_digest"] == lg.file_digest(lg.ARTIFACT_PATH) and
            report["overall_status"] == "PASS_WITH_LIMITATIONS", "Original Step 3.9 linkage failed.")
    require(original["registry_digest"] == context.registry_digest == report["registry_digest"] and
            original["sample_digest"] == context.sample_digest == report["sample_digest"],
            "Original Step 3.9 identity mismatch.")
    aggregation=lg.read_json(lg.SOURCE_PATH)
    aggregation_report=lg.read_json(lg.SOURCE_REPORT_PATH)
    snapshot=lg.source_snapshot(lg.SOURCE_PATH,lg.SOURCE_REPORT_PATH)
    lg.verify_source(aggregation,aggregation_report,snapshot)
    require(original["source"]["artifact_digest"]==aggregation["artifact_digest"] and
            original["source"]["report_digest"]==aggregation_report["report_digest"] and
            all(original["source"][k]==v for k,v in snapshot.items()),
            "Original longitudinal source linkage failed.")
    require(original["temporal_coverage_status"] == report["temporal_coverage_status"] ==
            "NO_REPEATED_PARTICIPANTS" and original["total_route_comparisons"] ==
            report["total_route_comparisons"] == 0, "Unexpected original longitudinal coverage.")
    return original, report


def build_cohort(acknowledge_shared_source_scan=False):
    require(acknowledge_shared_source_scan is True,
            "Use --acknowledge-shared-source-scan to verify shared DS11 bytes; only selected synthetic feature rows are decoded.")
    from reference_explanation_model import ReferenceExplanationContext
    from model_registry import verify_registry
    from reference_split import stable_digest

    before = source_snapshot()
    context = ReferenceExplanationContext()
    original, report = verify_original(context)
    samples = es.read_json(es.SAMPLE_PATH)
    registry = verify_registry(es.REGISTRY_DIR, expected_registry_digest=es.REGISTRY_DIGEST)

    def registered_json(relative):
        return json.loads(es.read_verified_bytes(es.REGISTRY_DIR/relative,
                            registry["files"][relative]["sha256"]).decode("utf-8-sig"))

    parameters = registered_json("preprocessing/preprocessing_parameters.json")
    prep_manifest = registered_json("preprocessing/preprocessing_manifest.json")
    definitions = es.validate_frozen_preprocessing(registered_json("preprocessing/feature_config.json"),parameters)
    parameter_body = dict(parameters)
    parameter_digest = parameter_body.pop("parameters_digest")
    require(stable_digest(parameter_body)==parameter_digest==context.preprocessing_digest==
            registry["preprocessing_parameters_digest"]==prep_manifest["parameters_digest"],
            "Registered preprocessing identity mismatch.")
    prep_body = dict(prep_manifest)
    require(stable_digest({k:v for k,v in prep_body.items() if k!="manifest_digest"})==
            prep_manifest["manifest_digest"] and prep_manifest["fit_partition"]=="train" and
            prep_manifest["preprocessing_fitted"] is True, "Invalid frozen preprocessor manifest.")

    underlying = prep_manifest["source_digests"]["partitions"]
    sample_sources = samples["source_file_digests"]
    split_path = es.SPLIT_DIR/"split_manifest.json"
    require(underlying[split_path.name]==sample_sources[split_path.name], "Original split binding mismatch.")
    split = json.loads(es.read_verified_bytes(split_path,underlying[split_path.name]).decode("utf-8-sig"))
    require(stable_digest({k:v for k,v in split.items() if k!="manifest_digest"})==
            split["manifest_digest"]==samples["split_manifest_digest"], "Split manifest mismatch.")
    require(split["dataset_id"]=="DS11" and split["dataset_version"]==split["split_version"]=="1.0.0"
            and split["split_unit"]=="participant" and split["data_origin"]=="synthetic"
            and split["is_clinical_assessment"] is False, "Invalid synthetic split identity.")

    def assignment_rows(name):
        expected = split["assignment_file_digests"][name]
        require(expected==underlying[name]==sample_sources[name], "Assignment source identity mismatch.")
        return es.read_jsonl_bytes(es.read_verified_bytes(es.SPLIT_DIR/name,expected))

    participants, observations = es.validate_assignments(
        assignment_rows("participant_assignments.jsonl"), assignment_rows("observation_assignments.jsonl"))
    require(len(observations)==3600 and dict(Counter(x["partition"] for x in participants.values()))==
            es.EXPECTED_PARTICIPANT_COUNTS, "Split inventory changed.")
    selected, feasible, eligible_p, eligible_n = select_cohort(observations.values())
    require(eligible_n==es.EXPECTED_ELIGIBLE_COUNTS["validation"], "Validation eligibility changed.")
    verify_coverage(selected)

    feature_path = es.BENCHMARK_DIR/"feature_records.jsonl"
    feature_digest = split["benchmark_file_digests"][feature_path.name]
    require(feature_digest==sample_sources[feature_path.name], "Feature source digest mismatch.")
    selected_features = es.load_selected_features(feature_path,feature_digest,selected,set(observations))
    rows = [es.prepare_sample(a,selected_features[a["observation_id"]],definitions,parameters) for a in selected]
    coverage = verify_coverage(rows)
    background = context.rows("background")
    require(len(background)==64 and all(r["partition"]=="train" for r in background), "Invalid original background.")
    require(not ({r["participant_id"] for r in rows}&{r["participant_id"] for r in background}) and
            not ({r["observation_id"] for r in rows}&{r["observation_id"] for r in background}),
            "Training background overlap.")
    original_rows = context.rows("evaluation")
    context.assert_sources_preserved()
    require(before==source_snapshot(),"Original sources changed during cohort generation.")
    cohort = {
        "interface_version": COHORT_VERSION, "dataset_id":"DS11","partition":"validation",
        "data_origin":"synthetic","is_clinical_assessment":False,"execution_mode":"standalone",
        "registry_digest":context.registry_digest, "original_sample_digest":context.sample_digest,
        "preprocessing_parameters_digest":context.preprocessing_digest,
        "original_longitudinal_artifact_digest":original["artifact_digest"],
        "original_longitudinal_report_digest":report["report_digest"],
        "source_file_digests":before, "feature_names":list(context.feature_names),
        "background_observation_ids":[r["observation_id"] for r in background],
        "background_rows_digest":es.digest(background),
        "protocol_amendment":{
            "amendment_id":"reference-longitudinal-cohort-amendment-v1.0.0",
            "reason":"Original frozen evaluation sample contained no repeated participants.",
            "selection_domain":"longitudinal_participant_v1","selection_seed":SEED,
            "participant_count":PARTICIPANTS,"consecutive_windows_per_participant":WINDOWS,
            "window_selection":"earliest eligible consecutive run for SHA256-ranked participants",
            "selection_uses_attribution_or_prediction_values":False,
            "original_protocol_changed":False,
        },
        "eligible_validation_observation_count":eligible_n,
        "eligible_validation_participant_count":eligible_p,
        "feasible_participant_count":feasible, **coverage,
        "original_evaluation_participant_overlap_count":len(
            {r["participant_id"] for r in rows}&{r["participant_id"] for r in original_rows}),
        "original_evaluation_observation_overlap_count":len(
            {r["observation_id"] for r in rows}&{r["observation_id"] for r in original_rows}),
        "evaluation":rows,
        "boundaries":{"source_feature_file_shared_bytes_scanned":True,
                      "test_assignment_metadata_read":True,"test_feature_records_decoded":False,
                      "target_label_file_opened":False,"label_values_used_for_selection":False,
                      "preprocessing_refitted":False,"model_training_performed":False,
                      "new_trained_model_execution":False,"test_predictive_evaluation":False,
                      "calendar_timestamps_inferred":False,"is_clinical_assessment":False},
    }
    cohort["cohort_digest"]=es.digest(cohort)
    return cohort


def read_verified_cohort(acknowledge_shared_source_scan=False):
    saved = lg.read_json(COHORT_PATH)
    lg.verify_digest(saved,"cohort_digest")
    require(saved==build_cohort(acknowledge_shared_source_scan),
            "Frozen supplementary cohort differs from deterministic source reconstruction.")
    return saved


def create_models(context):
    import reference_linear_attributions as linear
    import reference_tree_shap as tree
    import reference_integrated_gradients as ig
    import reference_model_agnostic as ma
    runtime = ma.verify_runtime()
    tree.verify_xai_runtime()
    model_report = lg.read_json(ORIGINAL_MODEL_REPORT)
    models = {m:context.model(m) for m in agg.MODEL_IDS}
    for m, model in models.items():
        ma.verify_model_report(context,model)
        if m==linear.MODEL_ID:
            linear.validate_model_report(model_report,context,model)
        elif m in tree.MODEL_IDS:
            tree.verify_model_interface_report(model_report,context,model)
        elif m==ig.MODEL_ID:
            ig.verify_model_report(context,model.describe())
    return models,runtime


def route_inputs(context,model,rows):
    import numpy as np
    model_id = model.describe()["model_id"]
    profile = model.describe()["preprocessing_profile"]
    B = context.matrix(model_id,"background")
    X = np.asarray([r["transformed_values"][profile] for r in rows],dtype=np.float64)
    require(B.shape==(64,12) and X.shape==(len(rows),12) and np.isfinite(X).all(),
            "Invalid supplementary numerical input dimensions.")
    return B,X


def feature_records(row,names,x,values):
    records=[]
    require(len(names)==len(x)==len(values)==12,"Feature vector length mismatch.")
    for i,(name,xi,value) in enumerate(zip(names,x,values,strict=True)):
        available=bool(row["availability_mask"][i])
        require(available==(row["raw_values"][i] is not None) and
                available==(name not in row["imputed_feature_names"]),"Availability mismatch.")
        v=float(value)
        require(math.isfinite(v),"Nonfinite contribution.")
        records.append({"feature_index":i,"feature_name":name,"raw_value":row["raw_values"][i],
                        "preprocessed_value":float(xi),"attribution_value":v,
                        "absolute_attribution_value":abs(v),"direction":agg.direction(v),
                        "source_value_available":available,"is_imputed":not available,
                        "input_provenance":"observed_synthetic_value" if available else "training_median_imputed",
                        "real_world_evidence":False})
    return records


def additive_record(route,row,names,x,values,baseline,output,probability,extra=None):
    model_id,method,space=route
    features=feature_records(row,names,x,values)
    total=math.fsum(f["attribution_value"] for f in features)
    reconstructed=float(baseline)+total
    residual=float(output)-reconstructed
    record={"model_id":model_id,"method":method,"output_space":space,
            "observation_id":row["observation_id"],"participant_id":row["participant_id"],
            "partition":"validation","baseline_output":float(baseline),
            "model_output":float(output),"model_probability":float(probability),
            "attribution_sum":total,"reconstructed_output":reconstructed,
            "additivity_residual":residual,"additivity_absolute_error":abs(residual),
            "additivity_passed":True,"feature_attributions":features,
            "data_origin":"synthetic","is_clinical_assessment":False}
    if extra:
        record.update(extra)
    agg.check_source_record(record,*route,row,x)
    return record


def calculate_route(context,model,route,rows):
    """Use the existing numerical routines, not original sample-specific builders."""
    import numpy as np
    from scipy.special import expit
    import reference_linear_attributions as linear
    import reference_tree_shap as tree
    import reference_integrated_gradients as ig
    import reference_model_agnostic as ma

    model_id,method,space=route
    require(model.describe()["model_id"]==model_id and route in ROUTES,"Route/model mismatch.")
    B,X=route_inputs(context,model,rows)
    B0,X0=B.copy(),X.copy()
    names=list(context.feature_names)
    records=[]
    if method=="exact_linear_attribution":
        weights,intercept=model.linear_parameters()
        calc=linear.calculate_exact_attributions(B,X,weights,intercept)
        output=model.predict_output(X,space)
        probabilities=model.predict_positive(X)
        baseline=calc["baseline_output"]
        linear.assert_close(calc["outputs"],output,"Linear output mismatch.")
        linear.assert_close(expit(output),probabilities,"Linear probability link mismatch.")
        linear.assert_close(baseline,float(model.predict_output(B,space).mean()),"Linear background mismatch.")
        for i,row in enumerate(rows):
            records.append(additive_record(route,row,names,X[i],calc["contributions"][i],
                                           baseline,output[i],probabilities[i]))
    elif method=="tree_shap":
        calc=tree.calculate_tree_shap(model,B,X)
        for i,row in enumerate(rows):
            records.append(additive_record(route,row,names,X[i],calc["contributions"][i],
                           calc["baseline_output"],calc["actual_output"][i],calc["actual_probabilities"][i]))
    elif method=="integrated_gradients":
        baseline=np.mean(B,axis=0,dtype=np.float64)
        for row,x in zip(rows,X,strict=True):
            try:
                result=ig.integrate_probability_path(x,baseline,model.predict_positive,model.probability_gradient)
            except ig.IntegratedGradientsError as error:
                raise ExtensionError(f"Frozen cohort {row['observation_id']}: {error}. "
                    "Retain cohort; do not alter tolerance, cap or participants silently.") from error
            extra={k:result[k] for k in ("output_difference","completeness_residual",
                   "completeness_absolute_error","completeness_passed","integration_intervals",
                   "gradient_evaluation_points","total_gradient_evaluation_points","integration_history")}
            records.append(additive_record(route,row,names,x,result["attribution_values"],result["baseline_output"],
                           result["model_output"],result["model_output"],extra))
    else:
        predict=ma.probability_callback(model.predict_positive)
        for row,x in zip(rows,X,strict=True):
            record=ma.explain_record(method,predict,B,x,row,names,seed=SEED)
            record["model_id"]=model_id
            agg.check_source_record(record,*route,row,x)
            records.append(record)
    require(np.array_equal(B,B0) and np.array_equal(X,X0),"Numerical inputs were modified.")
    return records


def validate_method_metadata(record,route):
    # Preserve original numerical budgets and quality flags.
    method=route[1]
    if method=="integrated_gradients":
        import reference_integrated_gradients as ig
        intervals=record["integration_intervals"]
        history=record["integration_history"]
        schedule=list(ig.INTEGRATION_SCHEDULE)
        require(intervals in schedule and [h["integration_intervals"] for h in history]==
                schedule[:schedule.index(intervals)+1],"IG schedule mismatch.")
        require(record["completeness_passed"] is True and
                abs(record["completeness_absolute_error"]-record["additivity_absolute_error"])<=1e-9 and
                history[-1]["completeness_absolute_error"]<=ig.COMPLETENESS_TOLERANCE and
                all(h["completeness_absolute_error"]>ig.COMPLETENESS_TOLERANCE for h in history[:-1]),
                "IG numerical completeness metadata mismatch.")
    elif method=="kernel_shap":
        import reference_model_agnostic as ma
        require(record["seed"]==SEED and record["coalition_sampling_budget"]==ma.KERNEL_NSAMPLES,
                "Kernel SHAP parameters changed.")
    elif method=="lime":
        import reference_model_agnostic as ma
        require(record["seed"]==SEED and record["neighborhood_sample_count"]==ma.LIME_NSAMPLES,
                "LIME parameters changed.")
        r2=record["local_r2"]>=ma.LIME_R2_REFERENCE
        error=record["local_prediction_absolute_error"]<=ma.LIME_ERROR_REFERENCE
        require(record["r2_reference_passed"] is r2 and record["prediction_error_reference_passed"] is error
                and record["quality_reference_passed"] is (r2 and error),"LIME quality metadata mismatch.")
        require(all(abs(f["local_coefficient"]*f["standardized_value"]-f["attribution_value"])<=1e-9
                    for f in record["feature_attributions"]),"LIME coefficient decomposition mismatch.")


def assemble_route(route,description,rows,records):
    require(len(records)==len(rows)==OBSERVATIONS,"Incomplete explanation route.")
    require(description["model_id"]==route[0] and description["data_origin"]=="synthetic" and
            description["clinical_assessment"] is False,"Invalid model descriptor.")
    profile=description["preprocessing_profile"]
    observations=[]
    for row,record in zip(rows,records,strict=True):
        validate_method_metadata(record,route)
        observations.append(agg.aggregate_record(record,route,SOURCE_NAME,row,row["transformed_values"][profile]))
    model_id,method,space=route
    experiment={"model_id":model_id,"method":method,"output_space":space,
                "model_version":description["model_version"],"model_digest":description["model_digest"],
                "source_name":SOURCE_NAME,"observations":observations}
    timeline,identities=lg.build_route(experiment)
    summary=timeline["summary"]
    require(summary["participant_count"]==PARTICIPANTS and summary["repeated_participant_count"]==PARTICIPANTS
            and summary["consecutive_comparisons"]["comparison_count"]==PAIRS and
            summary["gapped_comparisons"]["comparison_count"]==0,"Unexpected longitudinal coverage.")
    return {**timeline,"model_access_descriptor":description,"feature_explanations":records,
            "modality_observations":observations,"modality_summary":agg.summarize_route(observations)},identities


def build_artifact(cohort):
    from reference_explanation_model import ReferenceExplanationContext
    before=source_snapshot()
    cohort_file_digest=lg.file_digest(COHORT_PATH)
    require(before==cohort["source_file_digests"],"Cohort sources changed.")
    context=ReferenceExplanationContext()
    verify_original(context)
    models,runtime=create_models(context)
    rows=cohort["evaluation"]
    verify_coverage(rows)
    # Fail early on the original, unchanged IG numerical gate before costly black-box routes.
    ig_route=next(r for r in ROUTES if r[1]=="integrated_gradients")
    print("Executing",ig_route,flush=True)
    ig_records=calculate_route(context,models[ig_route[0]],ig_route,rows)
    experiments=[]
    common=None
    for route in ROUTES:
        print("Executing",route,flush=True)
        model=models[route[0]]
        records=ig_records if route==ig_route else calculate_route(context,model,route,rows)
        experiment,identities=assemble_route(route,model.describe(),rows,records)
        require(common is None or common==identities,"Cross-route sample alignment mismatch.")
        common=identities
        experiments.append(experiment)
    context.assert_sources_preserved()
    require(before==source_snapshot() and cohort_file_digest==lg.file_digest(COHORT_PATH),
            "Original source or cohort preservation failed.")
    artifact={"interface_version":INTERFACE_VERSION,"dataset_id":"DS11","partition":"validation",
              "data_origin":"synthetic","is_clinical_assessment":False,
              "registry_digest":context.registry_digest,"original_sample_digest":context.sample_digest,
              "cohort_digest":cohort["cohort_digest"],"cohort_file_digest":cohort_file_digest,
              "source_file_digests":before,"runtime_versions":runtime,
              "temporal_coverage_status":"CONSECUTIVE_SUPPLEMENTARY_COHORT",
              "route_count":len(ROUTES),**verify_coverage(rows),
              "total_explanations":len(ROUTES)*OBSERVATIONS,
              "total_feature_attributions":len(ROUTES)*OBSERVATIONS*12,
              "total_modality_records":len(ROUTES)*OBSERVATIONS*3,
              "total_route_comparisons":len(ROUTES)*PAIRS,
              "model_method_experiments":experiments,
              "boundaries":{"data_origin":"synthetic","execution_mode":"standalone",
                            "new_trained_model_execution":True,"new_feature_explanation_generation":True,
                            "model_training_performed":False,"preprocessing_refitted":False,
                            "target_label_file_opened":False,"test_feature_records_decoded":False,
                            "test_predictive_evaluation":False,"missing_windows_interpolated":False,
                            "calendar_timestamps_inferred":False,"canonical_explanation_integration":False,
                            "is_clinical_assessment":False}}
    artifact["artifact_digest"]=es.digest(artifact)
    return artifact


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--check",action="store_true")
    modes.add_argument("--freeze-cohort",action="store_true")
    parser.add_argument("--acknowledge-shared-source-scan",action="store_true")
    args=parser.parse_args()
    try:
        if args.check or args.freeze_cohort:
            c=build_cohort(args.acknowledge_shared_source_scan)
            for key in ("eligible_validation_observation_count","feasible_participant_count",
                        "participant_count","observation_count","consecutive_comparison_count_per_route",
                        "original_evaluation_participant_overlap_count","original_evaluation_observation_overlap_count",
                        "cohort_digest"):
                print(f"{key}: {c[key]}")
            print("Cohort feasibility: PASS; no model execution.")
            if args.freeze_cohort:
                print("Cohort:",lg.write_json_once(COHORT_PATH,c),COHORT_PATH)
            else:
                print("Read-only preflight: PASS; no files written.")
        else:
            c=read_verified_cohort(args.acknowledge_shared_source_scan)
            if ARTIFACT_PATH.exists():
                raise ExtensionError("Extension artifact already exists; run the validator instead.")
            artifact=build_artifact(c)
            print("Artifact:",lg.write_json_once(ARTIFACT_PATH,artifact),ARTIFACT_PATH)
            for key in ("route_count","total_explanations","total_feature_attributions",
                        "total_modality_records","total_route_comparisons"):
                print(f"{key}: {artifact[key]}")
        print("Clinical assessment: false")
        return 0
    except Exception as error:
        print(f"EXTENSION FAILED: {type(error).__name__}: {error}",file=sys.stderr)
        return 1


if __name__=="__main__":
    sys.exit(main())
