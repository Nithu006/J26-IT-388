"""Synthetic fixture tests. Runnable with pytest or the standard unittest runner."""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/explainability"))
import reference_longitudinal_extension as ext
import reference_modality_aggregation as agg
import reference_longitudinal_explanations as lg


def assignment(p,w,partition="validation",eligible=True):
    return {"participant_id":f"DS11-P{p:04d}","observation_id":f"DS11-P{p:04d}-W{w:02d}",
            "partition":partition,"supervised_eligible":eligible,
            "data_origin":"synthetic","is_clinical_assessment":False}


def fixtures():
    rows=[assignment(p,w) for p in range(1,11) for w in range(2,8)]
    rows+=[assignment(100,w,"train") for w in range(1,7)]
    rows+=[assignment(101,w,"test") for w in range(1,7)]
    rows+=[assignment(102,w,eligible=False) for w in range(1,7)]
    return rows


class SelectionTests(unittest.TestCase):
    def test_exact_coverage(self):
        selection,feasible,p,n=ext.select_cohort(fixtures())
        self.assertEqual((feasible,p,n),(10,10,60))
        self.assertEqual(ext.verify_coverage(selection),{"participant_count":8,"observation_count":32,
                     "consecutive_comparison_count_per_route":24,"gapped_comparison_count_per_route":0})
        self.assertEqual(len({x["observation_id"] for x in selection}),32)

    def test_deterministic_under_shuffling(self):
        rows=fixtures()
        before=ext.select_cohort(rows)
        random.Random(123).shuffle(rows)
        self.assertEqual(before,ext.select_cohort(rows))

    def test_earliest_consecutive_run(self):
        selected,*_=ext.select_cohort(fixtures())
        self.assertTrue(all(lg.window_identity(r["observation_id"])[1] in (2,3,4,5) for r in selected))

    def test_nonconsecutive_and_insufficient_rejected(self):
        rows=[assignment(p,w) for p in range(1,9) for w in (1,3,4,5)]
        with self.assertRaises(ext.ExtensionError):
            ext.select_cohort(rows)

    def test_duplicate_observation_rejected(self):
        rows=fixtures()
        with self.assertRaises(ext.ExtensionError):
            ext.select_cohort(rows+[rows[0]])

    def test_participant_mismatch_rejected(self):
        rows=fixtures()
        rows[0]["participant_id"]="DS11-P9999"
        with self.assertRaises(ext.ExtensionError):
            ext.select_cohort(rows)

    def test_non_synthetic_rejected(self):
        rows=fixtures()
        rows[0]["data_origin"]="observed"
        with self.assertRaises(ext.ExtensionError):
            ext.select_cohort(rows)

    def test_partition_exclusion(self):
        rows,*_=ext.select_cohort(fixtures())
        self.assertTrue(all(r["partition"]=="validation" and r["supervised_eligible"] is True for r in rows))

    def test_ignores_label_and_feature_values(self):
        rows=fixtures()
        before=[r["observation_id"] for r in ext.select_cohort(rows)[0]]
        for i,r in enumerate(rows):
            r["target_label"]=i%2
            r["feature_values"]={"unused":99999-i}
        after=[r["observation_id"] for r in ext.select_cohort(rows)[0]]
        self.assertEqual(before,after)

    def test_selection_does_not_mutate_input(self):
        rows=fixtures()
        original=deepcopy(rows)
        selected,*_=ext.select_cohort(rows)
        selected[0]["partition"]="test"
        self.assertEqual(rows,original)

    def test_invalid_cohort_gap_rejected(self):
        rows,*_=ext.select_cohort(fixtures())
        rows[0]["observation_id"]=rows[0]["observation_id"][:-2]+"10"
        with self.assertRaises(ext.ExtensionError):
            ext.verify_coverage(rows)


def make_route_fixture():
    route=ext.ROUTES[0]
    selected,*_=ext.select_cohort(fixtures())
    rows=[]
    records=[]
    names=list(agg.FEATURE_NAMES)
    for r in selected:
        w=lg.window_identity(r["observation_id"])[1]
        raw=[.5]*12
        raw[4]=None
        x=[.5]*12
        row={k:r[k] for k in ("observation_id","participant_id","partition")}
        row.update(raw_values=raw,availability_mask=[1]*4+[0]+[1]*7,
                   imputed_feature_names=[names[4]],transformed_values={"logistic_regression":x})
        rows.append(row)
        contributions=[w*.01]+[.02]*11
        baseline=.1
        output=baseline+math.fsum(contributions)
        probability=1/(1+math.exp(-output))
        records.append(ext.additive_record(route,row,names,x,contributions,baseline,output,probability))
    description={"model_id":route[0],"model_version":"1.0.0","model_digest":"a"*64,
                 "data_origin":"synthetic","clinical_assessment":False,"preprocessing_profile":"logistic_regression"}
    return route,description,rows,records


class RouteTests(unittest.TestCase):
    def test_route_inventory(self):
        self.assertEqual(len(ext.ROUTES),12)
        self.assertEqual(set(ext.ROUTES),lg.ROUTES)

    def test_exact_aggregation_and_temporal_counts(self):
        route,desc,rows,records=make_route_fixture()
        result,identities=ext.assemble_route(route,desc,rows,records)
        self.assertEqual(len(identities),32)
        self.assertEqual(len(result["timelines"]),8)
        self.assertEqual(result["summary"]["consecutive_comparisons"]["comparison_count"],24)
        self.assertEqual(result["summary"]["gapped_comparisons"]["comparison_count"],0)
        self.assertTrue(all(len(t["transitions"])==3 for t in result["timelines"]))
        self.assertEqual(result,ext.assemble_route(route,desc,rows,records)[0])

    def test_missing_feature_provenance(self):
        route,desc,rows,records=make_route_fixture()
        result,_=ext.assemble_route(route,desc,rows,records)
        image=result["modality_observations"][0]["modality_records"][1]
        self.assertEqual(image["imputed_feature_count"],1)
        self.assertGreater(image["imputed_absolute_mass"],0)

    def test_tampered_contribution_rejected(self):
        route,desc,rows,records=make_route_fixture()
        records[0]["feature_attributions"][0]["attribution_value"]=1.0
        with self.assertRaises(agg.ModalityAggregationError):
            ext.assemble_route(route,desc,rows,records)

    def test_wrong_record_identity_rejected(self):
        route,desc,rows,records=make_route_fixture()
        records[0]["observation_id"]="DS11-P9999-W01"
        with self.assertRaises(agg.ModalityAggregationError):
            ext.assemble_route(route,desc,rows,records)

    def test_incomplete_route_rejected(self):
        route,desc,rows,records=make_route_fixture()
        with self.assertRaises(ext.ExtensionError):
            ext.assemble_route(route,desc,rows,records[:-1])


if __name__=="__main__":
    unittest.main()
