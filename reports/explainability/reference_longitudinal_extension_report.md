# C4 Supplementary Longitudinal Explanation Experiment

- Status: PASS_WITH_LIMITATIONS
- Coverage: CONSECUTIVE_SUPPLEMENTARY_COHORT
- Participant count: 8
- Observation count: 32
- Consecutive comparison count per route: 24
- Gapped comparison count per route: 0
- Route count: 12
- Total explanations: 384
- Total feature attributions: 4608
- Total modality records: 1152
- Total route comparisons: 288
- Original evaluation participant overlap count: 6
- Original evaluation observation overlap count: 3
- Seeded explanation replay count: 12
- Maximum model output reproduction error: 7.771561172376096e-16
- Maximum replayed attribution error: 0.0

## Per-route consecutive-window results

Redistribution is half the sum of absolute modality-share changes.
LIME both-endpoint passes refer to both local fidelity references.

| Model | Method | Output space | Pairs | Mean redistribution | Dominance changes | LIME both-endpoint passes |
|---|---|---|---:|---:|---:|---:|
| c4-reference-logistic | exact_linear_attribution | log_odds | 24 | 0.234528 | 7 | N/A |
| c4-reference-random-forest | tree_shap | probability | 24 | 0.189893 | 7 | N/A |
| c4-reference-xgboost | tree_shap | raw_margin | 24 | 0.227931 | 17 | N/A |
| c4-reference-mlp | integrated_gradients | probability | 24 | 0.351477 | 17 | N/A |
| c4-reference-logistic | kernel_shap | probability | 24 | 0.214262 | 7 | N/A |
| c4-reference-logistic | lime | probability | 24 | 0.234892 | 9 | 2 |
| c4-reference-random-forest | kernel_shap | probability | 24 | 0.188315 | 8 | N/A |
| c4-reference-random-forest | lime | probability | 24 | 0.224706 | 13 | 1 |
| c4-reference-xgboost | kernel_shap | probability | 24 | 0.226406 | 15 | N/A |
| c4-reference-xgboost | lime | probability | 24 | 0.244619 | 13 | 0 |
| c4-reference-mlp | kernel_shap | probability | 24 | 0.234820 | 14 | N/A |
| c4-reference-mlp | lime | probability | 24 | 0.305263 | 11 | 0 |

## Checks

- cohort_integrity: PASS
- source_linkage: PASS
- deterministic_cohort_reconstruction: PASS
- consecutive_coverage: PASS
- participant_isolation: PASS
- route_alignment: PASS
- feature_provenance: PASS
- method_numeric_validation: PASS
- model_output_reproduction: PASS
- modality_timeline_reconstruction: PASS
- seeded_replay_one_observation_per_route: PASS
- source_and_artifact_preservation: PASS

## Limitations

- Eight synthetic participants and four ordered windows each; exploratory experiment only.
- The supplementary cohort may overlap the original validation sample; not independent evidence.
- Window ordinals are not verified calendar times.
- 288 records correspond to the same 24 temporal pairs evaluated across twelve routes.
- Different explanation methods/output spaces are not pooled.
- LIME quality failures remain retained and separately reported.
- All stored records received numerical and model-output checks, but only one observation per route was algorithmically replayed.
- No model fitting, held-out test predictive evaluation, actual upstream integration, causal or clinical validation.
