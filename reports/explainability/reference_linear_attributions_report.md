# C4 Exact Linear Attribution Validation

- Status: PASS_WITH_LIMITATIONS
- Model: c4-reference-logistic
- Dataset: DS11
- Method: exact_linear_attribution
- Output space: log_odds
- Registry digest: `82b51cbd30d0b830d9312d9b04f2c54716eb91776d99007c9d0086274cd25cb5`
- Sample digest: `c2c1df4da957cddc03cd0aca19e302e0006c7b995ef56f336c26848e097ed5ef`
- Artifact digest: `12719c344eec7fea1441e98e90f5e5693793fc3fdf63193fd03b67b94b43e567`

## Reference background

- Background count: 64
- Strategy: transformed_background_mean
- Baseline log-odds: -0.5504010211381059
- Sigmoid of baseline log-odds: 0.36577137402577414
- Mean background probability: 0.42592532434065045

## Explanation summary

- explanation_count: 32
- participant_count: 32
- total_feature_attributions: 384
- observed_feature_attributions: 296
- imputed_feature_attributions: 88
- positive_attributions: 177
- negative_attributions: 207
- zero_attributions: 0
- additivity_passed_count: 32
- maximum_additivity_error: 8.881784197001252e-16
- mean_additivity_error: 2.0469737016526324e-16

## Feature attribution diagnostics

| Feature | Mean signed attribution | Mean absolute attribution | Imputed count |
|---|---:|---:|---:|
| text_sentiment_score | 0.09425093 | 0.29644987 | 6 |
| text_negative_affect_score | 0.03141220 | 0.48906918 | 6 |
| text_positive_affect_score | -0.14928497 | 0.43181009 | 6 |
| text_topic_variability | -0.08999629 | 0.18080269 | 6 |
| image_ocr_sentiment_score | -0.09796655 | 0.17108357 | 13 |
| image_visual_affect_score | -0.17111585 | 0.28149860 | 13 |
| image_content_variability | 0.04035588 | 0.09412396 | 13 |
| image_ocr_text_density | 0.00661985 | 0.01887691 | 13 |
| behavior_posting_frequency | 0.06468095 | 0.25032152 | 3 |
| behavior_activity_variability | -0.11958875 | 0.61097576 | 3 |
| behavior_interaction_frequency | -0.17466063 | 0.30014572 | 3 |
| behavior_posting_regularity | 0.02586351 | 0.53169777 | 3 |

## Validation results

- artifact_integrity: PASS
- deterministic_reconstruction: PASS
- reference_baseline: PASS
- model_output_equivalence: PASS
- feature_attribution_formula: PASS
- additivity: PASS
- probability_link: PASS
- missingness_preservation: PASS
- feature_order: PASS
- source_preservation: PASS
- artifact_preservation: PASS

## Research boundaries

- data_origin: synthetic
- execution_mode: standalone
- original_ds11_feature_file_loaded: False
- target_labels_loaded: False
- test_predictive_evaluation: False
- model_training_performed: False
- preprocessing_refitted: False
- trained_model_execution: True
- actual_explanation_generation: True
- canonical_explanation_integration: False
- causal_interpretation_established: False
- shap_library_executed: False
- lime_executed: False
- integrated_gradients_executed: False
- clinical_assessment: False

Actual mathematical feature attributions were generated from a trained synthetic reference model.

Attributions describe model behavior in log-odds space. They are not causal effects or observed real-world evidence.

Imputed feature contributions remain explicitly identified. The mean of background probabilities is not necessarily equal to the sigmoid of mean background log-odds.

Additivity is verified for the exact linear model. Broader explanation quality evaluation remains pending.
