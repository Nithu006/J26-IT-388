# C4 TreeSHAP Explanation Validation

- Status: PASS_WITH_LIMITATIONS
- Dataset: DS11
- Method: tree_shap
- SHAP version: 0.54.1
- Models explained: 2
- Total explanations: 64
- Total attributions: 768
- Registry digest: `82b51cbd30d0b830d9312d9b04f2c54716eb91776d99007c9d0086274cd25cb5`
- Sample digest: `c2c1df4da957cddc03cd0aca19e302e0006c7b995ef56f336c26848e097ed5ef`

## Model results

| Model | Output space | Explanations | Attributions | Maximum additivity error |
|---|---|---:|---:|---:|
| c4-reference-random-forest | probability | 32 | 384 | 6.6200468857e-09 |
| c4-reference-xgboost | raw_margin | 32 | 384 | 2.4011017539e-06 |

## c4-reference-random-forest

- Output space: probability
- Baseline: 0.4251488290404103
- Additivity tolerance: 1e-05
- Imputed feature attributions: 88

| Feature | Mean signed attribution | Mean absolute attribution | Imputed count |
|---|---:|---:|---:|
| text_sentiment_score | 0.00619558 | 0.03767807 | 6 |
| text_negative_affect_score | -0.00417642 | 0.06917258 | 6 |
| text_positive_affect_score | -0.00946117 | 0.05751819 | 6 |
| text_topic_variability | -0.00592649 | 0.01464649 | 6 |
| image_ocr_sentiment_score | -0.00797614 | 0.01805200 | 13 |
| image_visual_affect_score | -0.01146338 | 0.02552734 | 13 |
| image_content_variability | 0.00164339 | 0.00608607 | 13 |
| image_ocr_text_density | 0.00011317 | 0.00151913 | 13 |
| behavior_posting_frequency | 0.00327275 | 0.02505091 | 3 |
| behavior_activity_variability | -0.00717833 | 0.07537159 | 3 |
| behavior_interaction_frequency | -0.00953083 | 0.02034772 | 3 |
| behavior_posting_regularity | 0.00743348 | 0.07111452 | 3 |

## c4-reference-xgboost

- Output space: raw_margin
- Baseline: -0.6783745424115315
- Additivity tolerance: 0.0001
- Imputed feature attributions: 88

| Feature | Mean signed attribution | Mean absolute attribution | Imputed count |
|---|---:|---:|---:|
| text_sentiment_score | 0.10605201 | 0.31310793 | 6 |
| text_negative_affect_score | 0.12588505 | 0.49975250 | 6 |
| text_positive_affect_score | -0.10884923 | 0.38230245 | 6 |
| text_topic_variability | -0.09156131 | 0.19805078 | 6 |
| image_ocr_sentiment_score | -0.09586084 | 0.19623576 | 13 |
| image_visual_affect_score | -0.14964860 | 0.23684416 | 13 |
| image_content_variability | 0.02581393 | 0.10334297 | 13 |
| image_ocr_text_density | 0.01097908 | 0.05869109 | 13 |
| behavior_posting_frequency | 0.04719757 | 0.24858069 | 3 |
| behavior_activity_variability | -0.07365746 | 0.59075320 | 3 |
| behavior_interaction_frequency | -0.17284793 | 0.29889159 | 3 |
| behavior_posting_regularity | 0.09127925 | 0.49886401 | 3 |

## Validation results

- artifact_integrity: PASS
- deterministic_reconstruction: PASS
- background_reference: PASS
- model_output_equivalence: PASS
- shap_output_dimensions: PASS
- additivity: PASS
- probability_link: PASS
- cross_model_sample_alignment: PASS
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
- shap_library_executed: True
- tree_shap_executed: True
- automatic_model_fallback: False
- canonical_explanation_integration: False
- causal_interpretation_established: False
- clinical_assessment: False

Actual TreeSHAP explanations were generated from trained synthetic reference models.

Random Forest contributions are expressed in probability space. XGBoost contributions are expressed in raw-margin space.

Absolute attribution magnitudes across those output spaces must not be interpreted as directly comparable.

Interventional perturbation does not establish causal effects.

Imputed contributions do not represent observed evidence.

No clinical validity or generalization is established.
