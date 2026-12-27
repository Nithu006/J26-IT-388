# C4 Reference Explanation Sample Validation

- Status: PASS_WITH_LIMITATIONS
- Dataset: DS11
- Interface: reference-explanation-samples-v1.0.0
- Selection algorithm: sha256_rank_v1
- Seed: 42
- Sample digest: `c2c1df4da957cddc03cd0aca19e302e0006c7b995ef56f336c26848e097ed5ef`
- Registry digest: `82b51cbd30d0b830d9312d9b04f2c54716eb91776d99007c9d0086274cd25cb5`

## Sample inventory

| Property | Background | Evaluation |
|---|---:|---:|
| observation_count | 64 | 32 |
| participant_count | 64 | 32 |
| feature_count | 12 | 12 |
| complete_observations | 34 | 13 |
| partial_observations | 30 | 19 |
| observed_cells | 636 | 296 |
| missing_cells | 132 | 88 |

## Isolation and stability

- Participant overlap: 0
- Observation overlap: 0
- Stability observations: 8
- Stability seeds: [42, 43, 44, 45, 46]

## Missing feature inventory

| Feature | Background missing | Evaluation missing |
|---|---:|---:|
| text_sentiment_score | 8 | 6 |
| text_negative_affect_score | 8 | 6 |
| text_positive_affect_score | 8 | 6 |
| text_topic_variability | 8 | 6 |
| image_ocr_sentiment_score | 24 | 13 |
| image_visual_affect_score | 24 | 13 |
| image_content_variability | 24 | 13 |
| image_ocr_text_density | 24 | 13 |
| behavior_posting_frequency | 1 | 3 |
| behavior_activity_variability | 1 | 3 |
| behavior_interaction_frequency | 1 | 3 |
| behavior_posting_regularity | 1 | 3 |

## Validation findings

- artifact_integrity: PASS
- deterministic_reconstruction: PASS
- participant_isolation: PASS
- observation_isolation: PASS
- feature_order: PASS
- original_missingness_preservation: PASS
- frozen_preprocessing_reuse: PASS
- source_preservation: PASS
- artifact_preservation: PASS
- stability_subset: PASS

## Research boundaries

- synthetic_inputs_only: true
- label_values_loaded: false
- label_based_selection: false
- sampling_with_replacement: false
- shared_feature_file_scanned: true
- test_assignment_metadata_read: true
- test_feature_records_decoded: false
- physical_test_file_isolation: false
- test_predictive_evaluation: false
- preprocessing_refitted: false
- model_training_performed: false
- trained_model_execution: false
- explanation_generated: false
- clinical_assessment: false

DS11 stores all partition feature records in a shared source file.
The source file bytes and assignment metadata were accessed.
Only selected training and validation feature records were decoded.
Physical test-file isolation is not established.

No explanation algorithms were executed.
No real-world or clinical validity is established.
