# DS11 Random Forest Reference Model

Status: PASS_WITH_LIMITATIONS

## Model Information

- Model: c4-reference-random-forest
- Version: 1.0.0
- Training observations: 2453
- Validation observations: 522
- Features: 12
- Trees: 200

## Technical Verification

- Manifest integrity: PASS
- Model reconstruction: PASS
- Source preservation: PASS
- Artifact preservation: PASS
- Validation isolation: PASS

## Tree Statistics

- minimum_depth: 8
- maximum_depth: 8
- mean_depth: 8.0
- total_nodes: 37738

## Performance Metrics

| Metric | Train | Validation |
|---|---|---|
| accuracy | 0.902568 | 0.785441 |
| precision | 0.899073 | 0.703297 |
| recall | 0.860947 | 0.688172 |
| specificity | 0.931897 | 0.839286 |
| f1 | 0.879597 | 0.695652 |
| roc_auc | 0.967233 | 0.856471 |
| average_precision | 0.956677 | 0.755708 |
| brier_score | 0.089544 | 0.148353 |
| log_loss | 0.313194 | 0.452775 |

## Confusion Matrices

| Partition | TN | FP | FN | TP |
|---|---|---|---|---|
| train | 1341 | 98 | 141 | 873 |
| validation | 282 | 54 | 58 | 128 |

## Majority-Class Baseline

- majority_class: 0
- validation_accuracy: 0.6436781609195402
- training_positive_rate: 0.41337138198124745
- constant_probability_brier_score: 0.23261123641996753
- constant_probability_log_loss: 0.6580922017943792

## Global Impurity Feature Importance

| Feature | Impurity importance |
|---|---|
| behavior_posting_regularity | 0.171686 |
| text_negative_affect_score | 0.168385 |
| behavior_activity_variability | 0.137826 |
| text_positive_affect_score | 0.136790 |
| text_sentiment_score | 0.124341 |
| image_visual_affect_score | 0.066876 |
| image_ocr_sentiment_score | 0.046038 |
| behavior_posting_frequency | 0.042135 |
| behavior_interaction_frequency | 0.034618 |
| text_topic_variability | 0.032930 |
| image_content_variability | 0.022918 |
| image_ocr_text_density | 0.015455 |

## Probability Equivalence

- train: {'status': 'PASS', 'reconstruction_max_difference': 0.0, 'tree_average_max_difference': 0.0}
- validation: {'status': 'PASS', 'reconstruction_max_difference': 0.0, 'tree_average_max_difference': 0.0}

## Validation Isolation

- status: PASS
- validation_labels_modified: 522
- validation_feature_cells_modified: 6264
- training_matrix_unchanged: True
- model_structure_unchanged: True

## Research Boundaries

- model_training_performed: True
- test_predictive_evaluation_performed: False
- hyperparameter_tuning_performed: False
- probability_calibration: NOT_EVALUATED
- actual_shap_generated: False
- actual_lime_generated: False
- tree_shap_runtime_verified: False
- importance_is_local_attribution: False
- complete_target_leakage_prevention: NOT_ESTABLISHED
- empirical_generalization: NOT_EVALUATED
- clinical_assessment: False

Impurity importance is a global model statistic.
It is not a signed local attribution, SHAP value, LIME explanation, or causal effect.

Synthetic benchmark performance does not establish clinical validity.
