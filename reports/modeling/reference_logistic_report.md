# DS11 Logistic Regression Reference Model

Status: PASS_WITH_LIMITATIONS

## Model Information

- Model: c4-reference-logistic
- Version: 1.0.0
- Training observations: 2453
- Validation observations: 522
- Features: 12
- Iterations: 7
- Intercept: -0.703225

## Technical Verification

- Manifest integrity: PASS
- Model reconstruction: PASS
- Source preservation: PASS
- Validation isolation: PASS

## Performance Metrics

| Metric | Train | Validation |
|---|---|---|
| accuracy | 0.820220 | 0.789272 |
| precision | 0.792646 | 0.706522 |
| recall | 0.765286 | 0.698925 |
| specificity | 0.858930 | 0.839286 |
| f1 | 0.778726 | 0.702703 |
| roc_auc | 0.903897 | 0.869752 |
| average_precision | 0.861505 | 0.778052 |
| brier_score | 0.123948 | 0.142813 |
| log_loss | 0.385306 | 0.431351 |

## Confusion Matrices

| Partition | TN | FP | FN | TP |
|---|---|---|---|---|
| train | 1236 | 203 | 238 | 776 |
| validation | 282 | 54 | 56 | 130 |

## Majority-Class Baseline

- majority_class: 0
- validation_accuracy: 0.6436781609195402
- training_positive_rate: 0.41337138198124745
- constant_probability_brier_score: 0.23261123641996753
- constant_probability_log_loss: 0.6580922017943792

## Coefficient Summary

| Feature | Coefficient | Absolute | Direction |
|---|---|---|---|
| behavior_posting_regularity | -0.752452 | 0.752452 | negative |
| behavior_activity_variability | 0.684630 | 0.684630 | positive |
| text_positive_affect_score | -0.648725 | 0.648725 | negative |
| text_negative_affect_score | 0.640060 | 0.640060 | positive |
| text_sentiment_score | -0.604795 | 0.604795 | negative |
| image_visual_affect_score | 0.462756 | 0.462756 | positive |
| image_ocr_sentiment_score | -0.379724 | 0.379724 | negative |
| behavior_interaction_frequency | -0.294356 | 0.294356 | negative |
| text_topic_variability | 0.284277 | 0.284277 | positive |
| behavior_posting_frequency | 0.283909 | 0.283909 | positive |
| image_content_variability | 0.182390 | 0.182390 | positive |
| image_ocr_text_density | 0.029387 | 0.029387 | positive |

## Validation Isolation

- status: PASS
- validation_feature_cells_modified: 6264
- validation_labels_modified: 522
- training_matrix_unchanged: True
- model_parameters_unchanged_within_tolerance: True

## Research Boundaries

- model_training_performed: True
- test_predictive_evaluation_performed: False
- hyperparameter_tuning_performed: False
- probability_calibration: NOT_EVALUATED
- actual_shap_generated: False
- actual_lime_generated: False
- complete_target_leakage_prevention: NOT_ESTABLISHED
- empirical_generalization: NOT_EVALUATED
- clinical_assessment: False

Technical verification does not establish predictive superiority or clinical validity.

Coefficient values are not SHAP or LIME attribution values.
