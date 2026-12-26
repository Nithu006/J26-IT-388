# DS11 XGBoost Reference Model

Status: PASS_WITH_LIMITATIONS

## Model Information

- Model: c4-reference-xgboost
- Version: 1.0.0
- Training observations: 2453
- Validation observations: 522
- Features: 12
- Boosting rounds: 200

## Runtime Versions

- numpy: 2.5.5
- scikit_learn: 1.10.0
- xgboost: 3.5.0

## Technical Verification

- Manifest integrity: PASS
- Model reconstruction: PASS
- Source preservation: PASS
- Artifact preservation: PASS
- Validation isolation: PASS
- Probability equivalence: PASS
- Margin transformation: PASS

## Performance Metrics

| Metric | Train | Validation |
|---|---|---|
| accuracy | 0.889115 | 0.768199 |
| precision | 0.872490 | 0.671958 |
| recall | 0.857002 | 0.682796 |
| specificity | 0.911744 | 0.815476 |
| f1 | 0.864677 | 0.677333 |
| roc_auc | 0.958554 | 0.855479 |
| average_precision | 0.942590 | 0.755480 |
| brier_score | 0.083502 | 0.151747 |
| log_loss | 0.278539 | 0.454146 |

## Confusion Matrices

| Partition | TN | FP | FN | TP |
|---|---|---|---|---|
| train | 1312 | 127 | 145 | 869 |
| validation | 274 | 62 | 59 | 127 |

## Majority-Class Baseline

- majority_class: 0
- validation_accuracy: 0.6436781609195402
- training_positive_rate: 0.41337138198124745
- constant_probability_brier_score: 0.23261123641996753
- constant_probability_log_loss: 0.6580922017943792

## Global Gain Importance

| Feature | Modality | Gain | Normalized gain |
|---|---|---:|---:|
| text_negative_affect_score | text | 16.567831 | 0.160823 |
| behavior_posting_regularity | behavior | 14.600097 | 0.141722 |
| text_positive_affect_score | text | 14.003212 | 0.135929 |
| behavior_activity_variability | behavior | 11.153473 | 0.108266 |
| text_sentiment_score | text | 9.514240 | 0.092354 |
| image_visual_affect_score | image | 7.687676 | 0.074624 |
| image_ocr_sentiment_score | image | 6.700438 | 0.065041 |
| behavior_interaction_frequency | behavior | 5.255683 | 0.051017 |
| behavior_posting_frequency | behavior | 5.041044 | 0.048933 |
| text_topic_variability | text | 4.737230 | 0.045984 |
| image_content_variability | image | 4.262624 | 0.041377 |
| image_ocr_text_density | image | 3.495401 | 0.033930 |

## Modality-Level Global Gain

- text: 0.435090
- image: 0.214972
- behavior: 0.349939

## Probability Equivalence

- train: {'status': 'PASS', 'reconstruction_max_difference': 0.0, 'margin_probability_max_difference': 8.168085641191425e-08}
- validation: {'status': 'PASS', 'reconstruction_max_difference': 0.0, 'margin_probability_max_difference': 7.895358034026856e-08}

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
- early_stopping_used: False
- probability_calibration: NOT_EVALUATED
- actual_shap_generated: False
- actual_lime_generated: False
- tree_shap_runtime_verified: False
- importance_is_local_attribution: False
- complete_target_leakage_prevention: NOT_ESTABLISHED
- empirical_generalization: NOT_EVALUATED
- clinical_assessment: False

Normalized gain is a descriptive global importance statistic, not a local SHAP attribution or causal effect.

Synthetic benchmark performance does not establish clinical validity.
