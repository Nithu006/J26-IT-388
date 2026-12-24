# DS11 Reference Preprocessing Report

Status: PASS_WITH_LIMITATIONS

## Fit Source

- Partition: train
- Observations: 2453
- Participants: 210
- Features: 12

## Integrity

- Manifest integrity: PASS
- Deterministic fit: PASS
- Source preservation: PASS

## Fit Isolation

- held_out_values_modified: 10428
- held_out_fit_invariance: PASS
- label_fit_invariance: PASS

## Training Feature Statistics

| Feature | Median | Mean | Scale | Observed | Missing |
|---|---|---|---|---|---|
| text_sentiment_score | -0.003968 | -0.010072 | 0.409218 | 2196 | 257 |
| text_negative_affect_score | 0.503694 | 0.502646 | 0.218554 | 2196 | 257 |
| text_positive_affect_score | 0.502126 | 0.505669 | 0.201223 | 2196 | 257 |
| text_topic_variability | 0.462029 | 0.458132 | 0.188385 | 2196 | 257 |
| image_ocr_sentiment_score | -0.077924 | -0.075411 | 0.346805 | 1689 | 764 |
| image_visual_affect_score | 0.438987 | 0.436115 | 0.173019 | 1689 | 764 |
| image_content_variability | 0.474996 | 0.475552 | 0.163121 | 1689 | 764 |
| image_ocr_text_density | 0.512197 | 0.512149 | 0.163583 | 1689 | 764 |
| behavior_posting_frequency | 35.022528 | 35.661459 | 18.759463 | 2230 | 223 |
| behavior_activity_variability | 0.467189 | 0.469096 | 0.211652 | 2230 | 223 |
| behavior_interaction_frequency | 45.346055 | 44.980168 | 19.248992 | 2230 | 223 |
| behavior_posting_regularity | 0.478353 | 0.480617 | 0.208930 | 2230 | 223 |

## Transformed Matrix Summary

| Profile | Partition | Rows | Features | Imputed Cells |
|---|---|---|---|---|
| logistic_regression | train | 2453 | 12 | 4976 |
| logistic_regression | validation | 522 | 12 | 1088 |
| logistic_regression | test | 527 | 12 | 1072 |
| random_forest | train | 2453 | 12 | 4976 |
| random_forest | validation | 522 | 12 | 1088 |
| random_forest | test | 527 | 12 | 1072 |

## Research Boundaries

Training-only preprocessing was verified for the tested DS11 workflow.

Complete leakage prevention and clinical validity have not been established.

No predictive model was trained.
