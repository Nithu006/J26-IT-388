# DS11 Reference Benchmark Report

Status: PASS_WITH_LIMITATIONS

## Dataset Summary

| Metric | Result |
|---|---|
| participant_count | 300 |
| observation_count | 3600 |
| label_count | 3600 |
| eligible_observation_count | 3502 |
| excluded_all_missing_count | 98 |
| eligible_positive_rate | 0.40319817247287265 |

## Class Distribution

| Class | All observations | Eligible |
|---|---|---|
| 0 | 2144 | 2090 |
| 1 | 1456 | 1412 |

## Feature Diagnostics

| Feature | Available | Missing | Correlation |
|---|---|---|---|
| text_sentiment_score | 3135 | 465 | -0.3653 |
| text_negative_affect_score | 3135 | 465 | 0.4250 |
| text_positive_affect_score | 3135 | 465 | -0.4047 |
| text_topic_variability | 3135 | 465 | 0.2114 |
| image_ocr_sentiment_score | 2405 | 1195 | -0.2843 |
| image_visual_affect_score | 2405 | 1195 | 0.3046 |
| image_content_variability | 2405 | 1195 | 0.1577 |
| image_ocr_text_density | 2405 | 1195 | 0.0064 |
| behavior_posting_frequency | 3182 | 418 | 0.2001 |
| behavior_activity_variability | 3182 | 418 | 0.4033 |
| behavior_interaction_frequency | 3182 | 418 | -0.1584 |
| behavior_posting_regularity | 3182 | 418 | -0.4040 |

## Shortcut Warnings

No warnings under the configured diagnostics.

## Research Boundaries

Features and labels share an artificial latent state.

Marginal diagnostics do not prove absence of leakage.

No model training or clinical assessment was performed.

Participant splitting and preprocessing remain pending.
