# C4 Comparative Reference Model Evaluation

- Dataset: DS11
- Overall status: PASS_WITH_LIMITATIONS
- Candidate models: 4

## Validation performance

| Model | Accuracy | F1 | ROC-AUC | AP | Brier | Log loss |
|---|---:|---:|---:|---:|---:|---:|
| c4-reference-logistic | 0.789272 | 0.702703 | 0.869752 | 0.778052 | 0.142813 | 0.431351 |
| c4-reference-random-forest | 0.785441 | 0.695652 | 0.856471 | 0.755708 | 0.148353 | 0.452775 |
| c4-reference-xgboost | 0.768199 | 0.677333 | 0.855479 | 0.755480 | 0.151747 | 0.454146 |
| c4-reference-mlp | 0.731801 | 0.637306 | 0.818052 | 0.710904 | 0.194337 | 0.757388 |

## Training-validation gaps

| Model | Accuracy gap | F1 gap | ROC-AUC gap |
|---|---:|---:|---:|
| c4-reference-logistic | 0.030948 | 0.076023 | 0.034146 |
| c4-reference-random-forest | 0.117128 | 0.183945 | 0.110762 |
| c4-reference-xgboost | 0.120916 | 0.187343 | 0.103075 |
| c4-reference-mlp | 0.200119 | 0.279734 | 0.167247 |

## Participant bootstrap ROC-AUC intervals

- Participants: 45
- Valid repetitions: 1000
- Skipped repetitions: 0
- Nominal confidence level: 95%

| Model | ROC-AUC | Lower | Upper |
|---|---:|---:|---:|
| c4-reference-logistic | 0.869752 | 0.830496 | 0.907796 |
| c4-reference-random-forest | 0.856471 | 0.816299 | 0.893853 |
| c4-reference-xgboost | 0.855479 | 0.813403 | 0.894192 |
| c4-reference-mlp | 0.818052 | 0.776671 | 0.854979 |

## Paired ROC-AUC differences

| First model | Second model | Difference | Lower | Upper | Contains zero |
|---|---|---:|---:|---:|---|
| c4-reference-logistic | c4-reference-mlp | 0.051699 | 0.033423 | 0.074804 | False |
| c4-reference-logistic | c4-reference-random-forest | 0.013281 | 0.002609 | 0.024882 | False |
| c4-reference-logistic | c4-reference-xgboost | 0.014273 | 0.003356 | 0.026331 | False |
| c4-reference-mlp | c4-reference-random-forest | -0.038418 | -0.060470 | -0.017726 | False |
| c4-reference-mlp | c4-reference-xgboost | -0.037426 | -0.060833 | -0.015252 | False |
| c4-reference-random-forest | c4-reference-xgboost | 0.000992 | -0.007962 | 0.009987 | True |

## Permutation importance

Mean validation ROC-AUC decrease after shuffling one preprocessed feature.

### c4-reference-logistic

| Feature | Mean AUC drop | SD |
|---|---:|---:|
| behavior_activity_variability | 0.040948 | 0.006064 |
| text_positive_affect_score | 0.039030 | 0.007364 |
| behavior_posting_regularity | 0.027922 | 0.007407 |
| text_negative_affect_score | 0.026616 | 0.007528 |
| text_sentiment_score | 0.012362 | 0.007737 |
| text_topic_variability | 0.011166 | 0.003357 |
| behavior_posting_frequency | 0.010583 | 0.003015 |
| image_visual_affect_score | 0.008015 | 0.002978 |
| image_ocr_sentiment_score | 0.003351 | 0.002699 |
| image_content_variability | 0.000635 | 0.001653 |
| image_ocr_text_density | -0.000122 | 0.000257 |
| behavior_interaction_frequency | -0.003653 | 0.003698 |

### c4-reference-random-forest

| Feature | Mean AUC drop | SD |
|---|---:|---:|
| text_positive_affect_score | 0.041617 | 0.009137 |
| behavior_posting_regularity | 0.038954 | 0.008085 |
| behavior_activity_variability | 0.038697 | 0.005111 |
| text_negative_affect_score | 0.035495 | 0.010398 |
| text_sentiment_score | 0.016457 | 0.008309 |
| behavior_posting_frequency | 0.007496 | 0.001970 |
| text_topic_variability | 0.006882 | 0.001882 |
| image_visual_affect_score | 0.005618 | 0.002356 |
| image_ocr_sentiment_score | 0.003600 | 0.001778 |
| image_ocr_text_density | 0.000619 | 0.000525 |
| image_content_variability | 0.000573 | 0.001546 |
| behavior_interaction_frequency | 0.000285 | 0.002238 |

### c4-reference-xgboost

| Feature | Mean AUC drop | SD |
|---|---:|---:|
| behavior_activity_variability | 0.036594 | 0.006488 |
| text_positive_affect_score | 0.036439 | 0.006890 |
| behavior_posting_regularity | 0.032295 | 0.006757 |
| text_negative_affect_score | 0.026101 | 0.009399 |
| text_sentiment_score | 0.014675 | 0.007275 |
| text_topic_variability | 0.012478 | 0.003681 |
| behavior_posting_frequency | 0.007935 | 0.002532 |
| image_visual_affect_score | 0.007032 | 0.002839 |
| image_ocr_text_density | 0.000770 | 0.001232 |
| image_ocr_sentiment_score | 0.000712 | 0.001794 |
| image_content_variability | -0.000379 | 0.001749 |
| behavior_interaction_frequency | -0.001123 | 0.003445 |

### c4-reference-mlp

| Feature | Mean AUC drop | SD |
|---|---:|---:|
| behavior_activity_variability | 0.048496 | 0.008642 |
| text_positive_affect_score | 0.036004 | 0.009624 |
| behavior_posting_regularity | 0.034610 | 0.008634 |
| text_negative_affect_score | 0.029499 | 0.013932 |
| text_sentiment_score | 0.021070 | 0.009602 |
| text_topic_variability | 0.013143 | 0.008953 |
| behavior_posting_frequency | 0.012113 | 0.005601 |
| image_ocr_sentiment_score | 0.005828 | 0.004084 |
| image_visual_affect_score | 0.003491 | 0.004028 |
| image_content_variability | -0.000136 | 0.007341 |
| behavior_interaction_frequency | -0.000331 | 0.005036 |
| image_ocr_text_density | -0.001872 | 0.006445 |


## Training diagnostics

- c4-reference-logistic: NOT_RECORDED
  - Recorded convergence warnings: []
- c4-reference-random-forest: NOT_RECORDED
  - Recorded convergence warnings: []
- c4-reference-xgboost: NOT_RECORDED
  - Recorded convergence warnings: []
- c4-reference-mlp: ITERATION_LIMIT_REACHED
  - Recorded convergence warnings: ["Stochastic Optimizer: Maximum iterations (300) reached and the optimization hasn't converged yet."]

## Provisional reference model selection

- Selected model: c4-reference-logistic
- Primary metric: validation ROC-AUC
- Secondary metric: lower validation Brier score
- Statistical superiority: not established

## Research limitations

- Synthetic benchmark only.
- Bootstrap uncertainty is conditional on fitted models.
- Paired intervals are exploratory and are not adjusted for multiple comparisons.
- Permutation importance is descriptive, global, and not a causal or local attribution.
- Observation-level permutation may disrupt feature and participant dependencies.
- Test predictive evaluation: not performed.
- Hyperparameter tuning: not performed.
- Clinical validity: not established.

## Report integrity

- Report digest: `39992642c2b973e05b257a14d8b13a2568ab75be73243d999c93ce9aa5e510b8`
