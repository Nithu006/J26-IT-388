# C4 Reference Explanation Model Validation

- Status: PASS_WITH_LIMITATIONS
- Interface: reference-explanation-model-v1.0.0
- Registered models executed: 4
- Registry digest: `82b51cbd30d0b830d9312d9b04f2c54716eb91776d99007c9d0086274cd25cb5`
- Sample digest: `c2c1df4da957cddc03cd0aca19e302e0006c7b995ef56f336c26848e097ed5ef`

## Model interface validation

| Model | Background | Evaluation | Batch consistency | Status |
|---|---|---|---|---|
| c4-reference-logistic | [64, 12] | [32, 12] | PASS | PASS |
| c4-reference-random-forest | [64, 12] | [32, 12] | PASS | PASS |
| c4-reference-xgboost | [64, 12] | [32, 12] | PASS | PASS |
| c4-reference-mlp | [64, 12] | [32, 12] | PASS | PASS |

## Numerical validation

### c4-reference-logistic

- Batch/single maximum difference: 2.220446049250313e-16
- phase2_probability_equivalence: PASS
- log_odds_link: PASS
- log_odds_probability_max_difference: 0.0

### c4-reference-random-forest

- Batch/single maximum difference: 0.0
- detached_tree_probability_equivalence: PASS
- tree_probability_max_difference: 0.0

### c4-reference-xgboost

- Batch/single maximum difference: 0.0
- detached_tree_probability_equivalence: PASS
- tree_probability_max_difference: 0.0
- raw_margin_link: PASS
- margin_probability_max_difference: 5.420322179983117e-08

### c4-reference-mlp

- Batch/single maximum difference: 1.5543122344752192e-15
- independent_forward_propagation: PASS
- forward_probability_max_difference: 0.0
- gradient_validation: PASS
- finite_difference_step: 1e-05
- gradient_shape: [8, 12]
- compared_gradient_components: 96
- skipped_relu_boundary_components: 0
- maximum_gradient_difference: 6.441498445752813e-10

## Research boundaries

- data_origin: synthetic
- execution_mode: standalone
- original_ds11_feature_file_loaded: False
- target_labels_loaded: False
- test_predictive_evaluation: False
- model_training_performed: False
- preprocessing_refitted: False
- trained_model_execution: True
- input_gradient_validation: True
- actual_explanation_generation: False
- shap_executed: False
- lime_executed: False
- integrated_gradients_executed: False
- automatic_model_fallback: False
- clinical_assessment: False

The Step 3.2 sample artifact and its validation report were reused. Original dataset membership was not independently reconstructed in this stage.

Numerical model compatibility does not establish explanation fidelity, stability or clinical validity.
