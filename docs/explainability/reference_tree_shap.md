# C4 TreeSHAP Explanation Engine

## 1. Purpose

The TreeSHAP explanation engine generates local feature
attributions from trained tree-based synthetic reference models.

It extends the exact linear explanation baseline to nonlinear
ensemble architectures.

## 2. Interface Identity

- Interface version: reference-tree-shap-v1.0.0
- Method: tree_shap
- Dataset: DS11
- Dataset version: 1.0.0
- Model registry release: 1.0.0
- Execution mode: standalone

## 3. Supported Model Families

| Model                      | Algorithm              | Explanation output space |
| -------------------------- | ---------------------- | ------------------------ |
| c4-reference-random-forest | Random Forest          | probability              |
| c4-reference-xgboost       | Gradient-boosted trees | raw_margin               |

Both models are loaded through the existing verified reference
explanation model interface.

Detached fitted estimators are supplied to TreeExplainer.

No model retraining or automatic substitution is performed.

## 4. Experimental Configuration

- Explainer: shap.TreeExplainer
- Feature perturbation: interventional
- Approximate mode: false
- Background partition: train
- Background observations: 64
- Evaluation partition: validation
- Evaluation observations per model: 32
- Positive class: 1

Random Forest additivity absolute tolerance: 1e-5.

XGBoost additivity absolute tolerance: 1e-4.

Relative additivity tolerance: zero.

## 5. Output Normalization

Random Forest returns class-specific attributions with dimensions
(n, 12, 2).

The positive-class attributions are selected from index 1 of the
class dimension.

XGBoost returns single raw-margin attributions with dimensions
(n, 12).

Both models are normalized to matrices of dimensions (n, 12).

Unexpected SHAP output shapes are rejected.

## 6. Reference Baseline

Each model uses the expected output over the fixed transformed
training-background observations.

Random Forest uses the expected positive-class probability.

XGBoost uses the expected raw-margin output.

The expected value is independently compared against the
mean background model output.

## 7. Additivity Validation

The baseline and feature attributions are summed and compared
against the original trained model output.

The comparison uses the output space specified by the
experimental protocol.

XGBoost raw margins are additionally transformed using the
sigmoid function and compared against positive-class probabilities.

Random Forest class-wise reconstructions are validated before
selecting the positive-class explanation.

## 8. Missingness Awareness

Original feature availability is preserved.

Attributions associated with imputed numerical values are
identified separately from originally available synthetic values.

Imputed contributions must not be interpreted as observed
real-world evidence.

## 9. Dependency Management

The original Phase 2 requirements-lock.txt remains unchanged.

The extended explainability environment is recorded separately
in requirements-xai-lock.txt.

Dependency installation is constrained to preserve existing
modeling package versions.

The exact SHAP package version and related runtime versions
are recorded in generated artifacts.

The actual model compatibility check must succeed before
running the complete TreeSHAP experiment.

## 10. Validation and Integrity

The implementation verifies:

- Registered model identity.
- Frozen preprocessing identity.
- Validated explanation sample identity.
- Step 3.3 model interface evidence.
- SHAP runtime and background compatibility.
- Class ordering.
- Feature ordering.
- Expected-value consistency.
- Additive model output reconstruction.
- Probability transformation.
- Missingness provenance.
- Cross-model evaluation sample alignment.
- Deterministic artifact reconstruction.
- Source and artifact preservation.

## 11. Expected Research Outputs

| Model         | Explanations | Feature attributions |
| ------------- | -----------: | -------------------: |
| Random Forest |           32 |                  384 |
| XGBoost       |           32 |                  384 |
| Total         |           64 |                  768 |

## 12. Research Boundaries

Actual TreeSHAP execution is supported.

The generated explanations describe the behavior of trained
models using synthetic numerical reference inputs.

The interventional perturbation convention does not establish
causal effects.

Log-odds, raw-margin and probability attribution magnitudes
must not be directly compared as equivalent quantities.

No new model training, held-out test predictive evaluation,
clinical assessment or real-world validation is performed.

Canonical explanation-contract integration remains pending.
