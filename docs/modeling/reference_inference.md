# C4 Reference Inference Architecture

## 1. Purpose

The reference inference engine provides offline execution
of trained DS11 synthetic reference models using verified
model artifacts.

It separates numerical inference from prediction provider
orchestration, canonical response construction and
downstream explainability.

## 2. Supported Models

| Model                      | Algorithm             | Preprocessing profile |
| -------------------------- | --------------------- | --------------------- |
| c4-reference-logistic      | Logistic Regression   | logistic_regression   |
| c4-reference-random-forest | Random Forest         | random_forest         |
| c4-reference-xgboost       | XGBoost               | random_forest         |
| c4-reference-mlp           | Multilayer Perceptron | logistic_regression   |

All registered model versions are 1.0.0.

The provisional model selection is determined by the
verified reference model registry.

Alternative models require explicit selection.

## 3. Artifact Verification

Inference requires:

- Verified model registry release.
- Independently recorded registry SHA-256 digest.
- Compatible runtime library versions.
- Verified model configuration and metadata.
- Verified preprocessing parameters.
- Verified model artifact bytes.

Joblib artifacts must originate from a trusted local
source. Integrity verification does not establish
external authenticity.

## 4. Reference Feature Schema

Schema ID: c4-reference-features
Schema version: 1.0.0
Feature count: 12

The feature order, modality, range and unit must match
the registered reference feature configuration.

The Phase 1 demonstration feature schema is not
interchangeable with the reference feature schema.

## 5. Preprocessing

Only previously fitted training-partition preprocessing
parameters are reused.

Missing features are imputed using stored training
medians.

Logistic Regression and MLP apply standardization using
stored training means and scaling factors.

Random Forest and XGBoost use median-imputed values
without standardization.

No preprocessing fitting is performed during inference.

## 6. Missing Input Handling

Complete input produces a generated prediction.

Partial input uses the registered preprocessing policy.

All-missing input produces an insufficient_input result
with a null probability. Numerical model execution is
not performed for this condition.

This policy does not establish empirical reliability for
every possible missing-feature pattern.

## 7. Output Semantics

Target schema: c4-reference-targets
Target identifier: REF-TARGET001
Target name: synthetic_elevated_state

The numerical output is the model-estimated probability
for class 1 of the synthetic reference target.

Calibration status remains not_evaluated.

No clinical interpretation is permitted.

## 8. Failure Handling

- Incompatible schema rejection.
- Invalid feature order rejection.
- Invalid feature units and ranges rejection.
- Artifact integrity failure rejection.
- Unsupported model rejection.
- Invalid numerical output rejection.
- No automatic fallback.
- No automatic retry.

## 9. Integration Boundary

The inference result is an internal numerical result.

Canonical observation validation, canonical prediction
construction, model capability declaration and execution
receipt linkage are handled by the prediction provider
integration layer.

The existing mock provider remains unchanged.

## 10. Research Limitations

The trained reference models use synthetic data.

Successful inference does not establish:

- Real-world predictive validity.
- Empirical target validity.
- Clinical validity.
- Calibration quality.
- Actual upstream compatibility.
- Explanation correctness.

No held-out test predictive evaluation is performed
during this inference validation.

## 11. Validation Evidence

Generated reports:

- reports/modeling/reference_inference_report.json
- reports/modeling/reference_inference_report.md

Automated tests:

- tests/modeling/test_reference_inference.py

Validation fixtures contain newly constructed synthetic
numerical feature values and do not access the DS11
held-out test partition.
