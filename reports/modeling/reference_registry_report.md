# C4 Reference Model Registry Validation

- Release: 1.0.0
- Dataset: DS11
- Status: PASS_WITH_LIMITATIONS
- Registry digest: `82b51cbd30d0b830d9312d9b04f2c54716eb91776d99007c9d0086274cd25cb5`

## Validation results

| Check | Status |
|---|---|
| registry_integrity | PASS |
| artifact_integrity | PASS |
| provenance_linkage | PASS |
| runtime_compatibility | PASS |
| explicit_model_resolution | PASS |
| registry_preservation | PASS |
| offline_resolution | PASS |

## Model inventory

| Model | Version | Format | Profile | Resolution |
|---|---|---|---|---|
| c4-reference-logistic | 1.0.0 | json_parameters | logistic_regression | PASS |
| c4-reference-random-forest | 1.0.0 | joblib | random_forest | PASS |
| c4-reference-xgboost | 1.0.0 | ubjson | random_forest | PASS |
| c4-reference-mlp | 1.0.0 | joblib | logistic_regression | PASS |

## Artifact inventory

- Registered models: 4
- Registered files: 28
- Registered file bytes: 1413523

## Provisional selection

- Model: c4-reference-logistic
- Model version: 1.0.0
- Selection status: PROVISIONAL

## Research and security boundaries

- Synthetic reference models only.
- Automatic model fallback disabled.
- No model training or prediction execution.
- No test predictive evaluation.
- No clinical assessment.
- No model deserialization during registry validation.
- Integrity hashes do not establish external authenticity.
- Joblib files must originate from a trusted local source.

## Report integrity

- Report digest: `2de489cefdd934278cdb76b1b0821e3e60ff7258cc7289eb75a75d6b3b0e215d`
