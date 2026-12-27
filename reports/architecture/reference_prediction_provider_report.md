# C4 Reference Prediction Provider Validation

- Status: PASS_WITH_LIMITATIONS
- Interface: reference-prediction-provider-v1.0.0
- Registry digest: `82b51cbd30d0b830d9312d9b04f2c54716eb91776d99007c9d0086274cd25cb5`
- Active mode: standalone
- Registered providers: 5
- Reference providers: 4
- Mock providers: 1

## Canonical execution results

| Model | Complete probability | Partial probability | All-missing status |
|---|---:|---:|---|
| c4-reference-logistic | 0.410825 | 0.379637 | insufficient_input |
| c4-reference-random-forest | 0.462844 | 0.451187 | insufficient_input |
| c4-reference-xgboost | 0.523530 | 0.520859 | insufficient_input |
| c4-reference-mlp | 0.224000 | 0.212067 | insufficient_input |

## Validation findings

- Canonical reference cases: 12
- Canonical trained-model executions: 8
- Insufficient-input results: 4
- Numerical inference equivalence: PASS
- Prediction and capability alignment: PASS
- Gateway receipt linkage: PASS
- Mode execution context linkage: PASS
- Mock provider preservation: PASS
- Registry preservation: PASS
- Upstream dependency state preservation: PASS
- Automatic fallback: disabled
- Automatic retry: disabled

## Research limitations

- Synthetic contract fixtures only.
- No new model training.
- No held-out test predictive evaluation.
- No actual upstream integration verification.
- No runtime explanation verification.
- No clinical assessment.
- Logical timestamps are not latency measurements.
