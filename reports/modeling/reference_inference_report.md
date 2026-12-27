# C4 Reference Inference Validation

- Status: PASS_WITH_LIMITATIONS
- Interface: reference-inference-v1.0.0
- Registry digest: `82b51cbd30d0b830d9312d9b04f2c54716eb91776d99007c9d0086274cd25cb5`
- Selected model: c4-reference-logistic
- Selection status: PROVISIONAL

## Synthetic fixture inference

| Model | Complete input | Partial input | All-missing input | Status |
|---|---:|---:|---|---|
| c4-reference-logistic | 0.410825 | 0.379637 | insufficient_input | PASS |
| c4-reference-random-forest | 0.462844 | 0.451187 | insufficient_input | PASS |
| c4-reference-xgboost | 0.523530 | 0.520859 | insufficient_input | PASS |
| c4-reference-mlp | 0.224000 | 0.212067 | insufficient_input | PASS |

## Validation findings

- Registry preservation: PASS
- Deterministic inference: PASS
- Input preservation: PASS
- Incompatible schema rejection: PASS
- Training-only preprocessing reuse: PASS
- All-missing input rejection: PASS

## Research boundaries

- Genuine trained-model inference was executed.
- Input records are synthetic numerical fixtures.
- No additional model training.
- No held-out test predictive evaluation.
- No clinical assessment.
- No automatic model fallback.
- No canonical provider integration yet.
- No actual explanation generation yet.
- Fixture probabilities are not performance metrics.
