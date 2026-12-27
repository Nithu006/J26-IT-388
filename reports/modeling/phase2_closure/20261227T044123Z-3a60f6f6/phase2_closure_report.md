# C4 Phase 2 Closure Report

- Run ID: 20261227T044123Z-3a60f6f6
- Version: phase2-closure-v1.0.0
- Status: PASS_WITH_LIMITATIONS

## Validation commands

| Validation | Status |
|---|---|
| reference_inference | PASS |
| reference_provider | PASS |
| regression | PASS |
| dataset_quality | PASS |

## Regression results

- Total tests: 2049
- Passed: 2049
- Failed: 0
- Errors: 0
- Skipped: 0

## Dataset quality audit

- Total checks: 16
- Passed: 9
- Failed: 0
- Warnings: 1
- Not evaluated: 6

## Reference modeling

- Registered models: 4
- Canonical providers: 5
- Cross-validated reference cases: 12
- Canonical trained-model executions: 8
- Insufficient-input results: 4
- Selected model: c4-reference-logistic
- Selection status: PROVISIONAL
- Registry preservation: PASS
- Source preservation: PASS
- Registry digest: `82b51cbd30d0b830d9312d9b04f2c54716eb91776d99007c9d0086274cd25cb5`
- Source digest: `9b5346698b7960ef52694568b5d16f9471b5a1d973add9e474a1f1843b58a55c`

## Research limitations

- Synthetic research data only.
- No clinical validation or assessment.
- No held-out predictive test evaluation.
- No actual upstream compatibility claim.
- No runtime explanation verification.
- No real-world generalization claim.

## Next phase

Phase 3: synthetic explainability research.

Phase 2 is closed with documented limitations.

## Evidence integrity

| File | SHA-256 |
|---|---|
| dataset_quality.log | `a9d13b257b1c634e3c1db5ed3eb8d14868d8438bdd9cda0a5fbb52ee37dd9147` |
| reference_inference.log | `47bb41ae8c0293796b32f29a54db4136ac6fb387f6311c4b28125d8f6b9ebf32` |
| reference_inference_report.json | `6761a9481bde5763563ac09e85b92bf0f8c126a561805a7e25c37d36f4dac1dc` |
| reference_prediction_provider_report.json | `b6a3fbc04849fd1c2124bd2d95ea21a0cbc3ad9106286f5125c9fa6249dac54d` |
| reference_provider.log | `a945ea25910de43f0b3954567d2ee7f5510c329a3614cf9119b5da756267e57a` |
| regression.log | `b1b65a08f5ae905870e43c5cdee34a485298f591823f3760426f92a5d3267d26` |
| regression.xml | `9860f4721aa2698c46d02f24a6b33768f2f91dcdc03e2c907a3675e767216e15` |
