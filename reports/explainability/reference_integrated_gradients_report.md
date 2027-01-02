# C4 Integrated Gradients Validation

- Status: PASS_WITH_LIMITATIONS
- Model: c4-reference-mlp
- Method: integrated_gradients
- Output space: probability
- Registry digest: `82b51cbd30d0b830d9312d9b04f2c54716eb91776d99007c9d0086274cd25cb5`

## Numerical results

| Measure | Value |
|---|---:|
| Background observations | 64 |
| Baseline probability | 0.5095294475 |
| Explanations | 32 |
| Feature attributions | 384 |
| Imputed feature attributions | 88 |
| Maximum completeness error | 0.0009781676 |
| Mean completeness error | 0.0004331815 |
| Completeness tolerance | 0.001 |

## Integration resolution

| Intervals | Accepted observations |
|---:|---:|
| 256 | 8 |
| 512 | 10 |
| 1024 | 9 |
| 2048 | 4 |
| 4096 | 1 |

## Protocol amendment

- Original maximum: 2048 intervals.
- Amended maximum: 4096 intervals.
- Amendment made after validation diagnostic.
- Completeness tolerance unchanged: 0.001.
- Original experimental protocol preserved.

## Validation findings

- Artifact integrity: PASS
- Numerical completeness: PASS
- Deterministic reproduction: PASS
- Feature provenance: PASS
- Source preservation: PASS
- Artifact preservation: PASS

## Research limitations

- Synthetic reference-model experiment.
- Attributions depend on the selected training background baseline.
- Numerical integration is approximate.
- Completeness does not establish individual attribution stability.
- No causal or clinical interpretation.
- No held-out test predictive evaluation.
- Canonical explanation integration is pending.
