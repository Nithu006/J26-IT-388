# C4 Model-Agnostic Explanation Validation

- Status: PASS_WITH_LIMITATIONS
- Total explanations: 256
- Total feature attributions: 3072
- LIME fidelity reference met: 22
- LIME fidelity reference not met: 106

## Model-method results

| Model | Method | Explanations | Mean error | Maximum error | Mean local R2 | LIME reference met |
|---|---|---:|---:|---:|---:|---:|
| c4-reference-logistic | kernel_shap | 32 | 2.7823338e-17 | 2.220446e-16 | N/A | N/A |
| c4-reference-logistic | lime | 32 | 0.046067597 | 0.080283092 | 0.817797 | 10 |
| c4-reference-random-forest | kernel_shap | 32 | 1.0625181e-17 | 6.9388939e-17 | N/A | N/A |
| c4-reference-random-forest | lime | 32 | 0.070546181 | 0.15798424 | 0.792044 | 8 |
| c4-reference-xgboost | kernel_shap | 32 | 1.5612511e-17 | 1.110223e-16 | N/A | N/A |
| c4-reference-xgboost | lime | 32 | 0.071099365 | 0.22843835 | 0.718428 | 4 |
| c4-reference-mlp | kernel_shap | 32 | 2.1358092e-16 | 1.4988011e-15 | N/A | N/A |
| c4-reference-mlp | lime | 32 | 0.16089572 | 0.62210513 | 0.401509 | 0 |

Kernel SHAP error is absolute additive reconstruction error.
LIME error is absolute surrogate-versus-original probability error.
These error measures are not equivalent explanation-quality metrics.

## Verification

- Every explanation numerically validated.
- Original model probabilities reproduced for all observations.
- Seeded explanation replay: one observation for each of eight routes.
- Source and artifact preservation: PASS.

## Limitations

- Synthetic experiment; no clinical or real-world validation.
- Kernel SHAP uses a finite coalition sampling budget.
- LIME fits approximate local surrogate models; low-fidelity results are retained.
- LIME contributions and SHAP values have different baseline semantics.
- Seeded replay checks one observation per model and method, not all explanations.
- Multi-seed stability evaluation is pending.
