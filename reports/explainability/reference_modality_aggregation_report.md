# C4 Multimodal Attribution Aggregation

- Status: PASS_WITH_LIMITATIONS
- Model-method routes: 12
- Source explanations: 384
- Source feature attributions: 4608
- Modality records: 1152
- Zero-total-mass explanations: 0
- Maximum reconstruction error: 4.4408920985e-16

## Source verification

- reference_linear_attributions: PASS_WITH_LIMITATIONS; report linkage: declared_digest_verified
- reference_tree_shap: PASS_WITH_LIMITATIONS; report linkage: declared_digest_verified
- reference_integrated_gradients: PASS_WITH_LIMITATIONS; report linkage: declared_digest_verified
- reference_model_agnostic: PASS_WITH_LIMITATIONS; report linkage: declared_digest_verified

## Mean modality shares within each route

Shares are proportions of absolute attribution mass, not signed effects.
No numerical outputs are pooled across different explanation routes.

| Model | Method | Output space | Text | Image | Behavior |
|---|---|---|---:|---:|---:|
| c4-reference-logistic | exact_linear_attribution | log_odds | 0.361435 | 0.168262 | 0.470303 |
| c4-reference-random-forest | tree_shap | probability | 0.406890 | 0.129508 | 0.463602 |
| c4-reference-xgboost | tree_shap | raw_margin | 0.374439 | 0.175063 | 0.450498 |
| c4-reference-mlp | integrated_gradients | probability | 0.381955 | 0.269298 | 0.348747 |
| c4-reference-logistic | kernel_shap | probability | 0.363540 | 0.157893 | 0.478568 |
| c4-reference-logistic | lime | probability | 0.363336 | 0.167952 | 0.468712 |
| c4-reference-random-forest | kernel_shap | probability | 0.406969 | 0.130380 | 0.462651 |
| c4-reference-random-forest | lime | probability | 0.407829 | 0.155108 | 0.437063 |
| c4-reference-xgboost | kernel_shap | probability | 0.367360 | 0.171012 | 0.461628 |
| c4-reference-xgboost | lime | probability | 0.369776 | 0.186231 | 0.443992 |
| c4-reference-mlp | kernel_shap | probability | 0.354584 | 0.232005 | 0.413411 |
| c4-reference-mlp | lime | probability | 0.351356 | 0.196402 | 0.452242 |

## LIME fidelity-passed subset

All LIME records remain in the main summary. The following describes only records meeting both fidelity references.

| Model | Count with defined share | Text | Image | Behavior |
|---|---:|---:|---:|---:|
| c4-reference-logistic | 10 | 0.358010 | 0.117118 | 0.524872 |
| c4-reference-random-forest | 8 | 0.388186 | 0.158802 | 0.453013 |
| c4-reference-xgboost | 4 | 0.325397 | 0.205404 | 0.469199 |
| c4-reference-mlp | 0 | N/A | N/A | N/A |

## Validation

- Signed and absolute attribution conservation: PASS
- Normalized attribution share and missing-feature provenance: PASS
- Source output reconstruction preserved: PASS
- Full aggregation reproduction: PASS
- Source and artifact preservation: PASS

## Limitations

- Synthetic numerical explanation experiment only.
- Grouping features does not produce game-theoretic group Shapley values.
- Normalized shares are descriptive attribution proportions, not probabilities or causal effects.
- Different output spaces and method-specific baseline semantics are not pooled.
- Imputed input contributions are retained but are not observed evidence.
- LIME fidelity failures remain present in all-observation summaries.
- Dominance counts include ties and need not sum to the number of observations.
- No new predictive evaluation, explanation generation or clinical validation.
