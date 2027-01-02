# C4 Longitudinal Explanation Generation

- Status: PASS_WITH_LIMITATIONS
- Temporal coverage: NO_REPEATED_PARTICIPANTS
- Route count: 12
- Participant count: 32
- Repeated participant count: 0
- Singleton participant count: 32
- Observation count per route: 32
- Comparison count per route: 0
- Consecutive comparison count per route: 0
- Gapped comparison count per route: 0
- Total timeline points: 384
- Total route comparisons: 0

**No actual repeated-window comparison is available in this frozen sample.**
Timeline structure is validated, but longitudinal comparison evidence remains pending.

## Per-route descriptive results

Redistribution is half the sum of absolute modality-share changes; ranges from 0 to 1 when defined.
Counts repeat the same frozen pairs across routes; gapped comparisons are separate.

| Model | Method | Output space | Pairs | Consecutive | Gapped | Mean shift: consecutive | Mean shift: gapped | LIME both-endpoint passes |
|---|---|---|---:|---:|---:|---:|---:|---:|
| c4-reference-logistic | exact_linear_attribution | log_odds | 0 | 0 | 0 | N/A | N/A | N/A |
| c4-reference-random-forest | tree_shap | probability | 0 | 0 | 0 | N/A | N/A | N/A |
| c4-reference-xgboost | tree_shap | raw_margin | 0 | 0 | 0 | N/A | N/A | N/A |
| c4-reference-mlp | integrated_gradients | probability | 0 | 0 | 0 | N/A | N/A | N/A |
| c4-reference-logistic | kernel_shap | probability | 0 | 0 | 0 | N/A | N/A | N/A |
| c4-reference-logistic | lime | probability | 0 | 0 | 0 | N/A | N/A | 0 |
| c4-reference-random-forest | kernel_shap | probability | 0 | 0 | 0 | N/A | N/A | N/A |
| c4-reference-random-forest | lime | probability | 0 | 0 | 0 | N/A | N/A | 0 |
| c4-reference-xgboost | kernel_shap | probability | 0 | 0 | 0 | N/A | N/A | N/A |
| c4-reference-xgboost | lime | probability | 0 | 0 | 0 | N/A | N/A | 0 |
| c4-reference-mlp | kernel_shap | probability | 0 | 0 | 0 | N/A | N/A | N/A |
| c4-reference-mlp | lime | probability | 0 | 0 | 0 | N/A | N/A | 0 |

## Validation

- artifact integrity: PASS
- source report linkage: PASS
- participant alignment: PASS
- window order: PASS
- transition gap accounting: NOT_EVALUATED
- signed delta conservation: NOT_EVALUATED
- share redistribution: NOT_EVALUATED
- missing feature provenance: PASS
- source output preservation: PASS
- deterministic reconstruction: PASS
- source preservation: PASS
- artifact preservation: PASS

## Limitations

- Synthetic frozen validation sample; not necessarily complete participant trajectories.
- Window ordinals are derived from DS11 IDs, not verified calendar timestamps.
- Adjacent available observations can have gaps. No missing windows were reconstructed.
- All route comparison counts repeat the same participant-window pairs; not independent samples.
- Attribution changes describe model explanations, not causal or clinical changes.
- Output spaces are kept separate; LIME reconstructed outputs are local surrogate values.
- LIME fidelity failures are retained; both-endpoint fidelity is reported separately.
- No held-out test evaluation, new training, new inference, or clinical validation.
