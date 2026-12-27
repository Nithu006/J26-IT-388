# C4 Reference Explainability Experimental Protocol

## 1. Purpose

The explainability subsystem investigates the behavior
of independently trained synthetic reference models
through feature-level and modality-level attributions.

It uses the verified Phase 2 reference model registry
and standalone prediction architecture.

## 2. Model-Specific Experiments

| Model               | Explanation method       | Output space |
| ------------------- | ------------------------ | ------------ |
| Logistic Regression | Exact linear attribution | Log-odds     |
| Random Forest       | TreeSHAP                 | Probability  |
| XGBoost             | TreeSHAP                 | Raw margin   |
| MLP                 | Integrated Gradients     | Probability  |

These methods are proposed experimental configurations.
Their runtime compatibility must be verified separately.

## 3. Comparative Experiments

Model-agnostic SHAP and LIME are proposed for all four
reference models.

The comparative experiments explain positive-class
probability outputs.

LIME is evaluated as a local surrogate rather than
treated as an exact additive attribution method.

The complete proposed inventory contains twelve
model-method combinations.

## 4. Background Data

The background pool will contain 64 synthetic training
participants with at most one observation per participant.

All background observations must have at least one
available reference feature.

Selection must not use target labels, model confidence
or future information.

The same underlying selected observations are reused
across model-specific preprocessing profiles.

## 5. Evaluation Data

The evaluation pool will contain 32 synthetic validation
participants with at most one observation per participant.

Training background and validation evaluation participants
must remain disjoint.

The held-out predictive test partition is excluded.

## 6. Deterministic Sampling

The proposed sha256_rank_v1 policy uses the fixed seed,
partition, participant identifier and observation
identifier to construct deterministic ranking identities.

Participant selection and observation selection use
separate ranking domains.

Stable identifier-based tie-breaking is required.

Sampling without replacement is mandatory.

Insufficient eligible participants must produce an
explicit failure rather than silent policy modification.

## 7. Preprocessing

Reference explanations use the corresponding frozen
model preprocessing profile.

No preprocessing parameters are refitted.

Attributions in transformed feature space must retain
the original reference feature identity and availability.

## 8. Output Space Consistency

Log-odds, raw margins and probabilities represent
different explanation output spaces.

Raw attribution magnitudes must not be compared or
aggregated across incompatible output spaces.

Each explainer must verify its relationship to the
corresponding model output.

## 9. Missing Feature Handling

Partially available inputs may be explained under the
registered imputation policy.

Imputed feature contributions must be identified
separately from available feature contributions.

Imputed values do not constitute observed evidence.

All-missing inputs must not generate explanations.

## 10. Explanation Evaluation

Proposed evaluation dimensions include:

- Numerical additivity for additive methods.
- Completeness for Integrated Gradients.
- Local surrogate fidelity for LIME.
- Controlled feature perturbation analysis.
- Attribution repeatability.
- Top-k feature agreement.
- Rank correlation.
- Attribution dispersion across repeated stochastic runs.

Perturbation experiments may create synthetic feature
combinations that are not representative observations.

The initial numerical tolerances and LIME fidelity
reference thresholds are experimental design choices,
not empirically established clinical thresholds.

## 11. Modality Attribution

The attribution framework maintains separate text,
image and behavioral feature groups.

Signed contribution sums and absolute contribution
sums represent distinct interpretive quantities.

Modality aggregation must preserve the explanation
output space and missingness provenance.

## 12. Capability Declaration

The existing model capability and explanation contracts
remain unchanged at the protocol stage.

Exact linear attribution and Integrated Gradients
are experimental internal method identifiers.

Canonical support must be explicitly reviewed before
additional explanation methods are exposed.

No unverified explanation method may be advertised
as an operational provider capability.

## 13. Reproducibility

The protocol records:

- Registry release and digest.
- Feature and target schema identities.
- Background and evaluation sampling policies.
- Model-specific explanation methods.
- Output spaces and reference baselines.
- Numerical tolerances.
- Sampling budgets and stability seeds.

Phase 2 closure evidence is verified before Phase 3
experiments are initialized.

## 14. Research Boundaries

- Synthetic reference model behavior only.
- No assessment of real individuals.
- No causal inference claims.
- No clinical assessment.
- No held-out predictive test evaluation.
- No model replacement or retraining.
- No explanation fallback.
- No unverified capability claims.

## 15. Foundational Method References

Lundberg, S. M. and Lee, S.-I. (2017).
A Unified Approach to Interpreting Model Predictions.

Lundberg et al. (2020).
From Local Explanations to Global Understanding
with Explainable AI for Trees.

Ribeiro, M. T., Singh, S. and Guestrin, C. (2016).
Why Should I Trust You? Explaining the Predictions
of Any Classifier.

Sundararajan, M., Taly, A. and Yan, Q. (2017).
Axiomatic Attribution for Deep Networks.

## 16. Validation Evidence

Configuration:

configs/explainability/reference_explanation_protocol.json

Validator:

scripts/explainability/validate_reference_explanation_protocol.py

Automated tests:

tests/explainability/test_reference_explanation_protocol.py

Generated reports:

reports/explainability/reference_explanation_protocol_report.json

reports/explainability/reference_explanation_protocol_report.md

Protocol status:

PROPOSED_NOT_RUNTIME_VERIFIED
