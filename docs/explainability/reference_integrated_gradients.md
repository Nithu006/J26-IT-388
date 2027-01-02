# C4 Reference Integrated Gradients

## 1. Purpose

The Integrated Gradients module provides actual gradient-based
feature attribution for the trained C4 MLP reference model.

It extends the Component 4 standalone explainability pipeline
with nonlinear neural network explanation capabilities.

## 2. Implementation Identity

- Interface: reference-integrated-gradients-v1.0.0
- Method: integrated_gradients
- Model: c4-reference-mlp
- Dataset: DS11
- Data origin: synthetic
- Execution mode: standalone
- Positive class: 1
- Output space: probability
- Input space: preprocessed numerical features

## 3. Architecture

The module uses the existing verified explanation model interface
to access the trained MLP and its analytical input gradients.

Execution flow:

Frozen model registry
-> Verified explanation model interface
-> Frozen explanation samples
-> Training background baseline
-> Baseline-to-observation integration path
-> Analytical probability gradients
-> Numerical gradient integration
-> Feature attributions
-> Completeness validation
-> Versioned explanation artifact

The module does not train a replacement model or refit
preprocessing parameters.

## 4. Baseline Construction

The baseline is the feature-wise arithmetic mean of the
64 preprocessed training background observations.

The baseline output is the trained MLP probability evaluated
at that mean input.

The baseline probability is not defined as the mean of the
individual background observation probabilities.

No validation or test observations are used to construct
the reference baseline.

## 5. Numerical Integration

Integrated Gradients is approximated using the composite
trapezoidal rule along a straight-line path between the
reference baseline and the evaluation observation.

The initial integration resolution is 256 intervals.

The permitted adaptive resolution sequence is:

- 256 intervals
- 512 intervals
- 1024 intervals
- 2048 intervals

Each resolution uses one more gradient evaluation point
than its number of integration intervals.

The integration process terminates when the predefined
absolute completeness tolerance is satisfied.

Failure at the maximum resolution causes experiment failure.

## 6. Completeness

The reconstructed output is calculated as the baseline output
plus the sum of all feature attributions.

The signed completeness residual is:

    model_output - reconstructed_output

The accepted absolute completeness tolerance is 0.001.

Completeness establishes approximate numerical reconstruction
of the explained output difference.

It does not independently establish individual attribution
stability, causal validity, or explanation usefulness.

## 7. Feature Provenance

Each attribution retains:

- Feature identity and order.
- Original synthetic value when available.
- Preprocessed feature value.
- Reference baseline feature value.
- Signed attribution value.
- Absolute attribution magnitude.
- Attribution direction.
- Source value availability.
- Imputation status.
- Input provenance.

An imputed feature may receive a nonzero attribution because
the trained model uses the imputed numerical input.

Such an attribution does not establish that the missing
source feature was observed.

## 8. Validation

Validation covers:

- Artifact digest integrity.
- Verified MLP identity.
- Previously validated analytical gradients.
- Numerical completeness.
- Adaptive integration history.
- Feature ordering.
- Feature availability and imputation provenance.
- Deterministic experiment reproduction.
- Registry and sample preservation.
- Stored artifact preservation.

Analytical linear and nonlinear fixtures are included in
the automated test suite.

## 9. Generated Assets

Artifact:

artifacts/explainability/reference_integrated_gradients/
v1.0.0/attributions.json

Reports:

- reports/explainability/reference_integrated_gradients_report.json
- reports/explainability/reference_integrated_gradients_report.md

## 10. Research Scope and Limitations

The experiment explains predictions made by a genuinely
trained reference MLP using synthetic numerical inputs.

It does not constitute clinical assessment or real-world
validation.

The module does not perform:

- New model training.
- Preprocessing refitting.
- Held-out test predictive evaluation.
- Clinical inference.
- Actual upstream component integration.
- Canonical explanation contract publication.

Attributions are dependent on the selected reference baseline.

Numerical completeness is not equivalent to causal explanation,
per-feature convergence, robustness, or clinical validity.

Raw attributions from different output spaces must not
be compared without accounting for their semantics.

## 11. Research Reference

Sundararajan, M., Taly, A., and Yan, Q. (2017).
Axiomatic Attribution for Deep Networks.

Proceedings of the 34th International Conference on
Machine Learning, PMLR 70, 3319-3328.

https://proceedings.mlr.press/v70/sundararajan17a.html
