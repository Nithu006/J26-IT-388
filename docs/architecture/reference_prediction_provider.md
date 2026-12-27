# C4 Reference Prediction Provider

## 1. Purpose

The reference prediction provider connects the verified
DS11 reference inference engine to the existing canonical
prediction provider interface.

It enables Component 4 to perform trained-model inference
without requiring execution of upstream components C1,
C2 or C3.

## 2. Interface

Interface version:
reference-prediction-provider-v1.0.0

Provider version: 1.0.0

Prediction origin: reference_model

Source component: C4

Supported execution mode: standalone

## 3. Provider Inventory

| Provider ID                         | Model ID                   | Model family   |
| ----------------------------------- | -------------------------- | -------------- |
| c4-reference-logistic-provider      | c4-reference-logistic      | linear         |
| c4-reference-random-forest-provider | c4-reference-random-forest | tree           |
| c4-reference-xgboost-provider       | c4-reference-xgboost       | tree           |
| c4-reference-mlp-provider           | c4-reference-mlp           | neural_network |

Each provider is bound to a specific verified model.

Default construction resolves the provisional model
selection recorded in the verified registry.

Alternative models require explicit provider selection.

The existing mock prediction provider is preserved.

## 4. Execution Flow

1. Receive a canonical PredictionRequest.
2. Validate the observation and feature contracts.
3. Enforce synthetic standalone input requirements.
4. Validate reference feature compatibility.
5. Execute the verified reference inference engine.
6. Construct the canonical prediction record.
7. Construct the model capability record.
8. Validate prediction and capability alignment.
9. Return the gateway execution receipt.
10. Link the receipt to the execution mode context.

## 5. Feature Compatibility

Reference feature schema:

- ID: c4-reference-features
- Version: 1.0.0
- Feature count: 12

The Phase 1 six-feature demonstration schema is not
compatible with the trained reference models.

The provider does not automatically convert or substitute
demonstration features.

Feature ordering, modality, numeric range and unit
compatibility are enforced.

## 6. Missing Input Handling

Complete and partial inputs are processed using the
registered reference preprocessing profile.

Original feature availability is preserved.

All-missing inputs produce insufficient_input with a
null probability.

A provider may successfully process an insufficient-input
request without executing numerical model inference.

## 7. Prediction and Target Semantics

Target schema: c4-reference-targets

Target identifier: REF-TARGET001

Target name: synthetic_elevated_state

Score semantics: probability

Calibration status: not_evaluated

Uncertainty status: not_estimated

The prediction is a synthetic reference target probability,
not a clinical assessment.

## 8. Identity and Provenance

Prediction and capability identifiers are deterministically
constructed using verified model and registry identity.

Prediction identity also incorporates the request records,
execution mode and numerical inference result.

Gateway receipts retain canonical request and response
digests.

Mode execution contexts reference the corresponding
gateway receipt identifiers.

Prediction timestamps are deterministic logical benchmark
timestamps rather than measured wall-clock inference
timestamps.

## 9. Availability and Artifact Lifecycle

The provider initializes a verified in-memory reference
inference engine.

Availability refers to that initialized engine.

Artifacts are verified during initialization and loaded
from trusted local registry bytes.

The provider does not automatically reload an artifact
that changes on disk.

A new initialization is required to establish a new
verified artifact snapshot.

## 10. Explanation Capability Boundary

Feature metadata and registered preprocessing information
are available.

Explainer-specific prediction callables, model-object
interfaces, background data and reference data have not
yet been exposed or verified.

Supported explanation methods remain empty.

Capability verification status remains
not_runtime_verified.

Successful trained-model inference does not establish
explanation correctness.

## 11. Standalone Independence

No external dependency is required by the reference
prediction providers.

The existing IntegrationGateway and ExecutionModeManager
implementations are reused without modification.

Automatic mode transition, model substitution, fallback
and retry remain disabled.

Hybrid and integrated execution are not enabled for the
reference providers in this implementation.

## 12. Execution Accounting

execution_count records successfully processed provider
requests, including insufficient-input outcomes.

trained_model_execution_count records successful numerical
model executions performed by the provider.

These counters are internal instrumentation. They are
not new fields in the canonical prediction contract.

## 13. Research Boundaries

- Synthetic contract fixtures only.
- No assessment of real participants.
- No new model training.
- No preprocessing refitting.
- No held-out test predictive evaluation.
- No actual upstream integration verification.
- No actual explanation generation.
- No clinical assessment.

## 14. Validation Evidence

Validation script:

scripts/architecture/validate_reference_prediction_provider.py

Automated tests:

tests/architecture/test_reference_prediction_provider.py

Generated reports:

- reports/architecture/reference_prediction_provider_report.json
- reports/architecture/reference_prediction_provider_report.md
