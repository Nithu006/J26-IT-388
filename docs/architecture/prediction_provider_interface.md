# Component 4 - Prediction Provider Interface

## Document Information

- Project ID: J26-IT-388
- Component: C4
- Phase: 1.2
- Step: 7
- Interface version: prediction-provider-v1.0.0
- Development strategy: standalone-first

## 1. Purpose

The Prediction Provider Interface defines a common
execution boundary for different prediction sources.

It enables Component 4 to consume standardized
prediction and model capability records without
depending directly on a specific prediction model.

## 2. Research Relevance

The interface supports:

- Independent reference model experimentation.
- Reproducible prediction source identification.
- Multimodal feature traceability.
- Model-specific explanation eligibility.
- Longitudinal prediction compatibility.
- Future external Component 3 integration.

The interface is an engineering foundation.
Scientific effectiveness must be demonstrated
through subsequent experiments.

## 3. Implementation Files

- scripts/architecture/prediction_provider.py
- scripts/architecture/validate_prediction_provider.py
- tests/architecture/test_prediction_provider.py
- docs/architecture/prediction_provider_interface.md

## 4. Provider Abstraction

PredictionProvider is an abstract base class.

Every concrete provider must implement:

- describe()
- is_available()
- predict(request)

The abstraction separates the consuming application
from concrete prediction implementations.

## 5. Planned Provider Types

### Mock Prediction Provider

Produces explicitly simulated prediction outputs.

Implementation is planned for Phase 1.2 Step 8.

### Reference Model Provider

Executes an independently trained experimental model.

Implementation is planned during the reference model
development phase.

### External Prediction Provider

Obtains predictions from the external Component 3
implementation.

Actual integration depends on compatible external
resources and verified interfaces.

## 6. Provider Descriptor

ProviderDescriptor contains:

- provider_id
- provider_version
- prediction_origin
- supported_execution_modes

The descriptor represents declared provider metadata.

It does not prove that model resources are available
or that a model was executed.

Provider version and model version are distinct
metadata concepts.

## 7. Prediction Request

PredictionRequest contains:

- request_id
- execution_mode
- observation
- feature_set

Observation and feature records must satisfy their
existing canonical contracts.

The request identifier correlates one request with
its corresponding response.

Global request identifier uniqueness is not enforced
by this interface.

## 8. Prediction Response

PredictionResponse contains:

- request_id
- provider_id
- prediction
- model_capability

The response must preserve the request identifier
and selected provider identity.

Prediction and model capability records must satisfy
their existing canonical contracts.

## 9. Execution Modes

Supported execution modes:

- standalone
- hybrid
- integrated

External model providers cannot declare standalone mode.

Simulated and reference model providers cannot declare
integrated mode.

The current standalone prediction contract requires
synthetic observation data.

Integrated mode requires external observation and
feature metadata without simulated feature extraction.

Hybrid mode does not authorize automatic fallback.

These rules will be reviewed before authorized
real-data standalone inference is introduced.

## 10. Request Validation

Request validation checks:

- Request type and identifier.
- Provider descriptor validity.
- Execution mode compatibility.
- Observation and feature contract validity.
- Data origin restrictions.
- Integrated-mode extraction restrictions.

All-missing feature sets may be accepted as requests.

Providers must return an appropriate unavailable
prediction when prediction generation is unsupported.

## 11. Response Validation

Response validation checks:

- Response type.
- Request identity.
- Provider identity.
- Canonical prediction validity.
- Model capability validity.
- Prediction origin.
- Execution mode.
- Model identity and version.
- Declared feature and preprocessing alignment.
- Supported score semantics.

Model alignment validation is reused from the
existing explanation contract implementation.

## 12. Execution Lifecycle

The execute_prediction function:

1. Validates the provider descriptor.
2. Creates a defensive request snapshot.
3. Validates the request.
4. Checks provider availability.
5. Executes the selected provider once.
6. Checks for persistent request mutation.
7. Validates the returned response.
8. Returns a defensive response copy.

No automatic provider selection or retry is performed.

## 13. Error Handling

Provider exceptions:

- PredictionProviderError
- ProviderConfigurationError
- InvalidPredictionRequestError
- ProviderUnavailableError
- ProviderExecutionError
- InvalidPredictionResponseError

Execution-boundary exceptions are distinct from
valid canonical prediction records with failed
or insufficient_input statuses.

Unexpected provider execution errors are wrapped
as ProviderExecutionError.

Explicit provider exceptions are preserved.

## 14. Input Preservation

Defensive copies protect the caller's ordinary
JSON-compatible request records from direct
provider-side modification.

A provider request that remains modified after
execution is rejected.

Returned response records are copied to prevent
subsequent modification through provider references.

This is not a security sandbox or proof of actual
model input consumption.

## 15. No Silent Fallback

The execution boundary accepts exactly one
selected provider.

It does not select an alternative provider when
availability or execution checks fail.

Future provider selection and fallback policy
must be implemented explicitly in the integration
gateway and execution mode management steps.

## 16. Validation Fixture Provider

ValidationFixtureProvider is implemented in:

scripts/architecture/validate_prediction_provider.py

It returns existing synthetic prediction and
model capability examples.

It is intended only for interface validation.

It does not calculate a prediction score, execute
a trained model or provide actual attributions.

The production mock provider remains a future task.

## 17. Validation

Run:

python scripts/architecture/validate_prediction_provider.py

python -m pytest tests/architecture/test_prediction_provider.py -v

python -m pytest tests/architecture -v

python -m pytest tests/dataset tests/architecture -v

Record actual verification results after execution.

## 18. Research Integrity

- Simulated predictions remain explicitly identified.
- Provider metadata does not establish runtime access.
- Structural external fixtures are not actual integration.
- No actual model attribution is generated.
- No clinical assessment is performed.
- Clinical validity has not been established.

## 19. Limitations

The current interface does not implement:

- Production mock prediction generation.
- Trained reference model execution.
- External Component 3 API communication.
- Runtime explanation resource verification.
- Provider discovery or automatic selection.
- Timeout enforcement or cancellation.
- Retry management.
- Persistent request tracking.
- Concurrent or asynchronous execution.
- Runtime model artifact verification.
- Scientific explanation evaluation.

The interface validates metadata consistency but
does not independently verify source authenticity,
model execution or actual consumed model inputs.

## 20. Next Step

Phase 1.2 Step 8 - Mock Prediction Provider.
