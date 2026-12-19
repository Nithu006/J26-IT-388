# Component 4 - Mock Prediction Provider

## 1. Document Information

- Project: J26-IT-388
- Component: C4
- Phase: 1.2
- Step: 8
- Implementation version: 1.0.0
- Development strategy: Standalone-first
- Implementation verification: Pending local execution

## 2. Purpose

The mock prediction provider enables independent
development and technical testing of Component 4
without requiring a trained upstream model.

It implements the PredictionProvider interface
introduced in Phase 1.2 Step 7.

## 3. Implementation Files

| File                                 | Responsibility                   |
| ------------------------------------ | -------------------------------- |
| mock_prediction_config.json          | Simulation configuration         |
| mock_prediction_provider.py          | Concrete provider implementation |
| validate_mock_prediction_provider.py | Integration validation           |
| test_mock_prediction_provider.py     | Automated regression tests       |

## 4. Architecture

Canonical Observation
-> Canonical Feature Set
-> PredictionRequest
-> execute_prediction()
-> MockPredictionProvider
-> PredictionResponse

The existing execution boundary validates requests,
provider availability, canonical responses and model
alignment.

No automatic fallback is performed.

## 5. Simulation Strategy

The provider supports six controlled scenarios:

- Gradual increase
- Gradual decrease
- Stable low
- Sudden increase and recovery
- Fluctuating
- Persistent elevated

Each scenario contains six configured synthetic scores.

Scenario selection and sequence index are explicit
constructor parameters.

Sequence indices are zero-based.

No hidden sequence counter is used to select scores.

## 6. Missing Input Policy

The provider uses feature availability to determine
whether sufficient input exists for simulation.

The default minimum available feature count is one.

This threshold is a software testing policy and not
a clinically validated model requirement.

Missing feature values remain null.

Available numerical zero values remain valid.

Insufficient input produces:

- prediction_status: insufficient_input
- prediction_generated_at: null
- score value: null
- failure_reason: insufficient_features

## 7. Deterministic Execution

Identical requests and simulation configurations
produce identical canonical prediction records.

Prediction identifiers are derived from SHA-256
digests of the configuration, scenario, sequence
position, observation and feature set.

Request identifiers are preserved separately.

Generated timestamps are logical simulation timestamps
equal to feature generation time plus one second.

These timestamps do not represent measured inference
latency or actual execution time.

## 8. Model Capability

The provider declares:

- Model family: simulated
- Prediction origin: simulated
- Source component: C4
- Trained model: false
- Feature metadata available: true
- Trained model object available: false
- Model prediction callable available: false
- Preprocessing available: false
- Background data available: false
- Reference data available: false
- Supported explanation methods: empty

The provider method itself is not an explainable
trained-model prediction callable.

Actual SHAP and LIME eligibility is not established.

## 9. Execution Mode

Supported execution mode:

- standalone

Hybrid and integrated requests are rejected.

Unavailable providers raise an explicit error.

No retry, fallback or upstream network request
is performed.

## 10. PP2 Research Relevance

The provider supports controlled testing of:

- Multimodal feature availability
- Missing feature handling
- Longitudinal simulation scenarios
- Multilingual presentation inputs
- Evidence-grounded decision support interfaces
- Prediction provenance preservation

It does not implement the actual research models
or establish research effectiveness.

## 11. Research Integrity

The provider generates simulated normalized scores.

Scores are not calculated from participant feature
values and are not clinical probabilities.

The provider does not establish:

- Prediction accuracy
- Clinical validity
- Model calibration
- Actual feature importance
- Actual modality contribution
- SHAP or LIME fidelity
- Real-world generalization

All output records retain synthetic provenance.

## 12. Validation

Validation commands:

    python scripts/architecture/validate_mock_prediction_provider.py

    python -m pytest tests/architecture/test_mock_prediction_provider.py -v

    python -m pytest tests/dataset tests/architecture -v

    python scripts/dataset/validate_dataset_quality.py

Actual results must be recorded after local execution.

### Verified Implementation Results

- Mock provider validation: PASSED
- Configured scenarios validated: 6
- Configured scenario positions validated: 36
- Deterministic execution: PASSED
- Partial input handling: PASSED
- Insufficient input handling: PASSED
- Input preservation: PASSED
- Actual explanation eligibility: 0
- Previous regression baseline: 438 tests
- Net increase in automated tests: 99
- Cumulative regression tests: 537/537 passed
- Cumulative test duration: 48.96 seconds
- Implementation status: COMPLETED

The provider remains a synthetic simulation
component and does not execute a trained model.

## 13. Limitations

The provider supports controlled simulation only.

Scenario assignment is not automatically derived
from DS06 or DS10.

Scenario and sequence selection are not stored as
dedicated fields in the current prediction contract.

The caller must preserve experiment configuration
and scenario assignments separately.

Longitudinal experiments require distinct observation
windows and compatible prediction records.

The provider does not train or execute a model.

## 14. Next Step

Phase 1.2 Step 9 - External Adapter Interfaces.
