# Canonical Prediction Contract

Project ID: J26-IT-388
Component: C4
Phase: 1.2
Step: 4
Contract version: prediction-v1.0.0

## 1. Purpose

Define a common prediction representation
for independent Component 4 development
and future external integration.

The contract connects prediction results
to validated observation and feature
contracts.

## 2. Contract Files

Schema:

contracts/schemas/prediction.schema.json

Example:

contracts/examples/prediction.example.json

## 3. Prediction Status

Supported statuses:

- generated
- insufficient_input
- failed

Generated predictions require finite
numeric scores and a generation timestamp.

Unavailable predictions require null
scores and a null generation timestamp.

Failure reasons must match the
prediction status.

Missing predictions must not be
represented as zero-valued predictions.

## 4. Prediction Origin

Supported origins:

- simulated
- reference_model
- external_model

Simulated predictions require synthetic
data and must not claim trained models.

Reference models originate from C4.

External prediction models originate
from C3 under the current architecture.

Model-origin predictions require
declared trained model and preprocessing
metadata.

Declared metadata does not prove
actual model execution.

## 5. Execution Modes

Supported modes:

- standalone
- hybrid
- integrated

Standalone mode uses synthetic
observations and does not permit
external prediction models.

Hybrid mode permits explicitly declared
local or external model metadata.

Integrated mode requires external
observation and feature provenance
and an external prediction model.

Integrated mode cannot use simulated
feature values.

These are record validation policies.

Runtime provider selection and
fallback enforcement are implemented
in later architecture steps.

## 6. Target Definitions

Each prediction contains:

- Target schema identifier
- Target schema version
- One or more target scores

Each target score contains a target
identifier, target name and score semantics.

Target identifiers and names must
be unique within a prediction.

The example target is provisional
and intended for contract testing.

Approved target taxonomy mapping
and target definition registry
remain pending.

## 7. Score Semantics

Supported semantics:

- normalized_score
- probability

Both use the numeric range 0 to 1.

A normalized score is not automatically
a probability.

Probability semantics require a defined
target and explicit calibration status.

The contract does not establish that
declared probabilities are calibrated.

## 8. Calibration Status

Supported values:

- not_applicable
- not_evaluated
- calibrated
- uncalibrated

Normalized scores require not_applicable.

Probability scores require an explicit
calibration evaluation status.

Calibration evidence is not verified
by this contract.

## 9. Uncertainty

Supported statuses:

- not_estimated
- estimated

Unestimated uncertainty requires null
interval metadata.

Estimated uncertainty requires:

- Estimation method
- Lower bound
- Upper bound
- Confidence level

Version 1.0.0 supports bounded intervals
that contain the reported score.

The interval bounds must be between
0 and 1.

The confidence level must be strictly
between 0 and 1.

The contract validates interval
structure, not statistical validity.

Simulated fixtures cannot claim
estimated uncertainty.

## 10. Observation Traceability

Predictions reference:

- Observation identifier
- Participant identifier
- Observation window start
- Observation window end
- Prediction cutoff

These references must match the
associated validated observation.

## 11. Feature Traceability

Predictions reference:

- Feature set identifier
- Feature schema identifier
- Feature schema version

Input information must match the
associated validated feature set.

Input information includes:

- Total feature count
- Available feature count
- Missing feature count
- Feature availability mask
- Available feature modalities

These fields describe supplied
canonical features.

They do not establish which features
a model actually consumed after
preprocessing.

## 12. Temporal Requirements

All timestamps must be timezone-aware.

Prediction and observation timestamps
must represent matching instants.

Generated predictions must occur
at or after the prediction cutoff
and feature set generation time.

Unavailable predictions require
null generation timestamps.

## 13. Missing Input

Generated predictions cannot use
all-missing feature sets.

Partially available feature sets
may be structurally accepted.

Actual model-specific input eligibility
will be implemented by the provider
and model capability layers.

## 14. Longitudinal Compatibility

A preliminary comparison helper checks:

- Generated prediction status
- Different prediction identifiers
- Different observation identifiers
- Increasing prediction cutoffs
- Non-overlapping observation windows
- Matching participant
- Matching prediction origin
- Matching execution mode
- Matching data origin
- Matching feature schema identity
- Matching target definitions
- Matching model and provider metadata
- Matching preprocessing version
- Matching feature availability masks
- Matching available modalities

Both predictions must be validated
against their own source contracts
before using this helper.

This is a conservative metadata
compatibility policy.

It does not establish statistical
comparability or calculate trends.

Gap-aware comparisons, personalized
baselines and missing-modality
adjustments remain future work.

## 15. Validation

Validator:

scripts/architecture/validate_prediction_contract.py

Automated tests:

tests/architecture/test_prediction_contract.py

Expected prediction tests: 72

Expected architecture tests: 167

Expected cumulative tests: 260

## 16. Synthetic Example

Prediction ID:

EXAMPLE-PRD001

Feature set ID:

EXAMPLE-FSET001

Observation ID:

EXAMPLE-OBS001

The example contains one manually
assigned normalized score of 0.65.

The prediction is simulated.

No trained model was executed.

Uncertainty was not estimated.

The example is not a clinical
assessment or validated probability.

## 17. Research Integrity

Synthetic predictions are not clinical
ground truth.

No clinical threshold or diagnosis
is established.

External and reference-model test
metadata do not prove model execution.

Actual external integration remains
unverified.

## 18. Current Limitations

The contract does not implement:

- Model training
- Actual prediction execution
- Provider selection
- Runtime fallback enforcement
- Model capability verification
- Target definition registry
- Probability calibration evaluation
- Statistical uncertainty estimation
- Actual feature consumption tracking
- Personalized longitudinal scoring
- Actual SHAP or LIME explanations
- Clinical validation

Existing DS06 storage records and
schemas remain unchanged.

A future adapter is required to map
dataset storage records into this
runtime contract.

## 19. Next Step

Phase 1.2 Step 5:

Model Capability Contract.
