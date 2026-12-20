# Component 4 - Synthetic Reference Benchmark Strategy

## 1. Document Information

- Project: J26-IT-388
- Component: C4
- Phase: 2
- Step: 3
- Dataset: DS11
- Dataset version: 1.0.0
- Generator version: 1.0.0
- Configuration: reference-benchmark-v1.0.0
- Previous regression baseline: 1151
- Implementation verification: Pending local validation

## 2. Purpose

DS11 establishes a controlled synthetic
benchmark for independent reference model
development and later explainability experiments.

It does not establish real-world mental health
prediction performance or clinical validity.

## 3. Relationship to DS10

DS10 remains a longitudinal simulation dataset.

Its simulated scores are not used as DS11
reference labels or numerical model features.

DS11 is generated independently.

Existing dataset assets must be preserved.

## 4. Dataset Configuration

- Synthetic participants: 300
- Observation windows per participant: 12
- Expected total windows: 3600
- Window duration: 7 days
- Start date: 2025-01-01
- Numerical features: 12
- Target classes: 0 and 1
- Random seed: 42

These are proposed experimental design
parameters rather than statistically
established sample requirements.

## 5. Participant Representation

Each synthetic participant receives a
unique DS11-specific identifier.

Language metadata is assigned cyclically
across English, Sinhala and Tamil.

Language metadata does not represent actual
multilingual text extraction or language
specific model validation.

## 6. Latent Reference State

Each participant receives a randomly
generated baseline.

The temporal reference state combines
the previous state, participant baseline
and random temporal noise.

Values are bounded between zero and one.

The state is an artificial generation
variable and not a clinical measurement.

## 7. Numerical Measurement Generation

Twelve configured features are generated
using artificial relationships with the
latent state.

Participant-specific measurement effects
and independent measurement noise are
introduced.

Feature values are transformed into their
configured numerical ranges.

The coefficients do not represent
empirically validated clinical associations.

## 8. Reference Label Generation

Reference labels are generated using the
existing reference_target module.

Target identifier: REF-TARGET001.

The positive class is assigned when the
synthetic reference state is at least 0.60.

The threshold is an experimental rule
and not a clinical decision threshold.

## 9. Feature and Label Separation

Features and labels are stored separately.

Observation identifiers support alignment.

The feature generator does not receive
the binary label as an input.

The latent state is retained only within
label provenance, not model feature values.

Features and labels nevertheless share
a common artificial data-generating state.

## 10. Missing Modality Simulation

Modality availability is generated using
a separate random number stream.

Configured missingness probabilities:

- Text: 0.10
- Image: 0.30
- Behavior: 0.10
- Forced all-missing event: 0.03

These are generation parameters rather
than observed real-world missingness rates.

All missing feature values are represented
using null.

All-missing observations are retained but
excluded from eligible supervised observations.

## 11. Reproducibility

Separate deterministic random streams
are used for state generation, measurement
generation and missingness generation.

The generator uses seeds 42, 43 and 44.

Reproducibility is assessed through
deterministic regeneration and comparison
of canonical serialized records.

Cross-version Python reproducibility is
not guaranteed.

## 12. Dataset Files

- participants.jsonl
- feature_records.jsonl
- label_records.jsonl
- generation_manifest.json

All files are stored under
data/synthetic/reference_benchmark.

## 13. Generation Manifest

The manifest records configuration digests,
file digests, record counts, dataset version
and research boundaries.

SHA256 digests support integrity checking.

They do not provide source authentication
or cryptographic signatures.

## 14. Dataset Suitability Assessment

The validator checks:

- Participant and observation uniqueness.
- Feature-label alignment.
- Participant identity consistency.
- Label provenance and label rule consistency.
- Feature eligibility and numerical ranges.
- Availability metadata consistency.
- Temporal window integrity.
- Participant observation coverage.
- Representation of both target classes.
- Feature variability.
- Deterministic regeneration.
- Manifest and file integrity.

## 15. Artificial Shortcut Diagnostics

The validator reports marginal correlations
between available feature values and labels.

An absolute correlation of at least 0.90
produces a diagnostic warning.

Perfect single-feature class separation
also produces a warning.

Eligible positive class proportions outside
the range 0.20 to 0.80 produce a warning.

These diagnostics do not establish the
absence of multivariate shortcuts or
generator-level target leakage.

## 16. Leakage Prevention Boundaries

Only the configured numerical feature
allowlist may be used for model inputs.

Identifiers, labels, latent state,
timestamps and provenance are excluded
from the numerical representation.

Participant splitting and training-only
preprocessing remain pending.

No complete leakage prevention claim
is made.

## 17. Configuration Compatibility

The existing reference target and reference
feature configurations are retained unchanged.

Their historical dataset candidate and
proposal status fields are not treated
as current DS11 readiness evidence.

Current generation status is recorded
in the DS11 generation manifest.

Current suitability status is recorded
in the benchmark validation report.

## 18. Dataset Preservation

Existing dataset and contract assets are
hashed before and after generation.

The DS11 output directory is excluded
from the existing asset inventory.

The generator refuses to overwrite an
existing output directory.

## 19. Architecture

Versioned benchmark configuration
-> Participant generation
-> Temporal reference state
-> Noisy numerical measurements
-> Existing feature validation
-> Separate reference label generation
-> Feature and label records
-> Generation manifest
-> Dataset suitability assessment
-> Future participant-level splitting

## 20. Research Relevance

DS11 supports controlled experiments
with logistic regression, random forest,
feature attribution and modality aggregation.

It can support software-level investigation
of missing modality handling and longitudinal
explanation behavior.

It does not establish actual multilingual
or multimodal extraction performance.

## 21. Verification Status

Status: COMPLETED_WITH_LIMITATIONS.

### Dataset Generation Results

- Participants: 300
- Observation windows: 3600
- Feature records: 3600
- Label records: 3600
- Eligible observations: 3502
- All-missing observations: 98
- Numerical features: 12

### Class Distribution

All observations:

- Class 0: 2144
- Class 1: 1456

Eligible observations:

- Class 0: 2090
- Class 1: 1412

Eligible positive class proportion: 40.32%.

### Modality Availability

- Text: 3135 available windows
- Image: 2405 available windows
- Behavior: 3182 available windows

### Integrity Assessment

- Manifest integrity: Passed
- Record integrity: Passed
- Feature-label alignment: Passed
- Deterministic regeneration: Passed
- Direct feature allowlist: Passed
- Existing asset preservation: Passed
- Artificial shortcut warnings: 0

Dataset suitability: PASS_WITH_LIMITATIONS.

### Existing Output Protection

A subsequent generation attempt was rejected
because the output directory already existed.

The existing dataset passed the subsequent
integrity and reproducibility assessment.

### Regression Verification

- Previous baseline: 1151 passing tests
- Additional tests: 49 passing tests
- Cumulative baseline: 1200 passing tests
- Focused execution time: 32.24 seconds
- Full regression execution time: 117.66 seconds

### Research Boundaries

- Participant split: Not created
- Model training: Not performed
- Actual social media evidence: Not available
- Complete target leakage prevention: Not established
- Preprocessing leakage: Not evaluated
- Cross-split leakage: Not evaluated
- Clinical assessment: False
- Empirical validity: Not evaluated

The verified benchmark supports progression
to participant-level dataset splitting.

The verification does not establish clinical
prediction performance or real-world validity.

## 22. Limitations

The dataset is generated from artificial
statistical relationships.

The same generation mechanism is shared
across participants.

Observations from one participant are
not independent samples.

Feature coefficients and noise parameters
have not been empirically validated.

No actual social media content is used.

No real-person mental health assessment
is supported.

## 23. Next Implementation Step

Phase 2 Step 4 - Participant-Level Dataset
Splitting and Cross-Split Leakage Assessment.
