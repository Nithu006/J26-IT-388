# Component 4 - External Adapter Interfaces

## 1. Document Information

- Project: J26-IT-388
- Component: C4
- Phase: 1.2
- Step: 9
- Interface version: external-adapter-v1.0.0
- Configuration version: external-adapter-config-v1.0.0
- Development strategy: Standalone-first
- Implementation verification: Pending local validation
- Actual upstream compatibility: Unverified

## 2. Purpose

The external adapter layer provides a controlled
boundary between external component outputs and
the canonical Component 4 contracts.

It reduces direct coupling between Component 4
research engines and upstream implementation formats.

## 3. Design Principles

- Explicit source identity
- Strict version matching
- Explicit field mapping
- Canonical contract validation
- Cross-contract consistency
- Source provenance preservation
- Deterministic mapping
- Input preservation
- Explicit failure reporting
- No silent fallback
- No fabricated model attribution

## 4. Component Responsibilities

| Component | Dependency | Supported record types       |
| --------- | ---------- | ---------------------------- |
| C1        | Indirect   | observation, feature_set     |
| C2        | Indirect   | observation, feature_set     |
| C3        | Direct     | prediction, model_capability |

C1 and C2 adapter interfaces support optional
evidence and feature ingestion.

C3 remains the direct upstream dependency for
external model predictions and explainability
capability metadata.

## 5. Implementation Files

| File                         | Responsibility                           |
| ---------------------------- | ---------------------------------------- |
| external_adapter_config.json | Integration policy configuration         |
| external_adapter.py          | Adapter interface and execution boundary |
| validate_external_adapter.py | Hypothetical integration validation      |
| test_external_adapter.py     | Automated tests                          |

## 6. Adapter Interface

The ExternalAdapter abstract class defines:

- describe()
- is_available()
- adapt(record, context)

Concrete implementations must implement these
methods.

The controlled execution entry point is:

    execute_adapter(adapter, record, context)

Direct adapter method calls do not replace the
complete execution boundary.

## 7. Adapter Descriptor

The descriptor identifies:

- Adapter identity and version
- Source component
- Source schema identity
- Supported source schema versions
- Supported record types
- Mapping version

Descriptor declarations do not independently prove
upstream compatibility.

## 8. External Record

An external record contains:

- Request identifier
- Source component
- Source schema identifier
- Source schema version
- Source record identifier
- Record type
- Source payload
- Data origin

The external adapter boundary accepts records
declared as external.

Synthetic and mixed source records are rejected
by this version of the adapter boundary.

The external origin declaration must be verified
by the trusted ingestion process in real deployment.

## 9. Adapter Context

Dependent canonical records are supplied through
AdapterContext.

| Record type      | Required context                        |
| ---------------- | --------------------------------------- |
| observation      | None                                    |
| feature_set      | Observation                             |
| prediction       | Observation and feature set             |
| model_capability | Observation, feature set and prediction |

Context records must satisfy the existing
canonical validators.

## 10. Mapping Mechanism

FieldMappingAdapter implements explicit
source-to-destination field mapping.

Dot-separated paths support nested dictionaries.

Lists and scalar values are copied without
implicit type conversion.

Missing source paths raise an explicit error.

Destination path conflicts are rejected.

Only the canonical contract version may be
supplied as a constant by FieldMappingAdapter.

Provenance, model identity and prediction scores
must not be fabricated through mapping constants.

## 11. Canonical Validation

Mapped records are validated using the existing
observation, feature, prediction and model
capability validators.

Model capability records are additionally checked
against the corresponding prediction and feature set.

Component-specific modality restrictions apply
to C1 and C2 evidence and feature records.

C3 prediction records must declare external-model
origin and C3 model provenance.

## 12. Provenance Metadata

AdapterResult preserves:

- Request identifier
- Adapter identity and version
- Mapping version
- Source component
- Source schema identity and version
- Source record identifier
- Record type
- Source payload digest
- Canonical payload digest
- Canonical record

Payload digests use SHA-256 over deterministic
JSON serialization.

Digests support integrity comparison but do not
prove source authenticity or consent.

## 13. Error Handling

The adapter layer defines explicit exceptions
for configuration, availability, unsupported
inputs, invalid inputs, mapping failures,
canonical validation and execution failures.

Automatic retries and silent fallback are not
implemented.

## 14. Execution Sequence

1. Load and validate adapter configuration.
2. Obtain and validate adapter descriptor.
3. Validate external input metadata.
4. Validate required canonical context.
5. Check adapter availability.
6. Create defensive input copies.
7. Execute explicit mapping.
8. Check input preservation.
9. Validate canonical output.
10. Return canonical output and provenance metadata.

## 15. Integration Independence

No network calls to C1, C2 or C3 are required
for the adapter implementation tests.

Existing mock prediction provider functionality
remains independent of the external adapter layer.

The future Integration Gateway will coordinate
provider and adapter execution.

## 16. Validation Strategy

Six hypothetical integration cases are used:

- C1 observation mapping
- C1 feature mapping
- C2 observation mapping
- C2 feature mapping
- C3 prediction mapping
- C3 model capability mapping

Test fixtures are derived from existing synthetic
contract examples.

Hypothetical external metadata is used only to
exercise external contract validation.

These fixtures must not be treated as actual
external data or trained-model outputs.

## 17. Research Relevance

The adapter layer supports future multimodal
explainability by preserving evidence identifiers,
modality metadata and feature order.

It supports longitudinal research by preserving
participant identity and temporal boundaries.

It supports multilingual decision support by
preserving canonical language metadata.

The adapter layer itself does not establish
predictive accuracy or research effectiveness.

## 18. Current Limitations

- Actual upstream API formats remain unverified.
- No upstream network transport is implemented.
- No external authentication is implemented.
- No automatic modality fusion is implemented.
- No model loading or inference is implemented.
- No SHAP or LIME calculation is implemented.
- No clinical validation is performed.
- Source authenticity is not independently verified.
- Adapter provenance metadata is not yet persisted.
- Source version and mapping registration are
  caller-managed.
- No automatic schema migration is implemented.

## 19. Verification Commands

    python scripts/architecture/validate_external_adapter.py

    python -m pytest tests/architecture/test_external_adapter.py -v

    python -m pytest tests/dataset tests/architecture -q

    python scripts/dataset/validate_dataset_quality.py

## 20. Verification Status

Status: COMPLETED

### 20.1 Adapter Validation

- Components covered: 3
- Hypothetical integration cases: 6/6 passed
- Canonical validation: PASSED
- Deterministic mapping: PASSED
- Input preservation: PASSED
- Version enforcement: PASSED
- Synthetic source rejection: PASSED
- Provenance metadata: PASSED
- Silent fallback: Disabled

### 20.2 Regression Validation

- Previous verified baseline: 537 tests
- Net increase in automated tests: 109
- Cumulative passing tests: 646
- Failed tests: 0
- Execution duration: 53.99 seconds

### 20.3 Dataset Quality Audit

- Total checks: 16
- Passed: 9
- Failed: 0
- Warnings: 1
- Not evaluated: 6
- Overall status: PASS_WITH_LIMITATIONS

### 20.4 Implementation Correction

The initial hypothetical external feature fixtures
contained inconsistent extraction metadata.

The fixture generation logic was corrected to
use explicitly identified test-only extractor
metadata.

The existing Feature Contract validation rules
were retained.

All six adapter validation cases subsequently
passed.

### 20.5 Research Limitations

- Actual upstream compatibility: NOT VERIFIED
- Actual trained model execution: False
- Clinical assessment: False
- Actual SHAP/LIME attribution: Not implemented

Successful adapter validation does not establish
actual upstream integration or clinical validity.

### 20.6 Completion

Phase 1.2 Step 9 is technically complete.

The external adapter interfaces are ready for
use by the planned Integration Gateway.

## 21. Next Implementation Step

Phase 1.2 Step 10 - Integration Gateway.
