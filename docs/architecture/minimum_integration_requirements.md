# Component 4 - Minimum Integration Requirements

## 1. Document Information

- Project: J26-IT-388
- Component: C4
- Phase: 1.2
- Step: 13
- Requirements version: minimum-integration-v1.0.0
- Readiness interface: phase1-readiness-v1.0.0
- Development strategy: Standalone-first
- Previous verified regression baseline: 988
- Implementation verification: Pending local validation

## 2. Purpose

This document defines the minimum technical
requirements for Component 4 integration and
the closure criteria for the Phase 1 technical
foundation.

Independent development readiness is evaluated
separately from actual external integration
readiness.

## 3. Dependency Classification

| Component | Responsibility                      | Dependency |
| --------- | ----------------------------------- | ---------- |
| C1        | Multilingual text intelligence      | Indirect   |
| C2        | Behavioral temporal analytics       | Indirect   |
| C3        | Multimodal risk prediction          | Direct     |
| C4        | Explainability and decision support | Internal   |

Actual upstream compatibility remains unverified.

## 4. Component 1 Requirements

| ID        | Requirement                                    |
| --------- | ---------------------------------------------- |
| C1-REQ001 | Stable participant and observation identifiers |
| C1-REQ002 | Text evidence identifiers                      |
| C1-REQ003 | Language metadata                              |
| C1-REQ004 | Event and availability timestamps              |
| C1-REQ005 | Named numerical text features                  |
| C1-REQ006 | Extraction method and version                  |
| C1-REQ007 | Missing feature and evidence status            |
| C1-REQ008 | Feature to source evidence traceability        |

Embedding-based features additionally require
model identity, dimensionality and feature
ordering information.

Embedding attribution must not be presented as
token-level attribution without a suitable
explanation methodology.

## 5. Component 2 Requirements

| ID        | Requirement                                    |
| --------- | ---------------------------------------------- |
| C2-REQ001 | Stable participant and observation identifiers |
| C2-REQ002 | Observation window boundaries                  |
| C2-REQ003 | Behavioral evidence identifiers                |
| C2-REQ004 | Named behavioral features                      |
| C2-REQ005 | Feature units and aggregation methods          |
| C2-REQ006 | Extraction method and version                  |
| C2-REQ007 | Missing data and availability status           |
| C2-REQ008 | Prediction cutoff and temporal provenance      |

Behavioral features must respect the applicable
prediction cutoff and observation window.

## 6. Component 3 Requirements

| ID        | Requirement                                 |
| --------- | ------------------------------------------- |
| C3-REQ001 | Canonical prediction identifiers            |
| C3-REQ002 | Participant observation and feature linkage |
| C3-REQ003 | Target definitions and score semantics      |
| C3-REQ004 | Model identity version and family           |
| C3-REQ005 | Ordered model input features                |
| C3-REQ006 | Preprocessing pipeline and version          |
| C3-REQ007 | Missing input handling policy               |
| C3-REQ008 | Callable prediction interface               |
| C3-REQ009 | Model artifact or controlled model access   |
| C3-REQ010 | Suitable background or reference data       |
| C3-REQ011 | Model capability declaration                |
| C3-REQ012 | Reproducible prediction example             |
| C3-REQ013 | Feature modality and evidence mapping       |
| C3-REQ014 | Runtime environment and dependencies        |

The exact model access mechanism must be agreed
with the C3 developer.

A prediction score alone is insufficient for
actual model attribution.

## 7. Canonical Contract Versions

| Contract         | Version                 |
| ---------------- | ----------------------- |
| Observation      | observation-v1.0.0      |
| Feature set      | feature-v1.0.0          |
| Prediction       | prediction-v1.0.0       |
| Model capability | model-capability-v1.0.0 |
| Explanation      | explanation-v1.0.0      |

## 8. Explainability Requirements

Model-agnostic SHAP requires compatible prediction
access, feature metadata, preprocessing and
appropriate background data.

Tree SHAP requires a compatible tree model and
appropriate explainer configuration.

Tabular LIME requires compatible prediction access,
feature metadata, preprocessing and reference data.

Declared eligibility does not establish actual
runtime compatibility.

## 9. Acceptance Gates

G1: Data contract acceptance.

G2: Feature alignment.

G3: Prediction reproducibility.

G4: Explainability compatibility.

G5: Research evaluation.

All gates must be evaluated using appropriate
actual evidence before final integrated claims
are made.

## 10. Integration Handover

Each external component should provide:

- Source schema and schema version.
- Anonymized or permitted representative examples.
- Feature definitions and provenance.
- Runtime or extraction version information.
- Missing-input behavior.
- Known implementation limitations.
- Reproduction instructions.

C3 additionally provides the prediction and
model-access deliverables defined in Section 6.

No raw personal social media records should be
transferred without appropriate authorization.

## 11. Independent Development Policy

Component 4 may proceed with its independent
reference model development without verified
external dependencies.

The independent reference model is intended
for controlled experiments and XAI development.

It does not replace the final C3 integration
responsibility.

## 12. Readiness Assessment

The Phase 1 readiness assessment verifies:

- Minimum integration requirements configuration.
- Canonical contract inventory.
- Integration independence report integrity.
- Current monitored asset preservation.
- Complete regression execution results.
- Existing architecture and dataset validators.

## 13. Regression Evidence

The readiness runner executes the current pytest
suite and parses its JUnit XML output.

The minimum previously verified baseline is
988 passing automated tests.

The current closure policy rejects failed,
errored, skipped and expected-failure outcomes.

Strict xfail handling is requested during the
regression execution.

## 14. Asset Preservation

The readiness runner captures monitored asset
manifests before and after its validation
operations.

The current manifest must match the Step 12
independence report evidence.

This establishes monitored asset preservation
during the current validation process, not
historical dataset authenticity.

## 15. Readiness Decisions

READY_WITH_LIMITATIONS indicates that the
technical foundation satisfies the current
independent development readiness conditions.

NOT_READY indicates one or more failed
readiness checks.

Actual external integration readiness remains
false until genuine upstream integration
evidence is evaluated.

Clinical deployment readiness remains false.

## 16. Generated Reports

- reports/architecture/phase1_readiness_report.json
- reports/architecture/phase1_readiness_report.md

The reports record technical readiness decisions,
regression results, requirement counts, validation
errors and research limitations.

## 17. Research Integrity

Synthetic data is not clinical ground truth.

Simulated predictions are not trained-model
predictions.

Software validation does not establish predictive
accuracy or explanation effectiveness.

Actual data access and research evaluation must
follow applicable ethics and institutional
requirements.

## 18. Phase 2 Development Scope

Phase 2 will establish:

- Reference model target definitions.
- Feature inventory and eligibility.
- Dataset and label suitability.
- Participant-level data separation.
- Train-only preprocessing.
- Baseline model training.
- Controlled model evaluation.
- Versioned model artifacts.
- Reference model provider integration.
- Reproducibility documentation.

## 19. Current Limitations

- Actual upstream formats remain unverified.
- External component readiness is unverified.
- Actual trained model execution is pending.
- Actual SHAP and LIME generation is pending.
- Scientific and clinical validity are unestablished.
- Report digests are not authenticated signatures.
- Readiness does not imply ethics approval.
- Requirements remain subject to supervisor and
  upstream developer agreement.

## 20. Verification Commands

    python -m pytest tests/architecture/test_phase1_readiness.py -v

    python scripts/architecture/validate_phase1_readiness.py

## 21. Verification Status

Status: PENDING LOCAL VALIDATION

Minimum integration requirements: 30.

Previous verified regression baseline: 988.

Phase 2 readiness: Pending local verification.

Actual external integration readiness: False.

## 22. Next Implementation Phase

Phase 2 - Independent Reference Model Development.
