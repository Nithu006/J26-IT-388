# Decision Support Evaluation Dataset Guidelines

Dataset ID: DS09

Version: 0.1.0

Contract Version: decision-support-v0.1.0

Presentation Policy: research-preview-v0.1.0

Status: Provisional synthetic research contract

## 1. Purpose

DS09 consolidates multimodal evidence availability,
longitudinal prediction information, explanation
references and technical evaluation results.

It provides structured synthetic research cases
for future decision support interface evaluation.

## 2. Scope

The current implementation supports research
information presentation only.

It does not provide diagnoses, treatment decisions,
clinical risk classifications or autonomous
clinical recommendations.

## 3. Source Datasets

- DS05: Multimodal Fusion Dataset
- DS06: Longitudinal Prediction Dataset
- DS07: Explainability Reference Dataset
- DS08: Explanation Evaluation Dataset

## 4. Unit of Analysis

One decision support evaluation record corresponds
to one DS08 explanation evaluation record.

## 5. Identifier Mapping

Example:

WIN001 -> FUS001 -> PRD001 -> EXP001
-> EVAL001 -> DSP001

All source identifiers must refer to the same
participant and temporal window.

## 6. Prediction Context

Prediction context preserves the original prediction
status, simulated score, prediction origin and
uncertainty information from DS06.

No new prediction scores are generated.

Unavailable prediction scores remain null.

## 7. Temporal Context

Temporal context preserves the previous prediction
reference, previous score, elapsed days, score change
and comparison status from DS07.

Unavailable temporal comparisons must not contain
fabricated numerical changes.

## 8. Evidence Context

Evidence context preserves modality availability,
available modality count, availability status and
behavioral coverage.

Modality availability does not establish actual
model usage or causal influence.

## 9. Explanation Context

Explanation context preserves explanation status,
technical evaluation results, attribution availability
and available explanation languages.

Technical evaluation success does not establish
actual explanation faithfulness or clinical validity.

## 10. Presentation Status

Supported presentation statuses:

- research_preview_available
- prediction_unavailable
- technical_issue

Technical evaluation failures and non-applicable
technical evaluations produce technical_issue.

Unavailable predictions produce
prediction_unavailable when technical evaluation
has passed.

Generated predictions with passed technical
evaluation produce research_preview_available.

These statuses describe research presentation
availability, not clinical urgency.

## 11. Information Flags

Information flags communicate:

- Synthetic data origin
- Simulated prediction origin
- Prediction availability
- Missing modalities
- Temporal comparison availability
- Uncertainty availability and calibration
- Actual attribution availability
- Technical evaluation limitations
- Pending human and expert reviews
- Lack of clinical validation

## 12. Missing Data Policy

Missing predictions remain null.

Missing modalities must not be represented as
observed zero-valued features.

Missing historical comparisons must be disclosed.

Missing uncertainty must not be represented as
certainty.

## 13. Uncertainty Policy

Uncertainty values are inherited from DS06.

Current uncertainty values are simulated and
uncalibrated.

They must not be interpreted as validated
probabilities of prediction correctness.

## 14. Review Policy

All current review records remain pending.

Reviewer identifiers and review timestamps
remain null.

The requires_human_review field remains true.

No actual review completion is fabricated.

## 15. Clinical Boundary

Clinical recommendations remain null.

Clinical action authorization remains false.

The is_clinical_assessment field remains false.

Technical consistency does not authorize
clinical decisions or interventions.

## 16. Future Human Evaluation

Potential evaluation dimensions include:

- Clarity
- Perceived usefulness
- Interpretation accuracy
- Task completion time
- Missing-data recognition
- Limitation recognition
- Evidence traceability

All current evaluation measurements remain null.

Actual user evaluation remains incomplete.

## 17. Proposed Comparative Evaluation

Future research may compare a prediction-only
interface with a contextual explanation interface.

Comparative experiments should use matched
synthetic scenarios and consistent task definitions.

Actual results must be collected before making
claims about comparative effectiveness.

## 18. Reviewer Requirements

Future domain evaluation should involve qualified
reviewers with relevant expertise.

Language evaluation requires appropriate
language competence.

Research procedures and questionnaires require
appropriate approval before data collection.

## 19. Validation Requirements

Validation includes:

- JSON schema validation
- Unique decision support identifiers
- Complete evaluation coverage
- Source relationship consistency
- Prediction availability consistency
- Modality count consistency
- Temporal comparison consistency
- Presentation policy consistency
- Required disclosure flags
- Human evaluation integrity
- Clinical boundary integrity
- Deterministic source consistency

## 20. Synthetic Data Policy

Current DS09 records are synthetic research fixtures.

No actual participant assessments, reviewer ratings
or clinical outcomes are represented.

## 21. Future Integration

DS09 may support a future research review interface
containing prediction history, multilingual
explanations, evidence references and limitations.

Real-data integration requires appropriate research
approval and a separately versioned contract.

## 22. Limitations

The current implementation does not establish
clinical usefulness or decision support effectiveness.

The presentation policy is provisional.

Actual model evaluation, human evaluation,
expert review and clinical validation remain pending.
