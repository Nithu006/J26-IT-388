# Explanation Evaluation Dataset Guidelines

Dataset ID: DS08

Version: 0.1.0

Contract Version: evaluation-v0.1.0

Evaluation Method Version: technical-checks-v0.1.0

Status: Provisional synthetic development contract

## 1. Purpose

DS08 establishes a structured framework for evaluating
explanation consistency, evidence reference integrity,
model-based explanation quality and human usefulness.

It supports the evaluation of Component 4 multimodal
and longitudinal explainability.

## 2. Unit of Analysis

Each record represents an evaluation associated with
one DS07 explanation reference.

The initial implementation generates one automated
evaluation record per explanation.

Future human reviews may be maintained as separate
review records linked to the corresponding explanation
and evaluation identifiers.

## 3. Source Datasets

Direct source datasets:

- DS05: Multimodal Fusion Dataset
- DS06: Longitudinal Prediction Dataset
- DS07: Explainability Reference Dataset

## 4. Identifier Standards

Each record contains a unique evaluation_id.

Current synthetic identifier mapping:

EXP001 -> EVAL001

EXP002 -> EVAL002

Evaluation, explanation, prediction, participant,
fusion and window references must remain consistent.

## 5. Evaluation Categories

The framework contains three evaluation categories:

1. Automated technical evaluation
2. Model-based XAI evaluation
3. Human and expert evaluation

Only automated technical evaluation is implemented
in the current synthetic development phase.

## 6. Automated Evaluation Criteria

| ID   | Criterion                                      |
| ---- | ---------------------------------------------- |
| AC01 | Prediction identity consistency                |
| AC02 | Prediction target score consistency            |
| AC03 | Evidence reference integrity                   |
| AC04 | Modality availability consistency              |
| AC05 | Historical prediction reference consistency    |
| AC06 | Temporal numerical consistency                 |
| AC07 | Missing prediction handling                    |
| AC08 | Multilingual field completeness                |
| AC09 | Multilingual numerical consistency             |
| AC10 | Attribution and synthetic provenance integrity |

## 7. Evaluation Check Status

Each automated check has one of the following statuses:

- passed
- failed
- not_applicable

Not-applicable checks must not be counted as failures
or successful evaluations.

## 8. Technical Consistency Score

Applicable checks equal:

passed_checks + failed_checks

The technical consistency score equals:

passed_checks / applicable_checks

The score remains null when no checks are applicable.

The score measures compliance with the implemented
technical evaluation criteria.

It is not an overall explanation quality score,
model accuracy score or clinical reliability score.

## 9. Historical Evaluation

Historical references are independently resolved from
earlier generated predictions belonging to the same
participant.

Temporal comparisons verify:

- Current score
- Previous score
- Previous prediction reference
- Elapsed prediction cutoff time
- Numerical score change
- Direction of change
- Score comparability

Missing prediction windows must not be treated as
zero-valued predictions.

## 10. Evidence Reference Evaluation

Evidence references must resolve to the appropriate
DS05 modality sections.

Reference availability must match the corresponding
DS05 and DS06 modality masks.

Reference integrity does not establish actual model
usage, attribution or semantic evidence grounding.

## 11. Multilingual Evaluation

The initial implementation checks:

- English description availability
- Sinhala description availability
- Tamil description availability
- Expected numerical values
- Required synthetic-data disclosures

Numerical checks compare expected number tokens
with the numbers in each language description.

These checks are designed for the current deterministic
templates.

They do not establish semantic equivalence,
translation accuracy or natural language quality.

## 12. Missing Prediction Evaluation

Missing prediction handling is evaluated only for
records without a generated prediction.

Numerical language consistency is not applicable
when the current prediction score is unavailable.

Unavailable predictions must retain null scores
and appropriate availability descriptions.

## 13. Model-Based Evaluation

Potential model-based metrics include:

- Comprehensiveness
- Sufficiency
- Explanation stability
- Attribution completeness error

Actual model-based evaluation requires access to the
prediction model and its input representation.

Evaluation protocols must document:

- Model version
- Target output
- Output space
- Attribution method
- Baseline or reference configuration
- Perturbation strategy
- Evidence selection strategy
- Metric definition
- Evaluation dataset and split

Metric applicability depends on the model and
explanation method.

## 14. Synthetic Model Evaluation Policy

Current prediction scores are simulated.

No actual model attribution is available.

Therefore model-based evaluation metrics remain null.

The actual_model_evaluated field remains false.

The model-based evaluation status remains
not_available.

## 15. Human Evaluation Framework

Human evaluation may assess:

- Clarity
- Readability
- Evidence grounding
- Language accuracy
- Communication of uncertainty and limitations
- Usefulness
- Domain appropriateness

The proposed rating scale ranges from 1 to 5.

1 = Strongly disagree
2 = Disagree
3 = Neither agree nor disagree
4 = Agree
5 = Strongly agree

The questionnaire is provisional and requires
review before actual data collection.

## 16. Reviewer Roles

Potential reviewer roles include:

- Researcher
- Language reviewer
- Counselor
- Psychologist
- Intended user

Reviewers should only evaluate criteria within
their relevant competencies.

Language accuracy requires appropriate language
competence.

Clinical appropriateness requires qualified
domain expertise.

## 17. Human Review Integrity

Actual reviewer ratings must not be fabricated.

Current review references remain empty.

Completed review count remains zero.

Mean human rating remains null.

Language and expert review completion flags
remain false.

Future review records must preserve pseudonymous
reviewer identifiers, questionnaire versions,
review languages and actual ratings.

## 18. Reviewer Agreement

Future studies may use suitable agreement measures,
including weighted Cohen's kappa or Krippendorff's
alpha for ordinal ratings.

The selected measure must match the reviewer design,
rating scale and missing-rating policy.

Agreement does not establish correctness by itself.

## 19. Overall Evaluation Status

Current evaluation summary statuses include:

- technical_only
- technical_failed
- pending
- fully_evaluated

The current implementation does not produce
fully_evaluated records.

An overall explanation quality score is not calculated.

Future aggregation requires a justified evaluation
protocol and approved metric definitions.

## 20. Evaluation Provenance

Every evaluation preserves:

- Contract version
- Evaluation method version
- Source dataset identifiers
- Explanation contract version
- Evaluation origin

The current evaluation origin is
automated_synthetic_evaluation.

## 21. Validation Requirements

Validation includes:

- JSON schema validation
- Identifier uniqueness
- Source reference consistency
- Evaluation criterion uniqueness
- Check count consistency
- Technical score consistency
- Model evaluation integrity
- Human evaluation integrity
- Evaluation summary consistency
- Provenance consistency
- Deterministic source consistency

## 22. Automated Unit Testing

The evaluator must be tested using valid and
deliberately corrupted explanation records.

Negative test cases should verify that the evaluator
detects identity, score, reference, temporal, language
and attribution inconsistencies.

Test mutations must not be retained as real data.

## 23. Privacy and Ethics

Human evaluation must follow approved research
procedures and applicable consent requirements.

Reviewers must not receive unnecessary participant
identifiers or third-party personal information.

Clinical usefulness studies require appropriate
expert involvement and research approval.

## 24. Integration with DS09

DS08 provides technical evaluation results and
future explanation quality metadata to the
decision support evaluation framework.

Technical evaluation success must not automatically
authorize clinical recommendations or interventions.

## 25. Limitations

The current evaluation framework uses synthetic
prediction and explanation fixtures.

Automated checks measure technical consistency
rather than actual XAI effectiveness.

Numerical consistency does not establish semantic
translation accuracy.

Evidence reference checks do not establish
model faithfulness.

Actual model evaluation, human evaluation,
expert review and clinical validation remain pending.
