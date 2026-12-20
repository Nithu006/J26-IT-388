# Component 4 - Reference Model Feature Strategy

## 1. Document Information

- Project: J26-IT-388
- Component: C4
- Phase: 2
- Step: 2
- Configuration version: reference-features-v1.0.0
- Feature schema ID: c4-reference-features
- Feature schema version: 1.0.0
- Previous regression baseline: 1096
- Implementation verification: Pending local validation

## 2. Purpose

Establishes a versioned feature inventory,
explicit feature eligibility policy and
ordered numerical representation for
independent reference model development.

## 3. DS10 Source Inspection

The DS10 inspection included example records,
generation configuration, generation manifest
and generator source code.

DS10 contains 300 synthetic participants
and 3600 temporal windows according to
the supplied generation manifest.

The generator creates simulated scores
from predefined scenario trajectories
and bounded random noise.

Modality availability masks represent
simulated availability rather than
measured modality content.

## 4. DS10 Suitability Decision

Status: NOT_SUITABLE_AS_IS.

DS10 does not contain eligible numerical
measurement features for the proposed
reference model.

Its existing simulated scores must not
be treated as independent research labels.

DS10 remains suitable for its original
simulation and technical testing purposes.

The original dataset will be preserved.

## 5. Proposed DS11 Benchmark

Dataset ID: DS11.

Proposed name: Synthetic Reference Model Benchmark.

The benchmark will contain synthetic numerical
measurements and separately stored reference
labels.

DS11 generation is not performed in this step.

## 6. Feature Schema

Feature schema ID: c4-reference-features.

Feature schema version: 1.0.0.

The initial feature representation contains
12 numerical features across three modalities.

## 7. Text Features

- text_sentiment_score
- text_negative_affect_score
- text_positive_affect_score
- text_topic_variability

## 8. Image Features

- image_ocr_sentiment_score
- image_visual_affect_score
- image_content_variability
- image_ocr_text_density

## 9. Behavioral Features

- behavior_posting_frequency
- behavior_activity_variability
- behavior_interaction_frequency
- behavior_posting_regularity

## 10. Feature Interpretation

All proposed feature values are synthetic
benchmark measurements.

They are not validated clinical indicators
or actual extracted social media measurements.

The feature definitions must not be used
to infer a real person's mental health status.

## 11. Feature Eligibility

Only explicitly allowlisted numerical
features may enter the model input vector.

Unknown feature keys are rejected.

Metadata, identifiers, labels, simulated
predictions and future information are
excluded from the input representation.

## 12. Missing Feature Handling

A missing measurement is represented by null.

Zero represents an available numerical value.

Every configured feature key must be present,
even when its value is null.

All-missing vectors are marked as
insufficient_input.

No imputation is performed in this step.

## 13. Numerical Validation

Feature values must satisfy configured
inclusive numerical bounds.

Boolean values, strings, non-finite values
and unsupported data types are rejected.

## 14. Deterministic Feature Order

Feature order is defined by the configuration
array rather than dictionary insertion order.

The same feature mapping produces the same
ordered vector regardless of input key order.

## 15. Feature Availability

The ordered vector includes a binary
availability mask, available and missing
feature counts, available modalities and
per-modality feature counts.

Availability metadata is not automatically
included in the model input values.

## 16. Target Leakage Prevention

The explicit allowlist prevents direct
inclusion of unauthorized target-related
fields in the numerical representation.

This does not establish the absence of
indirect or generator-level target leakage.

Generator dependencies and preprocessing
must be assessed separately.

## 17. Dataset Preservation

The implementation reads the existing DS10
temporal window file without intentionally
modifying it.

The runtime validator compares SHA256
digests before and after inspection.

This check covers the temporal window file
during the validation run.

## 18. Architecture

DS10 inspection
-> Feature eligibility decision
-> Separate DS11 benchmark proposal
-> Versioned feature configuration
-> Feature value validation
-> Ordered vector construction
-> Future dataset generation
-> Future preprocessing and model training

## 19. Research Relevance

The fixed feature schema supports controlled
model comparison, later feature attribution,
modality aggregation and evidence alignment.

Actual SHAP and LIME generation remains pending.

## 20. Validation Commands

    python scripts/modeling/validate_reference_features.py

    python -m pytest tests/modeling/test_reference_features.py -v

    python -m pytest tests/dataset tests/architecture tests/modeling -q

## 21. Verification Status

Status: COMPLETED - LOCAL VALIDATION PASSED

### Runtime Validation

| Validation Category             | Result |
| ------------------------------- | ------ |
| Feature configuration           | PASS   |
| DS10 field inventory            | PASS   |
| DS10 training exclusion         | PASS   |
| Feature allowlist               | PASS   |
| Complete feature vector         | PASS   |
| Deterministic feature order     | PASS   |
| Partial modality handling       | PASS   |
| Complete feature unavailability | PASS   |
| Prohibited feature rejection    | PASS   |
| Numerical range validation      | PASS   |
| Input preservation              | PASS   |
| DS10 asset preservation         | PASS   |

Total runtime validation checks: 12.

Passed runtime validation checks: 12.

### Automated Regression Results

| Metric                       | Result        |
| ---------------------------- | ------------- |
| Previous regression baseline | 1096          |
| Additional modeling tests    | 55            |
| Modeling test duration       | 0.43 seconds  |
| Cumulative regression tests  | 1151          |
| Failed tests                 | 0             |
| Regression duration          | 80.28 seconds |

### DS10 Inventory Verification

| Metric                            | Result             |
| --------------------------------- | ------------------ |
| Temporal window records inspected | 3600               |
| Observed fields                   | 20                 |
| Eligible model features           | 0                  |
| Training suitability              | NOT_SUITABLE_AS_IS |
| Temporal window file preservation | PASSED             |

The complete DS10 temporal window inventory
supports the previous generator inspection
and feature eligibility decision.

### Reference Feature Representation

| Property                           | Verified Result       |
| ---------------------------------- | --------------------- |
| Feature schema ID                  | c4-reference-features |
| Feature schema version             | 1.0.0                 |
| Proposed numerical features        | 12                    |
| Text features                      | 4                     |
| Image features                     | 4                     |
| Behavioral features                | 4                     |
| Unknown feature rejection          | Verified              |
| Missing measurement representation | null                  |
| Deterministic feature order        | Verified              |

### Dataset Quality Status

Overall status: PASS_WITH_LIMITATIONS.

- Passed checks: 9.
- Failed checks: 0.
- Warnings: 1.
- Not evaluated: 6.

### Research Readiness

| Research Activity                     | Status        |
| ------------------------------------- | ------------- |
| DS10 generator inspection             | Completed     |
| DS10 full-record inventory validation | Completed     |
| Feature eligibility policy            | Completed     |
| Feature configuration validation      | Completed     |
| Ordered vector construction           | Completed     |
| Direct prohibited field rejection     | Completed     |
| DS11 dataset generation               | Not performed |
| Reference label dataset generation    | Not performed |
| Generator-level leakage assessment    | Not evaluated |
| Model preprocessing                   | Not performed |
| Model training                        | Not performed |
| Clinical assessment                   | False         |

Successful software validation establishes
the configured feature representation.

It does not establish empirical feature
validity, complete target leakage prevention,
prediction accuracy or clinical suitability.

## 22. Current Limitations

The proposed features are synthetic
experimental design choices.

Their empirical or clinical validity has
not been established.

Feature range validation does not prove
source authenticity or measurement validity.

The DS11 generator, label alignment,
participant partitions and preprocessing
pipeline remain pending.

## 23. Next Implementation Step

Phase 2 Step 3 - Dataset and Label Suitability
and Synthetic Reference Benchmark Generation.
