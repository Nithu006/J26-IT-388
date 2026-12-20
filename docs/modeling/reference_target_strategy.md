# Component 4 - Reference Model Target Strategy

## 1. Document Information

- Project: J26-IT-388
- Component: C4
- Phase: 2
- Step: 1
- Configuration version: reference-target-v1.0.0
- Target schema: c4-reference-targets
- Target schema version: 1.0.0
- Previous regression baseline: 1053
- Implementation verification: Pending local validation
- Scientific target approval: Pending

## 2. Purpose

The independent reference model supports
controlled machine learning and explainability
experiments without requiring immediate access
to the Component 3 model.

It does not replace the final integrated
Component 3 prediction model.

## 3. Research Pathways

### Synthetic Benchmark

Controlled model training and explanation
experiments using explicitly synthetic data.

### Empirical Research

Evaluation using appropriately authorized data
and independently established research labels.

Empirical data suitability and institutional
requirements must be established separately.

## 4. Primary Target Definition

| Property                | Definition                     |
| ----------------------- | ------------------------------ |
| Target ID               | REF-TARGET001                  |
| Target name             | synthetic_elevated_state       |
| Learning task           | Binary classification          |
| Prediction unit         | Participant observation window |
| Prediction horizon      | Current window                 |
| Negative class          | 0                              |
| Positive class          | 1                              |
| Output semantics        | Probability                    |
| Clinical interpretation | Not permitted                  |

## 5. Synthetic Label Rule

The proposed synthetic reference state lies
within the inclusive range [0, 1].

A reference state greater than or equal to
0.60 produces label 1.

A reference state below 0.60 produces label 0.

The threshold is an experimental benchmark
design parameter, not a clinical threshold.

The label rule is versioned and must not be
changed silently between experiments.

## 6. Label Provenance

Every label record includes:

- Participant identifier.
- Observation identifier.
- Target identifier and schema version.
- Source record identifier.
- Label generation rule version.
- Synthetic reference state.
- Label value and availability status.
- Synthetic origin declaration.

Source declarations must subsequently be
verified against the actual dataset generator.

## 7. Missing Labels

A missing reference state produces a null
label and a missing label status.

Missing labels must not be converted to
negative-class labels.

Records without valid labels are excluded
from supervised model training.

Missing feature values and missing labels
are separate concepts.

## 8. Dataset Suitability

DS10 is the initial candidate dataset.

Its suitability for supervised learning
has not yet been established.

Existing simulated predictions must not be
silently reclassified as independent labels.

If necessary, a separate synthetic modeling
benchmark will be created without modifying
the original DS10 dataset.

## 9. Leakage Prevention

The following information categories are
prohibited as model inputs:

- Synthetic reference state.
- Target label.
- Simulated prediction.
- Scenario identity.
- Participant identity.
- Split assignment.
- Future information.
- Downstream explanation outputs.

A versioned feature allowlist will be defined
before model training.

Generator-level dependencies must also be
reviewed for indirect target leakage.

## 10. Data Separation

Training, validation and test partitions
must be participant-disjoint.

Preprocessing parameters must be fitted
using training data only.

Model selection and threshold selection
must not use held-out test results.

## 11. Candidate Models

The initial candidate models are:

- Logistic regression.
- Random forest.

Final selection depends on dataset suitability
and the controlled research objectives.

## 12. Evaluation Strategy

Potential classification metrics include:

- Precision.
- Recall.
- F1 score.
- ROC-AUC.
- Average precision.
- Brier score.
- Confusion matrix.

Class prevalence, participant dependence and
synthetic scenario overlap must be considered
when interpreting results.

## 13. Explainability Research Relevance

The reference models will provide controlled
prediction functions for later SHAP and LIME
experiments.

Synthetic benchmark experiments may evaluate
explanation fidelity, stability, modality
aggregation and evidence traceability.

Actual attribution does not establish causal
relationships or clinical validity.

## 14. Architecture

Target configuration
-> Label rule
-> Label records with provenance
-> Dataset suitability assessment
-> Eligible feature and label alignment
-> Participant-level partitions
-> Training-only preprocessing
-> Reference model training
-> Held-out evaluation
-> Reference model provider

The current implementation establishes
only the target configuration and label rule.

## 15. Verification

    python scripts/modeling/validate_reference_target.py

    python -m pytest tests/modeling/test_reference_target.py -v

    python -m pytest tests/dataset tests/architecture tests/modeling -q

## 16. Current Limitations

- The synthetic threshold is not clinically validated.
- Actual dataset label suitability is pending.
- Label provenance declarations are not independently authenticated.
- Actual feature eligibility is pending.
- Model training has not been performed.
- Actual explanation generation has not been performed.
- Real-world predictive validity is unestablished.
- Research and ethics approval remain separate requirements.

## 17. Verification Status

Status: COMPLETED - LOCAL VALIDATION PASSED

### Runtime Validation

| Validation Category        | Result |
| -------------------------- | ------ |
| Target configuration       | PASS   |
| Label boundaries           | PASS   |
| Invalid reference states   | PASS   |
| Label provenance           | PASS   |
| Missing labels             | PASS   |
| Unsupported sources        | PASS   |
| Synthetic-only boundary    | PASS   |
| Label consistency          | PASS   |
| Deterministic generation   | PASS   |
| Configuration preservation | PASS   |

### Automated Regression Results

| Metric                       | Result        |
| ---------------------------- | ------------- |
| Previous regression baseline | 1053          |
| Additional modeling tests    | 43            |
| Modeling test duration       | 0.18 seconds  |
| Cumulative regression tests  | 1096          |
| Failed tests                 | 0             |
| Regression duration          | 84.94 seconds |

### Dataset Quality Status

Overall status: PASS_WITH_LIMITATIONS.

- Passed checks: 9.
- Failed checks: 0.
- Warnings: 1.
- Not evaluated: 6.

### Verified Target Properties

- Target ID: REF-TARGET001.
- Target name: synthetic_elevated_state.
- Learning task: binary classification.
- Synthetic threshold: 0.60.
- Prediction horizon: current window.

### Research Readiness

| Research Activity                   | Status        |
| ----------------------------------- | ------------- |
| Target definition implementation    | Completed     |
| Synthetic label rule validation     | Completed     |
| Scientific target approval          | Pending       |
| Dataset suitability assessment      | Pending       |
| Feature eligibility assessment      | Pending       |
| Generator-level leakage assessment  | Pending       |
| Persistent label dataset generation | Not performed |
| Actual model training               | Not performed |
| Clinical assessment                 | False         |

The successful implementation establishes
a controlled synthetic target rule.

It does not establish actual mental health
prediction validity, empirical label validity
or clinical deployment readiness.

## 18. Next Implementation Step

Phase 2 Step 2 - Reference Model Feature
Inventory and Eligibility.
