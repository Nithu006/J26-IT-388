# Component 4 – Random Forest Reference Model Strategy

**Document version:** 1.0.0  
**Development phase:** Phase 2 – Step 7  
**Dataset:** DS11  
**Model:** c4-reference-random-forest  
**Implementation status:** Pending local execution and verification

## 1. Purpose

The Random Forest reference model provides a nonlinear ensemble baseline for Component 4's independent explainable AI research workflow.

It complements the existing Logistic Regression baseline and supports future comparative evaluation of predictive performance and explanation characteristics.

## 2. Research Position

Random Forest is an experimental reference model rather than the final advanced PP2 multimodal architecture.

The planned comparative modeling framework includes linear, bagging-based, boosting-based and neural network approaches.

## 3. Dataset and Target

The model uses the DS11 synthetic reference benchmark and the REF-TARGET001 binary classification target.

The target represents a synthetic elevated-state classification task. It does not represent a clinically validated mental health diagnosis.

## 4. Participant-Level Partitioning

The existing participant-level partitions are preserved.

| Partition  | Participants | Eligible observations |
| ---------- | -----------: | --------------------: |
| Training   |          210 |                  2453 |
| Validation |           45 |                   522 |
| Test       |           45 |                   527 |

The test partition is reserved for subsequent comparative evaluation.

## 5. Feature Representation

The model consumes the existing twelve numerical features defined by c4-reference-features version 1.0.0.

Participant identifiers, scenario identifiers, target labels and split assignments are not included as predictive input features.

## 6. Preprocessing

The existing training-only preprocessing artifacts are reused.

Missing feature values are replaced using training-derived medians.

The Random Forest preprocessing profile does not apply standard scaling.

Original availability masks are retained as metadata and are not appended to the model input vector.

## 7. Model Configuration

The initial configuration contains 200 decision trees, a maximum tree depth of eight, a minimum split size of ten and a minimum leaf size of five.

Gini impurity, bootstrap sampling and square-root feature selection are used.

The random seed is fixed at 42, and single-job execution is configured.

These settings are predefined experimental choices rather than optimized hyperparameters.

## 8. Training Policy

Only eligible training observations are supplied to the classifier fitting function.

Observation membership, participant alignment, feature ordering, numerical validity and preprocessing identity are checked.

## 9. Probability Generation

Positive-class probabilities are obtained from the Random Forest classifier.

The ensemble probability is independently compared against the average positive-class probability of its individual decision trees.

The classification threshold is fixed at 0.5.

Probability calibration has not been established.

## 10. Model Persistence

The trained model is persisted as a locally generated joblib artifact.

JSON metadata records the model identity, feature order, training provenance, tree statistics, configuration and software versions.

A manifest records artifact digests and source dependencies.

Only trusted locally generated serialized models may be loaded.

## 11. Reconstruction

The validation workflow reconstructs the Random Forest using the verified training matrix and fixed configuration.

Forest structure digests and probability outputs are compared within the tested software environment.

Cross-platform and cross-version deterministic equivalence is not guaranteed.

## 12. Predictive Evaluation

Training and validation performance are assessed using accuracy, precision, recall, specificity, F1, ROC-AUC, average precision, Brier score, log loss and confusion matrices.

A training-derived majority-class baseline provides a simple comparison.

No test predictive evaluation is performed during this development step.

## 13. Global Feature Importance

Mean decrease in impurity is recorded as a global model statistic.

Impurity importance does not provide signed local contributions, causal effects or participant-specific explanations.

It may be affected by feature distributions and correlations.

## 14. Future Explainability Integration

The persisted Random Forest object provides a candidate model interface for future TreeSHAP and LIME experiments.

Actual explanation generation, runtime compatibility, explanation fidelity and stability remain separate research tasks.

## 15. Source Preservation

Existing DS11 records, participant assignments, preprocessing artifacts and Logistic Regression implementation are preserved.

The Random Forest implementation introduces separate configuration, model artifacts, validation reports and automated tests.

## 16. Research Limitations

DS11 features and labels share a synthetic generating process.

Consequently, benchmark performance cannot establish real-world predictive validity or clinical generalization.

Complete target leakage prevention, empirical validation and actual upstream component integration remain unestablished.

## 17. Acceptance Criteria

Implementation acceptance requires successful model training, artifact integrity verification, deterministic reconstruction, probability equivalence, validation isolation and regression testing.

Observed results must be recorded after local execution.

## 18. Next Development Stage

The next planned reference model is XGBoost, followed by a neural network reference model and comparative evaluation under the revised PP2 development roadmap.

## Artifact Integrity and Recovery

Generated model artifacts must not be
manually initialized as empty files.

Artifact validation must distinguish:

- File existence
- Non-empty content
- JSON readability
- Serialization validity
- Manifest integrity
- Model reconstruction
- Prediction equivalence

An existing output directory does not
establish successful model training.

Invalid artifacts must be preserved
separately before controlled regeneration.

Recovery must reuse the verified dataset,
participant partitions, preprocessing
parameters and model configuration.

## Artifact Recovery Closure

Recovery date: 2026-12-26

The Random Forest artifact integrity incident
was successfully resolved through controlled
model regeneration.

The original zero-byte artifacts were moved
to a separate backup location before recovery.

The existing dataset, participant partitions,
preprocessing parameters and experimental
configuration were reused.

The regenerated classifier contains 200 trees
with a total of 37738 tree nodes.

All artifact integrity, model reconstruction,
source preservation, validation isolation
and probability equivalence checks passed.

## Comparative Research Observation

The Random Forest model achieved a validation
ROC-AUC of 0.856471 and an accuracy of 0.785441.

The existing Logistic Regression model
achieved slightly higher validation performance.

The Random Forest training-validation
accuracy gap was approximately 11.71
percentage points.

This gap suggests potential overfitting
under the current experimental configuration.

Statistical superiority of any model has
not been established.

## Dependent Model Revalidation

The XGBoost reference model was successfully
revalidated following Random Forest recovery.

Its previously observed predictive performance
and technical verification results remained
unchanged.

No XGBoost model regeneration was required.

## Future Artifact Hardening

Potential future improvements include:

- Explicit rejection of zero-byte artifacts.
- Clear artifact preflight error messages.
- Temporary-directory-based model persistence.
- Atomic publication of verified artifacts.
- Protection against incomplete output directories.

These improvements are proposed for the
model artifact management phase and have
not yet been implemented.

## Current Verification Status

Artifact recovery: RESOLVED

Model evaluation: PASS_WITH_LIMITATIONS

Final regression verification: Pending

Actual SHAP and LIME generation: Not performed

Clinical assessment: False

## Final Implementation Closure

Date: 2026-12-26

Implementation status:
COMPLETED_WITH_LIMITATIONS

Artifact recovery: RESOLVED

Model evaluation: PASS_WITH_LIMITATIONS

Automated verification:

- Random Forest targeted tests: 76 passed.
- Targeted test failures: 0.
- Full project regression: 1519 passed.
- Full regression failures: 0.
- Central dataset audit: PASS_WITH_LIMITATIONS.

The recovered model artifacts passed
manifest integrity, reconstruction,
source preservation, validation isolation
and probability equivalence verification.

Permutation importance remains an
unverified evaluation requirement.

Artifact publication hardening is
deferred to Phase 2 Step 11.

The model is suitable for further
synthetic benchmark experiments.

Clinical validity is not established.
