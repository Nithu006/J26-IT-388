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
