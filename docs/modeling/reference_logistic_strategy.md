# Component 4 - Logistic Regression Reference Model

## 1. Document Information

- Project: J26-IT-388
- Component: C4
- Phase: 2
- Step: 6
- Dataset: DS11
- Dataset version: 1.0.0
- Model: c4-reference-logistic
- Model version: 1.0.0
- Previous regression baseline: 1301
- Implementation verification: Pending local validation

## 2. Purpose

Establish an independently trained linear
classification reference model for Component 4
explainability research.

The reference model does not replace the
Component 3 multimodal prediction model.

## 3. Research Target

Target identifier: REF-TARGET001.

The model predicts the binary synthetic
elevated-state classification target.

The target is not a clinical diagnosis or
validated personal mental health assessment.

## 4. Dataset Partitions

| Partition  | Observations | Participants | Purpose                   |
| ---------- | ------------ | ------------ | ------------------------- |
| Train      | 2453         | 210          | Model fitting             |
| Validation | 522          | 45           | Development evaluation    |
| Test       | 527          | 45           | Reserved final evaluation |

The model development workflow exposes
only training and validation matrices.

Source integrity checks may inspect the
complete dataset inventory.

No test predictive metrics are generated.

## 5. Feature Representation

The model uses the existing 12 numerical
features in their canonical feature order.

Participant identifiers, language metadata,
availability masks and label provenance
are excluded from model inputs.

## 6. Preprocessing

The model uses the verified logistic
regression preprocessing profile.

Median imputation and standardization
parameters are learned from training
observations only.

The persisted preprocessing identity
is bound to the model parameters.

## 7. Model Formulation

The model calculates a linear combination
of standardized numerical features.

The sigmoid function converts the
linear output into a positive class
probability estimate.

## 8. Hyperparameter Configuration

- Solver: lbfgs
- Regularization: L2
- C: 1.0
- Maximum iterations: 1000
- Tolerance: 0.0001
- Random state: 42
- Class weighting: None
- Fit intercept: True

The initial baseline uses fixed
hyperparameters.

No hyperparameter tuning is performed.

## 9. Classification Threshold

The classification threshold is 0.50.

This threshold converts model probabilities
into predicted binary classes.

It is distinct from the synthetic target
generation threshold of 0.60.

Neither threshold has clinical validation.

## 10. Training Isolation

Model fitting uses the eligible training
matrix exclusively.

Training observation membership is
checked against persisted partition
assignments.

The official workflow loads verified
source records and preprocessing artifacts.

The membership check is not an
authentication mechanism for arbitrarily
modified in-memory feature values.

## 11. Convergence

Scikit-learn convergence warnings are
treated as training failures.

The fitted iteration count is recorded.

Successful convergence does not establish
predictive quality or generalization.

## 12. Model Parameter Representation

The model is represented by 12 learned
coefficients and one learned intercept.

The model parameter artifact also stores
feature ordering, target identity,
preprocessing identity, training source
metadata and library versions.

## 13. Probability Reconstruction

Probability estimates are reconstructed
from the persisted coefficients and
intercept using the sigmoid function.

The reconstructed probabilities are
compared with sklearn predict_proba
outputs.

Numerical equivalence is assessed using
explicit floating-point tolerances.

## 14. Evaluation Metrics

The development report includes:

- Accuracy
- Precision
- Recall
- Specificity
- F1 score
- ROC-AUC
- Average precision
- Brier score
- Log loss
- Confusion matrix

Training metrics describe fitted-data
performance.

Validation metrics describe performance
on held-out synthetic participants.

## 15. Baseline Comparison

A majority-class classifier is derived
from the training class distribution.

A constant-probability baseline uses
the training positive class proportion.

Both baselines are evaluated on the
validation partition.

## 16. Coefficient Interpretation

Coefficients describe associations
within the fitted standardized
linear model.

Positive coefficients increase model
log-odds when the corresponding feature
increases and other inputs remain fixed.

Negative coefficients decrease model
log-odds under the same condition.

Coefficients are not causal effects,
SHAP values or LIME explanations.

## 17. Validation Isolation

Validation feature values and labels
are modified in an isolated fixture.

The training matrix remains unchanged.

The training operation is repeated and
model parameters are compared within
the configured numerical tolerance.

The experiment verifies isolation for
the tested implementation path.

## 18. Reproducibility

The persisted model is reconstructed
using the verified training matrix and
fixed hyperparameters.

Coefficient and intercept equivalence
are assessed numerically.

Exact cross-platform reproducibility
is not guaranteed.

## 19. Artifact Integrity

Model parameters and the associated
manifest are stored as JSON.

Source file digests, preprocessing
identity and training matrix digests
support traceability.

Existing model directories cannot
be silently overwritten.

## 20. Explainability Alignment

The trained reference model provides
a foundation for future model-specific
and model-agnostic explanation methods.

Actual SHAP and LIME generation is
not implemented in this step.

Future explainers must use the correct
feature order, model identity and
preprocessing profile.

## 21. Verification Status

Status: MODEL_VALIDATED_WITH_LIMITATIONS.

### Model Execution

- Model training: Completed
- Scikit-learn version: 1.10.0
- API compatibility correction: Successful
- Regularization: L2
- Alpha: 1.0
- L1 ratio: 0.0
- Solver iterations: 7
- Learned intercept: -0.703225

### Technical Verification

- Manifest integrity: Passed
- Model reconstruction: Passed
- Source preservation: Passed
- Validation isolation: Passed

### Predictive Verification

- Training accuracy: 0.820220
- Validation accuracy: 0.789272
- Validation precision: 0.706522
- Validation recall: 0.698925
- Validation specificity: 0.839286
- Validation F1: 0.702703
- Validation ROC-AUC: 0.869752
- Validation average precision: 0.778052
- Validation Brier score: 0.142813
- Validation log loss: 0.431351

### Baseline Comparison

The model improved validation accuracy
over the majority-class baseline by
14.56 percentage points.

Probability prediction losses also
improved relative to the constant
probability baseline.

These results apply exclusively to
the synthetic DS11 benchmark.

### Training Isolation

The validation perturbation experiment
modified 6264 feature cells and
522 labels.

The training matrix remained unchanged.

Model parameters remained equivalent
within numerical tolerance.

### Regression Verification

- Previous regression baseline: 1301
- Logistic regression tests: 69
- Logistic regression test failures: 0
- Cumulative regression tests: 1370
- Cumulative regression failures: 0
- Focused test execution time: 97.01 seconds
- Full regression execution time: 432.94 seconds
- Regression status: PASS

### Dataset Quality Preservation

- Total audit checks: 16
- Passed: 9
- Failed: 0
- Warnings: 1
- Not evaluated: 6
- Overall status: PASS_WITH_LIMITATIONS

The model implementation introduced
no new failures in the existing
dataset quality audit.

DS11-specific preprocessing and
training isolation evidence remains
separate from the historical central
dataset quality audit.

### Implementation Closure

Phase 2 Step 6 is complete.

The logistic regression model is
available as the linear reference
baseline for comparative modeling
and future explainability experiments.

The implementation does not establish
clinical validity, empirical
generalization or predictive
superiority over advanced models.

### Research Boundaries

- Test predictive evaluation: Not performed
- Hyperparameter tuning: Not performed
- Probability calibration: Not evaluated
- Actual SHAP generation: Not performed
- Actual LIME generation: Not performed
- Complete target leakage prevention: Not established
- Empirical generalization: Not evaluated
- Clinical assessment: False

Overall model validation status:
PASS_WITH_LIMITATIONS.

## 22. Research Limitations

The model is trained using synthetic
measurements and synthetic labels.

The features and labels share an
intentionally generated latent state.

The model cannot establish empirical
mental health prediction validity.

Complete target leakage prevention
has not been established.

Probability calibration is not
established by Brier score and log
loss alone.

Observation-level metrics do not
account for all within-participant
dependencies.

Technical validation does not imply
predictive superiority.

## 23. Next Implementation Step

Phase 2 Step 7 - Random Forest
Reference Model Training.
