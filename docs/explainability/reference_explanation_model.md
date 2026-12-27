# C4 Reference Explanation Model Interface

## 1. Purpose

The reference explanation model interface provides a consistent
numerical execution layer for subsequent explainability methods.

It reuses the existing trained reference models without retraining,
modifying or replacing them.

## 2. Interface Identity

- Interface version: reference-explanation-model-v1.0.0
- Registry release: 1.0.0
- Dataset: DS11
- Feature schema: c4-reference-features
- Feature schema version: 1.0.0
- Execution mode: standalone
- Data origin: synthetic

## 3. Supported Models

| Model               | Artifact format | Preprocessing profile |
| ------------------- | --------------- | --------------------- |
| Logistic Regression | JSON parameters | logistic_regression   |
| Random Forest       | Joblib          | random_forest         |
| XGBoost             | UBJSON          | random_forest         |
| MLP                 | Joblib          | logistic_regression   |

Model selection is explicit.

Unknown models are rejected.

No automatic model fallback is implemented.

## 4. Input Contract

The interface accepts two-dimensional numerical NumPy arrays
containing exactly 12 ordered reference features.

Inputs must already be transformed using the preprocessing
profile associated with the selected model.

The interface performs no additional imputation, standardization
or preprocessing parameter fitting.

Empty matrices and nonfinite numerical inputs are rejected.

The maximum supported batch size is 65536 observations.

## 5. Output Contract

All supported models expose binary class probabilities.

Class ordering is [0, 1].

The positive class is class 1.

Probability matrices have dimensions (n, 2).

Positive-class probability vectors have dimensions (n,).

Model-specific output spaces are explicitly enforced.

| Model               | Probability | Log-odds | Raw margin |
| ------------------- | ----------- | -------- | ---------- |
| Logistic Regression | Yes         | Yes      | No         |
| Random Forest       | Yes         | No       | No         |
| XGBoost             | Yes         | No       | Yes        |
| MLP                 | Yes         | No       | No         |

Attribution values in different output spaces must not be
directly compared as equivalent contribution magnitudes.

## 6. Public Model Interface

- describe()
- predict_proba(X)
- predict_positive(X)
- predict_output(X, output_space)
- linear_parameters()
- copy_tree_estimator()
- mlp_parameters()
- probability_gradient(X)

Unsupported model-specific operations are explicitly rejected.

Tree estimators are returned as detached in-memory copies.

Returned parameter arrays are defensive copies.

## 7. Neural Gradient Support

The existing MLP architecture contains 12 input features,
32 and 16 ReLU hidden units, and one sigmoid output.

Input gradients are calculated using analytical chain-rule
backpropagation through the frozen model parameters.

Gradient output dimensions are (n, 12).

The numerical implementation is verified using central finite
differences on the fixed explanation stability sample.

Finite difference comparisons crossing detected ReLU activation
boundaries are excluded and disclosed.

Gradient validation does not constitute Integrated Gradients
explanation generation.

## 8. Explanation Sample Reuse

The interface reuses the validated Step 3.2 explanation
sample artifact and its associated report.

Supported sample collections are:

- background: 64 training observations.
- evaluation: 32 validation observations.
- stability: 8 validation observations.

The original DS11 feature file and label file are not loaded
during this stage.

Sample membership reconstruction was performed in Step 3.2.

This stage verifies persisted evidence, artifact digests,
registry binding and numerical preprocessing equivalence.

## 9. Model Artifact Preservation

The reference model registry is verified before model loading.

Joblib files are loaded only from verified trusted local
registry artifacts.

Native UBJSON model loading preserves the existing
XGBoost serialization format.

The original model files, preprocessing parameters,
sample artifact and sample validation report are preserved.

## 10. Research Boundaries

- Synthetic numerical experiments only.
- Genuine trained-model execution is supported.
- No additional training or model selection.
- No preprocessing refitting.
- No held-out test predictive evaluation.
- No actual SHAP, LIME or Integrated Gradients explanations.
- No explanation fidelity evaluation.
- No canonical explanation provider integration.
- No clinical assessment or clinical validation.

Technical model interface compatibility does not establish
explanation validity or real-world generalization.
