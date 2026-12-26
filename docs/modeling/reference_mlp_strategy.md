# Component 4 MLP Neural Reference Model

Version: 1.0.0

Phase: 2

Step: 9

Status: IMPLEMENTATION_IN_PROGRESS

## 1. Purpose

The MLP reference model introduces nonlinear
neural classification into the independent
Component 4 synthetic benchmark.

It supports comparative predictive modeling
and future neural explainability experiments.

## 2. Dataset

The model uses the existing DS11 synthetic
numerical benchmark.

- Participants: 300
- Observation windows: 3600
- Input features: 12
- Eligible training observations: 2453
- Eligible validation observations: 522
- Reserved eligible test observations: 527

No new dataset generation is required.

## 3. Target Definition

Target ID: REF-TARGET001

Target name: synthetic_elevated_state

Learning task: Binary classification

The target is derived from a synthetic
reference state and does not represent
a clinically established diagnosis.

## 4. Model Architecture

| Layer          | Units | Activation                   |
| -------------- | ----: | ---------------------------- |
| Input          |    12 | Preprocessed numerical input |
| Hidden layer 1 |    32 | ReLU                         |
| Hidden layer 2 |    16 | ReLU                         |
| Output         |     1 | Sigmoid                      |

Expected trainable parameters: 961

Model family: Neural network

Algorithm: MLPClassifier

## 5. Experimental Configuration

- Optimizer: Adam
- L2 regularization: 0.01
- Learning rate: 0.001
- Batch size: 64
- Maximum iterations: 300
- Random seed: 42
- Early stopping: Disabled
- Classification threshold: 0.5

These are predefined experimental parameters.

Hyperparameter optimization has not
been performed.

## 6. Preprocessing Strategy

The existing Logistic Regression
preprocessing profile is reused.

Median imputation and standardization
parameters are fitted on training data only.

No new preprocessing fit is permitted
using validation or test observations.

## 7. Training and Evaluation Policy

Model fitting uses the training partition.

Predictive evaluation uses training
and validation partitions.

The held-out test partition is reserved.

Training convergence status and warnings
must be recorded explicitly.

## 8. Model Persistence

Proposed generated artifacts:

- model.joblib
- model_parameters.json
- model_metadata.json
- model_manifest.json

Generated artifacts must not be manually
initialized as empty files.

The serialized model must be loaded only
from trusted local artifacts.

## 9. Neural Forward-Pass Verification

The trained network weights and biases
will be used to independently reconstruct
positive-class probabilities.

Hidden layers use ReLU activation.

The output layer uses sigmoid activation.

Reconstructed probabilities must match
classifier probabilities within a
documented numerical tolerance.

## 10. Research Evaluation

The MLP will be compared with:

- Logistic Regression
- Random Forest
- XGBoost

Comparative evaluation will investigate
predictive performance, generalization
gaps and future explanation behavior.

## 11. Explainability Strategy

Candidate future methods include:

- Model-agnostic SHAP
- LIME
- Integrated Gradients
- Modality ablation

Method-specific runtime compatibility
and explanation validity require
separate verification.

## 12. Research Boundaries

The model uses synthetic numerical features.

It is not a multilingual transformer,
image encoder or temporal neural network.

Clinical validity is not established.

Empirical generalization is not evaluated.

Probability calibration is not evaluated.

## 13. Implementation Status

Configuration definition: Proposed

Runtime compatibility: Pending

DS11 training: Pending

Model persistence: Pending

Predictive evaluation: Pending

Automated verification: Pending

Clinical assessment: False
