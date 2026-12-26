# C4 — MLP Neural Network Reference Model

## 1. Purpose

The MLP reference model extends the Component 4
standalone modeling infrastructure with a nonlinear
neural network classifier.

It supports controlled comparisons between linear,
ensemble-learning, gradient-boosting and neural
network approaches under a shared synthetic benchmark.

## 2. Model identity

- Model ID: c4-reference-mlp
- Model version: 1.0.0
- Model family: neural_network
- Algorithm: mlp_classifier
- Dataset: DS11
- Dataset version: 1.0.0
- Target: REF-TARGET001
- Prediction origin: reference_model
- Data origin: synthetic
- Clinical assessment: false

## 3. Network architecture

The network contains:

- 12 input features
- 32 neurons in the first hidden layer
- 16 neurons in the second hidden layer
- One sigmoid output neuron

Both hidden layers use ReLU activation.

The model contains 912 trainable weights and
49 trainable biases, resulting in 961 parameters.

Adam is used for optimization with L2 regularization.

## 4. Preprocessing

The model reuses the existing logistic_regression
preprocessing profile.

Median imputation and standardization parameters
are fitted exclusively using the training partition.

No duplicate preprocessing artifacts are introduced.

## 5. Partition policy

| Partition     | Eligible observations | Participants |
| ------------- | --------------------: | -----------: |
| Training      |                  2453 |          210 |
| Validation    |                   522 |           45 |
| Reserved test |                   527 |           45 |

Training and validation participants are disjoint.

The reserved test partition is excluded from
predictive evaluation.

Existing dataset and split validation may inspect
test partition metadata without performing test
model evaluation.

## 6. Training and validation

The MLP uses fixed, versioned hyperparameters.

Training includes:

- Configuration enforcement
- Training partition validation
- Participant membership validation
- Input preservation
- Finite parameter validation
- Training-loss diagnostics

Validation includes:

- Manifest verification
- Model reconstruction
- Validation isolation
- Independent neural forward propagation
- Probability equivalence
- Source preservation
- Artifact preservation

Training stopping conditions are recorded separately
from model integrity status.

Stopping before the iteration limit does not prove
mathematical convergence.

## 7. Artifact management

The model produces:

- model.joblib
- model_metadata.json
- model_manifest.json

The metadata preserves network parameters,
architecture, training diagnostics and provenance.

Artifacts are staged in a temporary directory and
checked before publication.

Existing model directories are not overwritten.

Joblib artifacts must originate from a trusted local
source. Integrity hashes do not make untrusted
serialized models safe to load.

## 8. Explainability relevance

The independent neural forward pass provides a
foundation for future neural explanation experiments.

Potential methods include:

- Integrated Gradients
- Model-agnostic SHAP
- LIME

Network weights are not automatically interpreted
as local feature attributions.

No actual explanation method is generated or
validated during this implementation step.

## 9. Standalone-first architecture

The reference model does not depend on actual
upstream Component 1, Component 2 or Component 3
integration.

The existing prediction provider interface,
integration gateway and execution mode manager
remain unchanged.

Provider integration will be implemented separately.

## 10. Research limitations

The DS11 model is trained using synthetic data.

Model probabilities are not calibrated clinical
risk estimates.

Technical model validation does not establish:

- Clinical validity
- Real-world generalization
- Complete absence of dataset leakage
- Superiority over other candidate models
- Explanation faithfulness

Comparative model selection and explanation
evaluation remain separate research stages.
