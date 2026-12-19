# Component 4 - Model Capability Contract

## Document Information

- Project ID: J26-IT-388
- Component: C4
- Phase: 1.2
- Step: 5
- Contract version: model-capability-v1.0.0
- Development strategy: standalone-first

## 1. Purpose

The Model Capability Contract defines the model metadata
and declared resources required to assess whether an
explanation method is eligible for runtime verification.

It prevents simulated predictions or incomplete external
model interfaces from being incorrectly represented as
supporting actual model explanations.

## 2. Research Relevance

Component 4 is responsible for explainable AI and adaptive
decision support.

A prediction score alone is insufficient to calculate
valid model-based feature attributions.

Explanation methods require appropriate access to the
model, feature definitions, preprocessing information
and method-specific reference resources.

The contract supports reproducibility, traceability and
transparent explanation availability.

The contract itself is supporting software engineering,
not an independent research novelty.

## 3. Implementation Files

- contracts/schemas/model_capability.schema.json
- contracts/examples/model_capability.example.json
- scripts/architecture/validate_model_capability.py
- tests/architecture/test_model_capability.py

## 4. Model Sources

### 4.1 Simulated Prediction Source

A simulated source supports architecture development
and technical testing.

It must not claim trained-model predictions or actual
model explanation support.

### 4.2 Independent Reference Model

A trained Component 4 reference model will provide a
controlled environment for explainability experiments.

Its actual model capabilities will be established during
model development and runtime integration.

### 4.3 External Prediction Model

Component 3 may provide predictions and additional
model-access capabilities.

External compatibility must be verified against the
actual model interface.

A score-only interface is valid metadata but does not
provide sufficient access for our planned explainers.

## 5. Capability Definitions

| Capability                    | Meaning                                                     |
| ----------------------------- | ----------------------------------------------------------- |
| prediction_callable_available | Appropriate model prediction function is declared available |
| model_object_available        | Trained model object is declared accessible                 |
| feature_metadata_available    | Ordered feature names and schema metadata are available     |
| preprocessing_available       | Required preprocessing resources are declared available     |
| background_data_available     | Suitable SHAP background resources are declared available   |
| reference_data_available      | Suitable LIME reference resources are declared available    |

Capability declarations do not prove that resources
exist, are compatible or can be executed successfully.

## 6. Initial Explanation Methods

| Method              | Initial eligibility requirements                                          |
| ------------------- | ------------------------------------------------------------------------- |
| shap_model_agnostic | Trained model, callable, feature metadata, preprocessing, background data |
| shap_tree           | Trained tree model, model object, feature metadata, preprocessing         |
| lime_tabular        | Trained model, callable, feature metadata, preprocessing, reference data  |

These are conservative project-specific requirements.

Exact requirements depend on the selected explainer,
model architecture, output representation and library
version.

## 7. Explanation Availability

The system distinguishes:

1. Declared method support.
2. Eligibility based on declared prerequisites.
3. Readiness for runtime verification.
4. Successful runtime verification.

This contract implements the first three concepts.

Runtime verification and actual explanation generation
are not implemented in this step.

The current contract version only accepts the
verification status not_runtime_verified.

## 8. Feature and Prediction Compatibility

The model capability contract uses feature schema IDs,
schema versions and ordered feature names to represent
the model input definition.

Later integration must verify:

- Model identity and version against prediction metadata.
- Feature schema identity and version.
- Exact feature order and model input representation.
- Preprocessing identity and version.
- Prediction target and output semantics.
- Availability of required runtime resources.

This step does not yet perform cross-contract model
compatibility verification.

## 9. Research Integrity

- Simulated predictions are not trained-model outputs.
- Capability declarations are not actual explanations.
- Feature references are not feature attributions.
- Eligibility is not evidence of explanation fidelity.
- Model explanation does not establish causality.
- Clinical validity is not established.
- No clinical assessment is performed.

## 10. Validation

Run:

python scripts/architecture/validate_model_capability.py

Run automated tests:

python -m pytest tests/architecture/test_model_capability.py -v

Run cumulative regression tests:

python -m pytest tests/dataset tests/architecture -v

## 11. Limitations

The current implementation does not:

- Load or execute trained models.
- Inspect actual model objects.
- Verify callable behavior or output dimensions.
- Verify background or reference dataset suitability.
- Verify preprocessing artifact availability.
- Calculate SHAP or LIME explanations.
- Verify external Component 3 integration.
- Establish clinical or scientific validity.

The example is an independent synthetic contract fixture.

## 12. Next Step

Phase 1.2 Step 6 - Explanation Output Contract.
