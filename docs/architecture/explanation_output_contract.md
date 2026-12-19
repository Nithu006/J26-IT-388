# Component 4 - Explanation Output Contract

## Document Information

- Project ID: J26-IT-388
- Component: C4
- Phase: 1.2
- Step: 6
- Contract version: explanation-v1.0.0
- Development strategy: standalone-first

## 1. Purpose

The Explanation Output Contract defines a standardized
representation of local model explanations, explanation
availability, feature attributions and evidence references.

It connects explanations to validated observations,
feature sets, predictions and model capability records.

## 2. Research Relevance

The contract supports the proposed Component 4 research
directions:

- Multimodal explainability.
- Evidence-grounded explanations.
- Personalized longitudinal explanation analysis.
- Multilingual explanation presentation.
- Transparent decision support.
- Explanation quality evaluation.

These are intended research capabilities. The contract
alone does not establish their effectiveness or novelty.

## 3. Implementation Files

- contracts/schemas/explanation.schema.json
- contracts/examples/explanation.example.json
- scripts/architecture/validate_explanation_contract.py
- tests/architecture/test_explanation_contract.py

## 4. Explanation Scope

The initial contract supports local explanations.

A local explanation represents the behavior of a model
for a particular prediction target and input instance.

Global explanation methods will be implemented separately
when required by the experimental design.

## 5. Explanation Status

Supported statuses:

- generated
- unavailable
- failed

Unavailable explanations must not contain numerical
attributions or fabricated explanation metadata.

Generated explanations are intentionally blocked until
actual runtime verification is implemented.

Failed records represent declared execution failures.
This contract does not independently verify that an
execution attempt occurred.

## 6. Supported Explanation Methods

- shap_model_agnostic
- shap_tree
- lime_tabular

Method availability depends on the associated model
capability record.

## 7. Attribution Representation

Each attribution identifies:

- Feature ID and name.
- Associated modality.
- Original feature value.
- Numerical attribution value.
- Attribution kind.
- Attribution direction.
- Source evidence identifiers.

Attribution values must be finite.

Positive, negative and neutral directions represent
the sign of the method-specific attribution value.

They do not represent clinical causation.

## 8. SHAP and LIME Semantics

SHAP values and LIME coefficients are represented
as different attribution kinds.

SHAP additivity checks require contributions expressed
in the same output space as the baseline and explained
output.

LIME coefficients must not be treated as additive SHAP
values or assumed to reconstruct the original prediction.

The initial LIME representation is restricted to
feature-aligned tabular coefficients. Discretized
conditions and transformed-feature representations
require future extension.

## 9. Output Space

Supported output spaces:

- normalized_score
- probability
- log_odds
- raw_model_output

The output space must be considered when interpreting
attribution values.

Runtime integration must establish the relationship
between the explained output and the actual prediction.

## 10. Modality Aggregation

For compatible SHAP values, signed modality contribution
is calculated by summing the attributions belonging to
that modality.

Absolute modality contribution is calculated by summing
the absolute attribution magnitudes.

Absolute contribution share is calculated by dividing
a modality's absolute contribution by the total absolute
attribution magnitude.

If the total absolute magnitude is zero, contribution
shares are null.

These summaries are grouped feature attributions.
They are not independently calculated modality-level
Shapley values.

Feature count and representation may affect the results.

## 11. Evidence Traceability

Attribution feature identifiers must refer to features
in the associated feature set.

Feature names, modalities, values and evidence references
must match the corresponding feature records.

Missing features cannot receive evidence-backed
attributions under this initial contract.

Future model preprocessing may introduce imputed values
or missingness indicators requiring separate provenance.

## 12. Cross-Contract Validation

The explanation validator reuses the existing prediction
validator, which validates the feature and observation
contracts.

The model capability record is also validated.

Model identity, version, origin and trained-model status
must match prediction metadata.

Declared feature order and preprocessing versions are
checked when available.

## 13. Temporal Consistency

Generated explanation timestamps must not precede
prediction generation timestamps.

Unavailable explanations use null generation timestamps.

Original evidence chronology is validated through the
existing observation and feature contracts.

## 14. Synthetic Example

The current example represents an unavailable
explanation for a simulated prediction.

No actual model attribution is claimed.

Numerical test fixtures are hypothetical values used
to validate mathematical helper functions.

## 15. Research Integrity

- Simulated predictions are not trained-model outputs.
- Hypothetical values are not actual SHAP results.
- Evidence references do not establish causation.
- Additivity does not establish explanation fidelity.
- Modality contribution does not establish clinical risk.
- Clinical validity has not been established.

## 16. Validation

### Validation Commands

python scripts/architecture/validate_explanation_contract.py

python -m pytest tests/architecture/test_explanation_contract.py -v

python -m pytest tests/dataset tests/architecture -v

### Actual Verification Results

| Validation Item                     | Result         |
| ----------------------------------- | -------------- |
| Explanation contract validation     | PASSED         |
| Prediction traceability             | PASSED         |
| Model capability alignment          | PASSED         |
| Explanation availability validation | PASSED         |
| Explanation contract tests          | 69/69 PASSED   |
| Architecture tests                  | 277/277 PASSED |
| Dataset tests                       | 93/93 PASSED   |
| Cumulative regression tests         | 370/370 PASSED |
| Failed tests                        | 0              |

### Execution Environment

- Operating system: Windows
- Python version: 3.12.0
- Pytest version: 8.4.2
- Explanation test duration: 5.20 seconds
- Cumulative test duration: 30.71 seconds

### Verification Conclusion

The Explanation Output Contract has passed all
implemented automated tests.

The unavailable explanation fixture correctly
represents a simulated prediction without claiming
actual model attributions.

Numerical helper tests validate hypothetical
attribution arithmetic and reference consistency.

These results establish technical contract validation,
not scientific explanation fidelity, actual model
execution or clinical validity.

Implementation status: COMPLETED.

## 17. Limitations

This step does not:

- Execute SHAP or LIME.
- Verify actual model or explainer execution.
- Validate scientific explanation fidelity.
- Generate global explanations.
- Perform longitudinal explanation comparison.
- Generate multilingual explanations.
- Establish external Component 3 compatibility.
- Establish clinical validity.

The numerical helpers are tested independently.
Generated explanation acceptance and complete validation
of generated output semantics, reference data provenance,
attribution coverage and modality summaries remain
future runtime integration tasks.

## 18. Compatibility Update

The Step 5 capability example model ID and model version
are aligned with the Step 4 prediction example.

No capability schema or eligibility rule changes
are introduced.

## 19. Next Step

Phase 1.2 Step 7 - Prediction Provider Interface.
