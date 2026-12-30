# C4 Exact Linear Attribution Engine

## 1. Purpose

The exact linear attribution engine provides mathematically
verifiable local feature explanations for the trained
Logistic Regression reference model.

It establishes an exact explanation baseline for subsequent
comparisons with model-agnostic explanation techniques.

## 2. Implementation Identity

- Interface: reference-linear-attributions-v1.0.0
- Method: exact_linear_attribution
- Model: c4-reference-logistic
- Model version: 1.0.0
- Registry release: 1.0.0
- Dataset: DS11
- Output space: log_odds
- Execution mode: standalone

## 3. Experimental Data

| Collection             | Partition  | Observations |
| ---------------------- | ---------- | ------------ |
| Explanation background | train      | 64           |
| Explanation evaluation | validation | 32           |

The implementation reuses the verified explanation sample
artifact prepared during Step 3.2.

It reuses the validated numerical model interface from Step 3.3.

No original DS11 feature or target label files are loaded.

## 4. Mathematical Method

The Logistic Regression linear output is:

z(x) = b + sum(w_j \* x_j)

The reference input is the feature-wise arithmetic mean
of the transformed training-background observations.

The reference output is:

z_0 = b + sum(w_j \* mean_j)

The contribution of feature j is:

phi_j = w_j \* (x_j - mean_j)

The model output is reconstructed as:

z(x) = z_0 + sum(phi_j)

The absolute additivity tolerance is 1e-10.

Relative tolerance is zero.

## 5. Output Semantics

All feature attribution values are expressed in log-odds space.

Positive contributions increase the model output relative
to the reference baseline.

Negative contributions decrease the model output relative
to the reference baseline.

Zero contributions leave the reconstructed output unchanged.

The probability corresponding to the reconstructed log-odds
is obtained through the sigmoid transformation.

Individual log-odds contributions are not additive probability
contributions.

## 6. Background Reference Interpretation

The baseline represents the trained model output at the mean
of the selected transformed training-background observations.

Because the model output is linear, this is numerically
equivalent to the mean background log-odds.

The sigmoid of the baseline log-odds is not necessarily equal
to the mean of the background probabilities.

## 7. Missingness-Aware Attributions

Original feature availability is preserved separately from
the numerical model input.

A feature that was originally missing may receive a nonzero
mathematical attribution after training-median imputation.

Such a contribution describes the effect of the imputed
numerical input and must not be represented as observed
real-world evidence.

## 8. Validation

The implementation verifies:

- Reference background identity.
- Model registry binding.
- Preprocessing parameter binding.
- Validated model interface evidence.
- Original feature ordering.
- Individual feature contribution formulas.
- Model output equivalence.
- Additive output reconstruction.
- Probability transformation.
- Original feature availability preservation.
- Deterministic artifact reconstruction.
- Source and artifact preservation.

## 9. Experimental Outputs

The expected artifact inventory includes 32 local explanations,
each containing 12 feature attributions.

The total expected feature attribution count is 384.

Signed and absolute attribution diagnostics are recorded to
support subsequent multimodal aggregation experiments.

## 10. Research Boundaries

Actual mathematical explanations are generated using a trained
synthetic reference model.

The method provides exact linear attribution.

It does not execute the SHAP library, LIME or Integrated Gradients.

It does not establish causal relationships.

The generated records are internal research artifacts and are not
yet integrated into the canonical explanation contract.

No new model training, preprocessing fitting, held-out test
predictive evaluation or clinical assessment is performed.

Exact additivity does not establish all aspects of explanation
quality or generalization.
