# C4 Reference Model-Agnostic Explanations

## Purpose and scope

Step 3.7 executes Kernel SHAP and LIME on each of the four
registered reference models. Both methods use a black-box
positive-class probability callback and the model's existing
preprocessed numerical input space.

This is a standalone synthetic reference experiment, not
clinical assessment or real-world validation.

## Inputs and provenance

- Dataset: DS11
- Models: c4-reference-logistic, c4-reference-random-forest,
  c4-reference-xgboost, c4-reference-mlp
- Background: 64 frozen training observations
- Evaluation: 32 frozen validation observations
- Features: 12 ordered reference features
- Positive class: 1
- Execution mode: standalone

Model access reuses the frozen registry and the verified
explanation context. The original model-access report, explanation
protocol, and dependency locks are verified and preserved.
The original source dataset and target labels are not consumed
by this explanation experiment.

The new environment lock is requirements-model-agnostic-lock.txt.
It supplements, rather than replaces, the existing locks.

## Architecture

Frozen registry and samples
    -> Verified model-access context
    -> Batched probability callback
    -> Kernel SHAP or LIME
    -> Ordered feature contributions with provenance
    -> Model-method experiment artifact
    -> Numeric validation, prediction reproduction and seeded replay
    -> JSON and Markdown experiment reports

No reference model is retrained. LIME fits only a temporary local
surrogate to the existing prediction function, not a new predictive
reference model.

## Kernel SHAP configuration

- Identity link; probability space.
- Background consists of the 64 frozen training observations.
- Coalition sampling budget: 512.
- L1 feature selection disabled.
- Scoped NumPy random seed: 42 per explanation.
- Absolute additive reconstruction tolerance: 0.0001.

The sampling budget is a requested SHAP evaluation budget, not
a guarantee of exactly 512 distinct coalitions for every input.
The baseline is the mean model output over the training background.

Each contribution is a signed estimated Shapley value in
probability space. The sum plus the baseline approximately
reconstructs the explained model output.

## LIME configuration

- Tabular classification, labels=(1,), top_labels=None.
- Continuous preprocessed inputs; no discretization.
- 2048 neighborhood samples.
- All 12 features; no feature selection.
- Gaussian perturbations centered on the observation.
- Training-background scales; Euclidean distance.
- Kernel width: 0.75 * sqrt(12).
- Random seed: 42 per explanation.
- Default LIME weighted Ridge surrogate.
- Local weighted R-squared reference: 0.80.
- Absolute local prediction error reference: 0.05.

Gaussian perturbations may create combinations outside the original
synthetic feature distribution; this is an experimental limitation.
The original model is never refitted on these perturbations.

Let z_i be the observation standardized using LIME's background-fitted
scaler, and w_i be the local surrogate coefficient.
We record both w_i and w_i * z_i. The latter is the signed contribution
relative to the zero standardized input of the local surrogate.

LIME's baseline_output is the local surrogate intercept, not the
original model's background probability. Its reconstructed_output
is the surrogate prediction. It may fall outside probability bounds
because the surrogate is a linear model; it is not clipped or
misrepresented as the original model's probability.

Low-fidelity LIME explanations are retained, flagged and summarized.
The R-squared and local prediction error references are diagnostics,
not hard acceptance gates. Surrogate numerical reconstruction,
identity, finite values and provenance remain mandatory.

## Validation

All 256 observation-method-model explanations are checked for
numerical reconstruction, identity, feature order and provenance.
The original model probabilities are re-evaluated on all frozen
evaluation observations.

A deterministic seeded explanation replay is performed on the
first frozen evaluation observation for each of eight routes.
This is a limited replay check, not a claim that all 256 explanations
were independently regenerated or that explanations are stable
under different random seeds.

The mathematical explanation algorithms also have synthetic
fixture tests. Multi-seed stability and wider quality evaluation
remain later research steps.

## Experimental outputs

- artifacts/explainability/reference_model_agnostic/v1.0.0/attributions.json
- reports/explainability/reference_model_agnostic_report.json
- reports/explainability/reference_model_agnostic_report.md

Expected counts: 128 Kernel SHAP explanations, 128 LIME explanations,
256 total explanations, 3072 feature attribution records.

## Comparison limitations

Common probability output space reduces differences caused by
model-output link functions. It does not make all attribution
semantics interchangeable. LIME coefficient products are local
surrogate contributions; Kernel SHAP values are estimated Shapley
contributions. Their baseline meanings and fidelity measures differ.

Do not interpret these attributions as causal effects, observed
evidence for imputed features, clinical findings, or real-world
generalization results.

## Engineering decisions

Seed 42 is reset independently for each observation. The specified
coalition and neighborhood budgets are preserved. Feature selection
is disabled to support all 12 features. The continuous LIME
neighborhood is centered on the observation and uses a kernel width
of 0.75 * sqrt(12); these are explicit implementation choices where
the frozen protocol does not prescribe further settings. Original
protocol settings take precedence if they differ.

## References

Lundberg, S. M., and Lee, S.-I. (2017).
A Unified Approach to Interpreting Model Predictions.
Advances in Neural Information Processing Systems 30.
https://papers.nips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html

Ribeiro, M. T., Singh, S., and Guestrin, C. (2016).
Why Should I Trust You? Explaining the Predictions of Any Classifier.
https://arxiv.org/abs/1602.04938

SHAP KernelExplainer API:
https://shap.readthedocs.io/en/latest/generated/shap.KernelExplainer.html

LIME API:
https://lime-ml.readthedocs.io/en/latest/lime.html
