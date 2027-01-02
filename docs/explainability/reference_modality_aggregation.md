# C4 Reference Multimodal Attribution Aggregation

## Purpose

Step 3.8 converts feature-level explanations from the completed
reference explainability experiments into three modality-level
contribution records for every model-method-observation route.

The experiment uses the frozen synthetic DS11 validation observations.
It does not generate new predictions or feature explanations, train
models, infer real-person mental health, or perform clinical assessment.

## Source contracts

The four source artifacts are stored under
artifacts/explainability/<source>/v1.0.0/attributions.json:

- reference_linear_attributions
- reference_tree_shap
- reference_integrated_gradients
- reference_model_agnostic

Their corresponding JSON validation reports are stored in
reports/explainability/<source>_report.json.

The generator verifies embedded artifact and report digests, source
registry and sample identity, ordered feature names, route identity,
observation coverage, original numerical reconstruction and missing
feature provenance. If a previous report explicitly declares an
artifact content or file digest, it must match; if no such field was
declared, the source metadata explicitly records not_declared.
No prior report is modified.

The frozen explanation context is used only to access the registered
identities and frozen sample rows and preprocessed matrices. No
model prediction function or explanation algorithm is invoked.

## Modality mapping

Text:
- text_sentiment_score
- text_negative_affect_score
- text_positive_affect_score
- text_topic_variability

Image:
- image_ocr_sentiment_score
- image_visual_affect_score
- image_content_variability
- image_ocr_text_density

Behavior:
- behavior_posting_frequency
- behavior_activity_variability
- behavior_interaction_frequency
- behavior_posting_regularity

Every feature belongs to exactly one modality in the frozen order.

## Mathematical aggregation

Let a_i be a signed contribution from the original source explanation.

For each modality m:

- Signed contribution S_m = sum(a_i).
- Absolute attribution mass A_m = sum(abs(a_i)).
- Absolute net contribution = abs(S_m).
- Positive mass = sum of positive contributions.
- Negative mass = sum of magnitudes of negative contributions.
- Normalized attribution share = A_m / sum(A_k), if total mass > 0.
- Cancellation fraction = 1 - abs(S_m)/A_m, if A_m > 0.

The signed and absolute decompositions are both conserved.

When total mass is exactly zero, all normalized shares are null
and there is no dominant modality. When a particular modality's
mass is zero, its cancellation and imputation-mass fractions are
null. These values are not treated as zero or as missing features.

Dominant modalities are selected by maximum normalized absolute
share. Ties within 1e-12 share units are retained.

## Missing-feature provenance

For each modality, the records retain observed and imputed feature
identifiers, counts, availability fraction, observed/imputed signed
contributions and observed/imputed absolute masses.

A modality with no observed feature values can have nonzero model
attribution through its imputed numerical inputs. Such attribution
is not evidence that any missing feature was observed.

The aggregation does not zero imputed contributions, hide them or
redistribute their magnitude to observed modalities.

## Output semantics

Source attribution output spaces remain unchanged:

- Logistic Regression exact attribution: log-odds.
- Random Forest TreeSHAP: probability.
- XGBoost TreeSHAP: raw margin.
- MLP Integrated Gradients: probability.
- Kernel SHAP: probability.
- LIME: local surrogate contribution in probability-output units.

For non-LIME explanations the source reconstructed model output is
preserved, including the source's own approximation error. For LIME,
the source local surrogate reconstruction is preserved. Its intercept
is not the original model probability baseline, and its fidelity
references are retained without discarding unsuccessful rows.

Normalized absolute shares describe relative attribution magnitudes
within an explanation. They are not modality probabilities,
causal effects, global feature importance, or newly computed
group Shapley values. The report keeps raw measures separated by
model-method-output route. LIME fidelity-passed subsets are reported
separately alongside all-observation summaries.

## Validation

The generation and validation scripts verify all source inputs and
all modality-level records. Independent scalar checks verify total
signed and absolute mass, positive/negative decomposition,
availability, observed/imputed conservation, normalized shares,
zero-mass handling and source reconstruction.

The validator rebuilds the entire aggregation deterministically
from the original explanation artifacts. No source explanation is
rerun and no new trained-model inference is performed.

## Generated assets

- artifacts/explainability/reference_modality_aggregation/v1.0.0/aggregations.json
- reports/explainability/reference_modality_aggregation_report.json
- reports/explainability/reference_modality_aggregation_report.md

Expected count: 12 model-method routes, 384 observation-level
aggregations, 4608 source feature contributions and 1152
modality-level records.

## Research limitations and engineering decisions

Summing individual feature attributions by modality is a descriptive
aggregation technique, not a new Shapley game over modality groups.
Absolute attribution mass is preferred to absolute net contribution
for normalized shares because the latter cancels opposite signs.

The zero-mass policy, exact feature grouping, tie tolerance and
separate LIME fidelity-passed summaries are explicit engineering
decisions for the synthetic reference experiment.

No numerical attribution ranking across incompatible output
spaces is created. Real-world generalization, clinical validity,
causal interpretation and expert validation remain unevaluated.
