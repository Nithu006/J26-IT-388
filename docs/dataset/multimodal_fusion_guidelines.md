# Multimodal Fusion Dataset Guidelines

Dataset ID: DS05

Version: 0.1.0

Contract Version: fusion-v0.1.0

Status: Provisional integration contract

## 1. Purpose

DS05 provides a standardized interface for aligning
multilingual text, screenshot, visual image and
behavioral data for multimodal prediction.

The dataset supports Component 3 prediction development
and Component 4 explainability and longitudinal analysis.

## 2. Unit of Analysis

Each fusion record represents one participant within
one defined temporal window.

The current implementation uses DS04 calendar-month
behavioral windows as the temporal foundation.

One fusion record is generated per behavioral window.

## 3. Source Datasets

DS05 integrates references from:

- DS01: Participant Registry
- DS01-B: Common Observation Registry
- DS02: Multilingual Text Dataset
- DS03: Screenshot and Visual Image Dataset
- DS04: Behavioral and Temporal Feature Dataset

Source records are referenced rather than duplicated.

## 4. Identifier Standards

Each fusion record contains a unique fusion_id.

The current synthetic implementation maps:

WIN001 to FUS001

WIN002 to FUS002

This mapping is valid for the current one-record-per-
window contract.

Future implementations may require separate fusion
identifiers for multiple model input configurations
or prediction cutoffs within the same window.

## 5. Participant Alignment

All referenced observations, images and behavioral
records must belong to the same participant.

Participant consent and participation eligibility
must be checked.

## 6. Temporal Alignment

Original content timestamps determine the temporal
window assignment.

Window start is inclusive.

Window end is exclusive.

Submission timestamps are used to check whether
content was submitted before or at the prediction cutoff.

The initial prediction cutoff equals the window end.

Unknown content timestamps must not be replaced
with submission timestamps.

## 7. Unknown-Time Evidence

Observations with unknown original content timestamps
are excluded from time-aligned modality inputs.

They may be retained as audit references within
their submission window.

Audit references are not prediction evidence.

## 8. Modality Groups

The current interface defines three modality groups:

- Text
- Image
- Behavior

Screenshot and visual-only images are included in
the image modality.

OCR text extracted from a screenshot must retain
its relationship to the source image.

OCR and source screenshot content must not be
treated as independent observations without
methodological justification.

## 9. Modality Availability

Each modality contains an availability flag.

The modality mask uses:

1 for available data.

0 for unavailable data.

The modality mask does not indicate model confidence,
clinical relevance or prediction reliability.

## 10. Availability Status

Complete:

All three modality groups are available.

Partial:

One or two modality groups are available.

Unavailable:

No modality groups are available.

Modality availability is distinct from behavioral
coverage completeness.

## 11. Missing Modalities

Missing modalities must be represented explicitly.

Unavailable input must not be replaced with
fabricated observations.

Missing behavioral data must not be interpreted
as confirmed inactivity.

All-missing windows are retained for temporal
continuity but must not produce evidence-based
predictions.

## 12. Behavioral Provenance

The initial DS04 behavioral features are simulated
aggregate values.

DS05 preserves behavioral coverage information,
aggregation origin and feature version.

Simulated behavioral values must not be represented
as observed participant activity.

## 13. Prediction Cutoff and Data Leakage

Content submitted after the prediction cutoff
must not be included in historical fusion records.

Original content timestamps alone are insufficient
to establish feature availability.

Future production implementations must record:

- Feature extraction completion time.
- Behavioral aggregate availability time.
- Processing and model versions.
- Prediction execution time.

The current synthetic implementation does not
verify actual feature availability timestamps.

## 14. Feature Integration

DS05 is a reference-based multimodal input manifest.

It does not currently contain:

- Text embeddings.
- Image embeddings.
- OCR model outputs.
- Normalized behavioral feature vectors.
- Fused feature tensors.
- Prediction probabilities.
- Clinical ground-truth labels.

These elements require separate processing and
model-specific contracts.

## 15. Explainability Integration

Component 4 must retain access to source evidence
used by the actual Component 3 prediction model.

Future explanation records should identify:

- Prediction identifier.
- Model version.
- Fusion record identifier.
- Available and used modalities.
- Source observation references.
- Source image references.
- Behavioral feature references.
- Model-specific attribution results.

Input availability must not be confused with
actual model contribution.

## 16. Validation Requirements

Fusion records must satisfy:

- JSON schema validation.
- Participant relationship validation.
- Temporal window validation.
- Observation reference validation.
- Image reference validation.
- Behavioral reference validation.
- Modality mask consistency.
- Data quality consistency.
- Source dataset consistency.
- Duplicate identifier prevention.

## 17. Synthetic Dataset Limitations

The current fusion dataset is generated from
small synthetic source datasets.

Most temporal windows contain behavioral data only.

The current aligned dataset is not sufficient for
training or evaluating a generalizable multimodal
mental health prediction model.

Synthetic records are intended for software
development and component integration testing.

## 18. Integration Status

The DS05 contract remains provisional until
Component 3 confirms its feature extraction,
fusion architecture and prediction interface.

Actual model input requirements may require
additional modality groups, embeddings,
feature masks and provenance metadata.

No clinical prediction labels are generated
by the current fusion dataset generator.
