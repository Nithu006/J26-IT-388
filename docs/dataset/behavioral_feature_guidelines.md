# Behavioral and Temporal Feature Guidelines

Dataset ID: DS04

Version: 0.1.0

Status: Provisional integration contract

## 1. Purpose

DS04 provides a standardized interface for transferring
participant-level behavioral and temporal features from
Component 2 to Components 3 and 4.

The dataset supports multimodal fusion, longitudinal
analysis, personalized baseline modeling and temporal
explainability.

## 2. Unit of Analysis

Each record represents one participant within a defined
time window and platform scope.

The initial development dataset uses calendar-month
windows.

## 3. Temporal Boundaries

All time windows use the Asia/Colombo timezone.

Window start is inclusive.

Window end is exclusive.

Original content timestamps must be distinguished from
submission and processing timestamps.

Unknown content timestamps must not be replaced with
submission timestamps.

## 4. Posting Activity

Post count represents observed posting events within
the covered period.

Active days represent covered days containing at least
one observed posting event.

Posts per day is calculated as:

post_count / covered_days

Duplicate events must be removed before aggregation.

## 5. Late-Night Activity

The provisional late-night interval is:

00:00 inclusive to 05:00 exclusive, local time.

Late-night post ratio is calculated as:

late_night_post_count / post_count

The ratio is undefined when post count is zero.

The late-night interval is a configurable research
definition, not a clinical threshold.

## 6. Social Interactions

Interaction count represents observed interactions
within the covered period.

The exact event types must be agreed with Component 2
before real-data integration.

Platform-specific interaction semantics must be
documented.

## 7. Data Coverage

Expected days represent the duration of the window.

Covered days represent days with verified observation
coverage.

Missing days represent days without verified coverage.

Coverage ratio is calculated as:

covered_days / expected_days

Coverage must not include pre-enrollment periods.

## 8. Missing Data

Zero activity and unavailable activity are distinct.

Unavailable windows must contain null feature values.

Partial windows contain observed or simulated counts
within the covered period.

Partial coverage must be considered during downstream
analysis.

Missing values must not automatically be replaced
with zero.

## 9. Data Provenance

Simulated aggregate records are explicitly marked as
simulated_aggregate.

They do not claim to have been calculated from actual
social media events.

Observed-event aggregates require traceable source
evidence.

The current synthetic aggregate dataset is not derived
from the existing twelve observation records.

## 10. Personal Baselines

Personal baseline calculations are performed in
Component 4.

Only information available before the prediction
cutoff may be used for baseline construction.

Future observations must not influence historical
predictions.

Baseline estimation methods will be defined during
the longitudinal modeling phase.

## 11. Clinical Interpretation

Behavioral changes do not establish a mental health
condition.

Posting frequency, late-night activity and interaction
changes may have multiple non-clinical explanations.

All outputs are research-oriented evidence for
professional review.

## 12. Privacy and Ethics

Only authorized and appropriately protected activity
data may be used in real-data implementations.

Private conversations and third-party information
require additional privacy safeguards.

Participant consent and approved research procedures
must be followed.

## 13. Synthetic Development Dataset

The initial dataset contains six synthetic participants
and twelve monthly windows per participant.

A fixed random seed is used for reproducibility.

The simulated scenarios include stable activity,
increasing activity, decreasing activity, temporary
changes and missing-data periods.

These scenarios are intended for software development
and validation only.

They must not be treated as clinical training labels
or real-world research findings.

## 14. Integration Status

The DS04 interface remains provisional until the
Component 2 feature definitions, platform scope,
coverage methodology and output contract are confirmed.
