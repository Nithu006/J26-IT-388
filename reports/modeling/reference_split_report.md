# DS11 Participant-Level Split Report

Status: PASS_WITH_LIMITATIONS

## Partition Summary

| Partition | Participants | Windows | Eligible | Excluded |
|---|---|---|---|---|
| train | 210 | 2520 | 2453 | 67 |
| validation | 45 | 540 | 522 | 18 |
| test | 45 | 540 | 527 | 13 |

## Eligible Class Distribution

| Partition | Class 0 | Class 1 | Positive Rate |
|---|---|---|---|
| train | 1439 | 1014 | 0.4134 |
| validation | 336 | 186 | 0.3563 |
| test | 315 | 212 | 0.4023 |

## Leakage Diagnostics

- Participant overlap: {'train_validation': 0, 'train_test': 0, 'validation_test': 0}
- Observation overlap: {'train_validation': 0, 'train_test': 0, 'validation_test': 0}
- Exact vector groups across partitions: 0
- Observations in cross-partition vector groups: 0

## Warnings

No warnings under configured diagnostics.

## Research Boundaries

Participant isolation does not establish complete leakage prevention.

Actual social media content and near-duplicate content have not been evaluated.

No preprocessing or model training was performed.

The dataset remains synthetic and nonclinical.
