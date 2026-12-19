# Dataset Quality Report

Project: J26-IT-388

Status: PASS_WITH_LIMITATIONS

## Dataset Inventory

| Dataset | Records |
|---|---:|
| DS01 | 6 |
| DS01-B | 12 |
| DS02 | 7 |
| DS03 | 4 |
| DS04 | 72 |
| DS05 | 72 |
| DS06 | 72 |
| DS07 | 72 |
| DS08 | 72 |
| DS09 | 72 |
| DS10-P | 300 |
| DS10-W | 3600 |
| DS10-S | 300 |

## Audit Results

| Check | Description | Status |
|---|---|---|
| DQ001 | Dataset inventory and readability | PASS |
| DQ002 | Required schemas and assets | PASS |
| DQ003 | Existing cumulative validation | PASS |
| DQ004 | Exact record duplicate detection | PASS |
| DQ005 | Participant referential integrity | PASS |
| DQ006 | DS10 participant split isolation | PASS |
| DQ007 | DS10 temporal integrity | PASS |
| DQ008 | DS06 prediction chronology | PASS |
| DQ009 | DS10 synthetic provenance | PASS |
| DQ010 | Synthetic scenario overlap | WARNING |
| DQ011 | Model preprocessing leakage | NOT_EVALUATED |
| DQ012 | Model target leakage | NOT_EVALUATED |
| DQ013 | Cross-split content leakage | NOT_EVALUATED |
| DQ014 | Actual upstream compatibility | NOT_EVALUATED |
| DQ015 | Clinical and expert validation | NOT_EVALUATED |
| DQ016 | Real-world generalization | NOT_EVALUATED |

## Limitations

This report evaluates the synthetic development dataset foundation.

It does not establish clinical validity or actual upstream model compatibility.

See the JSON report for detailed results.
