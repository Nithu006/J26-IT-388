# C4 Reference Explanation Sample Preparation

## 1. Purpose

The explanation sample preparation layer provides reproducible
synthetic input collections for Component 4 explainability
experiments.

It separates explanation background data from explanation
evaluation data without retraining existing predictive models.

## 2. Architecture

Interface version: reference-explanation-samples-v1.0.0

Dataset: DS11

Dataset version: 1.0.0

Split version: 1.0.0

Reference model registry release: 1.0.0

Execution mode: standalone

## 3. Sampling Specification

| Property                     | Background | Evaluation |
| ---------------------------- | ---------- | ---------- |
| Partition                    | train      | validation |
| Observations                 | 64         | 32         |
| Distinct participants        | 64         | 32         |
| Observations per participant | 1          | 1          |
| Selection seed               | 42         | 42         |
| Replacement                  | No         | No         |
| Label-based selection        | No         | No         |

Selection uses SHA-256-based deterministic ranking.

Participant ranking and observation ranking use separate
hash domains. Identifiers provide deterministic tie-breaking.

The eight first deterministically ranked evaluation observations
are reserved for explanation stability experiments.

Stability experiment seeds are 42, 43, 44, 45 and 46.

## 4. Preprocessing

The preparation layer reuses verified preprocessing parameters
from the frozen reference model registry.

Two numerical profiles are maintained:

- logistic_regression: median imputation and standardization.
- random_forest: median imputation without standardization.

Logistic Regression and MLP use the standardized profile.

Random Forest and XGBoost use the unscaled profile.

No preprocessing parameter fitting is performed.

Original feature availability masks are preserved separately
from imputed numerical values.

## 5. Provenance and Integrity

Each generated sample artifact records:

- Dataset and split versions.
- Feature schema identity.
- Reference model registry identity.
- Explanation protocol file digest.
- Source file digests.
- Preprocessing parameter identity.
- Participant and observation identifiers.
- Original numerical inputs.
- Original availability masks.
- Imputed feature identifiers.
- Transformed model-input representations.
- Sample artifact digest.

Existing artifacts cannot be silently overwritten.

The validation workflow independently reconstructs the artifact
and verifies deterministic equivalence.

## 6. Standalone Independence

The sample preparation workflow requires no connection
to Components 1, 2 or 3.

No external adapters or services are invoked.

No automatic model substitution or fallback is performed.

## 7. Held-Out Test Boundary

DS11 stores feature records from all partitions within
one shared JSONL source file.

Integrity checking accesses shared source bytes.
Split assignment metadata includes held-out observation
and participant identifiers.

Only selected training and validation feature records
are deserialized for explanation preparation.

Test feature records are not deserialized into explanation
inputs.

Target label files are not opened.

Physical test-file isolation is not established.

No held-out predictive evaluation is performed.

## 8. Research Limitations

All prepared samples originate from synthetic numerical data.

Participant-disjoint sampling reduces participant
overrepresentation but does not establish population
representativeness.

The sampling process is not based on outcome labels
and is not guaranteed to produce class-balanced samples.

No actual explanation generation is performed in this stage.

Explanation fidelity, stability and interpretability remain
subject to subsequent experimental evaluation.

No clinical assessment or real-world validity is established.
