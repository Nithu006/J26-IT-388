# C4 — Reference Model Artifact Registry

## 1. Purpose

The reference model registry provides versioned,
integrity-verified publication and resolution of
Component 4 synthetic reference model artifacts.

It separates model development from subsequent
prediction provider execution.

## 2. Registry release

- Registry schema: reference-registry-v1.0.0
- Release version: 1.0.0
- Dataset: DS11
- Target: REF-TARGET001
- Data origin: synthetic

The release contains Logistic Regression,
Random Forest, XGBoost and MLP artifacts.

The provisional model selection is obtained from
the verified comparative evaluation report.

## 3. Model identity

Every registry model entry includes:

- Model ID
- Model version
- Artifact format
- Preprocessing profile
- Model digest
- Manifest digest
- Validation report digest
- Release-relative artifact paths

Existing development artifacts are preserved.

## 4. Shared assets

The registry release contains verified copies of:

- Preprocessing parameters and manifest
- Feature and target configurations
- Model comparison configuration and report
- Registry configuration
- Existing dependency lock file

The Python and relevant package versions at
publication are recorded in the registry index.

## 5. Publication protocol

Publication uses:

1. Existing model evidence verification
2. Explicit release version
3. Cooperative exclusive publication lock
4. Temporary staging directory
5. File size and SHA-256 verification
6. Provenance linkage validation
7. Source preservation verification
8. Final same-filesystem directory publication

Existing release directories are not overwritten.

Interrupted processes may leave a lock or temporary
directory requiring inspection.

The publication mechanism is not a distributed
transaction or crash-durable storage system.

## 6. Artifact integrity

Each registered file has a SHA-256 digest and
recorded byte count.

The registry index has a separate canonical
JSON SHA-256 digest.

Missing, empty, modified and unexpected files
are rejected during registry verification.

Symbolic links and directory junctions are not
permitted within a release.

## 7. Model resolution

Explicit model resolution requires an existing
model ID and model version.

Selected-model resolution reads the provisional
selection recorded in the registry.

Unknown models, incompatible versions and mismatched
runtime dependencies are rejected.

Automatic model fallback is disabled.

## 8. Standalone-first architecture

An already published registry can be verified
without accessing the original training dataset.

The registry reader uses standard-library dependencies.

Runtime dependency inspection does not load the
registered models.

Prediction execution will be introduced through
the trained reference prediction provider.

## 9. Security considerations

A registry digest may be pinned to a separately
trusted expected value.

Hashes establish consistency with the recorded
contents, not independent creator authentication.

Joblib model artifacts must originate from trusted
local sources.

The registry is not a replacement for signed
artifact distribution or access-controlled storage.

## 10. Research limitations

All registered models remain synthetic benchmark
reference models.

Registry validation does not establish:

- Clinical validity
- Real-world generalization
- Probability calibration
- Model prediction correctness on new inputs
- Explanation faithfulness
- External artifact authenticity

The reserved test partition remains unevaluated.
