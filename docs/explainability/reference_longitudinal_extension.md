# C4 — Step 3.9A: Supplementary longitudinal explanation experiment

## Motivation and protocol amendment

The original frozen DS11 validation sample had 32 distinct synthetic participants and zero repeated participants. The original Step 3.9 engine passed its implementation checks with limitations, but the data supported no actual temporal comparisons. Preserve that result and every preceding artifact. This additional, exploratory experiment addresses the temporal coverage gap without modifying the original protocol, split, sample, preprocessing, registry or explanatory outputs.

Amendment: `reference-longitudinal-cohort-amendment-v1.0.0`. Select eight synthetic validation participants with four consecutive eligible observation windows each; use the same 64 training-background observations, feature order, train-only preprocessing, model registry, and method parameters used in Phase 3. Selection is independent of feature values, target-label values, model outputs and attribution results. For each eligible participant, determine the earliest four-window consecutive run; rank feasible participants using the existing SHA256 rank function with domain `longitudinal_participant_v1`, seed 42, and partition `validation`; choose the first eight. Do not select alternatives if later numerical explanation generation fails. Participant and observation overlap with the original validation sample is measured, not prohibited: these are two exploratory analyses of the same validation split, not independent cohorts.

## Architecture

- `scripts/explainability/reference_longitudinal_extension.py`: verified source gate, deterministic cohort selection, cohort freezing, numerical attribution orchestration and longitudinal artifact generation.
- `scripts/explainability/validate_reference_longitudinal_extension.py`: cohort reconstruction, full record and model-output checks, exact modality/temporal reconstruction, one deterministic algorithm replay per route, and reports.
- `tests/explainability/test_reference_longitudinal_extension.py`: synthetic fixture tests.
- `artifacts/explainability/reference_longitudinal_extension/v1.0.0/cohort.json`: separate frozen cohort; includes new cohort digest and unchanged original sample/registry/preprocessing identities.
- `artifacts/explainability/reference_longitudinal_extension/v1.0.0/longitudinal_extension.json`: 12 separate route experiments with feature records, modality records, timelines and summaries.
- `reports/explainability/reference_longitudinal_extension_report.json` and `reference_longitudinal_extension_report.md`: validation evidence.

The original model context is used to verify the registered models and expose already validated numerical methods; the context and original sample are never modified. New evaluation matrices are reconstructed from the supplementary cohort using frozen preprocessing. Descriptors still link to the original model-access validation sample; the outer artifact and cohort digest identify the separate supplementary inputs.

## Integrity

The original Step 3.9 artifact and report, original modality source linkage, frozen original sample-report linkage, registry, preprocessing, split manifest and assignments, and DS11 feature-record byte digest are verified. Original train/validation/test assignment metadata is read. The shared synthetic feature JSONL is scanned at byte level for integrity and identity; only the selected validation feature payloads are decoded. No target-label file is opened. Eligibility metadata is used, not target-label values. No test feature records are decoded or evaluated. This does not imply physical isolation of a shared source file.

Capture original artifacts, reports, locks, protocol, code and dataset source hashes; compare before and after. The new cohort and output artifact are immutable. If an output exists and differs, investigate rather than overwrite.

## Attribution algorithm reuse

- Logistic: exact linear log-odds decomposition using `calculate_exact_attributions`.
- RF and XGB: interventional TreeSHAP using `calculate_tree_shap`, preserving probability and raw-margin spaces respectively.
- MLP: probability-space Integrated Gradients using the existing adaptive schedule 256, 512, 1024, 2048 and 4096 intervals with absolute completeness tolerance 0.001. Run this route first. If numerical completeness fails, keep the frozen cohort unchanged and stop.
- All four: probability-space Kernel SHAP (seed 42; budget 512) and LIME (seed 42; 2,048 neighborhood samples; all features; existing fidelity thresholds). LIME failures remain retained, not relabeled as passing.
- Feature attribution grouping and consecutive-window delta calculations use the existing Step 3.8 and Step 3.9 interfaces. No new mathematical attribution method is introduced.

No model is fitted, substituted, or recalibrated. Each route remains separate. The same synthetic participants/windows appear across routes. Four windows yield three consecutive transitions per participant, eight participants yield 24 unique pairs, and 12 routes yield 288 route-level comparisons. These are NOT 288 independent samples. Attribution changes are descriptive numerical results, not causes, clinical outcomes, or real-person assessments.

## Execution

From the project root with the existing environment activated:

1. `python scripts/explainability/reference_longitudinal_extension.py --check --acknowledge-shared-source-scan`
2. `python scripts/explainability/reference_longitudinal_extension.py --freeze-cohort --acknowledge-shared-source-scan`
3. `python scripts/explainability/reference_longitudinal_extension.py --acknowledge-shared-source-scan`
4. `python scripts/explainability/validate_reference_longitudinal_extension.py --acknowledge-shared-source-scan`
5. `python -m pytest tests/explainability/test_reference_longitudinal_extension.py -q`

No new installation is needed. Stop on any failure; never replace old artifacts or relax the frozen algorithm parameters to achieve a pass. The explicit acknowledgement records that the source feature file is shared; it does not authorize access to real-person data.

## Expected fixed counts upon successful completion

- Participants 8; observations 32; consecutive comparisons per route 24; gapped comparisons 0.
- Routes 12; feature explanations 384; feature attributions 4608; modality records 1152; route-level comparisons 288.
- Full numerical reconstruction and model output checks cover every stored explanation.
- Deterministic explanation replay covers one observation per route (12 replays), not the full algorithm run.
- Overall status PASS_WITH_LIMITATIONS; report actual numerical fidelity, coverage and overlap, without inventing performance values.

## Boundaries

Synthetic standalone exploratory analysis only. No new training, preprocessing refit, test predictive evaluation, verified external integration, clinical validation, temporal causal inference, calendar-duration inference or real-world assessment.
