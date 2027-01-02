# C4 Phase 3 — Step 3.9: Longitudinal explanation generation

## Scope

This component consumes the verified Step 3.8 multimodal aggregation artifact and its JSON validation report. It produces within-route comparisons of already generated explanations for synthetic DS11 validation observations belonging to the same participant. No model fitting, model prediction, new explanation algorithm, clinical assessment, or held-out test evaluation is performed.

## Files

- `scripts/explainability/reference_longitudinal_explanations.py`: source gate, temporal identity, timeline construction, comparisons and artifact generation.
- `scripts/explainability/validate_reference_longitudinal_explanations.py`: independent temporal/delta checks, deterministic reconstruction, JSON and Markdown reports.
- `tests/explainability/test_reference_longitudinal_explanations.py`: self-contained synthetic fixtures and negative tests.
- `artifacts/explainability/reference_longitudinal_explanations/v1.0.0/longitudinal_explanations.json`: generated, versioned output.
- `reports/explainability/reference_longitudinal_explanations_report.json` and `reference_longitudinal_explanations_report.md`: validation evidence.

## Source gate

Input artifact: `artifacts/explainability/reference_modality_aggregation/v1.0.0/aggregations.json`.
Input report: `reports/explainability/reference_modality_aggregation_report.json`.
The producer verifies embedded document digests, exact report-to-artifact byte hash linkage, positive upstream checks, synthetic origin, validation partition and registry/sample digest agreement. It checks the twelve distinct model-method-output-space routes and the same 32 observation/participant/availability-count identities across routes. The source report is the evidence of earlier registry and sample verification; this step does not reopen a model or original dataset. Both source files must remain byte-identical.

## Ordering and coverage

Group by canonical participant identifier supplied by Step 3.8. Require a consistent one-to-one relation with the participant token in each DS11 observation ID. The strict ID format `DS11-P<digits>-W<digits>` supplies a positive integer ordinal. It supplies no calendar timestamp or elapsed-time duration. If the ID format changes, update the explicit ordering contract rather than guessing.

Sort by numeric ordinal. Reject repeated observations or participant-window ordinals. For each ordered timeline, compare only adjacent *available* observations. If ordinals are 2 and 5, the gap is 3; two intermediate windows are absent from the frozen sample. This does not imply the original dataset lacks those windows. Separate gap=1 comparisons from gaps greater than one; never interpolate or insert predicted windows. Singletons remain in the artifact with an empty comparison array.

For N=32 windows and P distinct participants, the number of available comparisons per route is N-P. 12 routes repeat those same comparisons, not 12 independent cohorts. If no repeated participant is present, the coverage status is NO_REPEATED_PARTICIPANTS and meaningful transition checks are not evaluated. GAPPED_ONLY means no consecutive comparisons; PARTIAL_SAMPLED_WINDOWS indicates some consecutive comparisons, not complete longitudinal coverage.

## Mathematics

For available windows a, b and modality m:

- Signed delta: C_m(b) - C_m(a).
- Absolute mass delta: M_m(b) - M_m(a).
- Share delta: S_m(b) - S_m(a), where S_m = M_m / sum_j M_j; undefined when either endpoint has zero total mass.
- Redistribution: 0.5 * sum_m |S_m(b) - S_m(a)|, in [0,1] for defined shares.
- Change in reconstructed output equals the change in baseline plus the sum of signed contribution deltas, up to 1e-9 absolute tolerance.
- Model output change is retained separately from reconstructed output change, including their difference. LIME reconstructed outputs are local surrogate outputs and can differ from the model.
- Model probability changes are separately recorded, not equated with raw-margin/log-odds attribution changes.
- Both endpoint LIME quality-reference status is true only if both source records passed; failed comparisons remain present, with separate fidelity-passed descriptive counts.
- Feature availability counts and observed/imputed attribution masses are retained; imputed numerical effects are not evidence of observed behavior.

The producer retains signed effects in each route's original output space; it does not pool disparate methods or scales. Share redistribution is descriptive, not a probability, causal effect, significance test, or clinical change.

## Validation and reproducibility

Run the generator with `--check` first. This builds the full result in memory but writes no files. Then generate the artifact and validate it. The validator checks chronological order, unique identities, actual gap counts, delta arithmetic, null share behavior and exact full reconstruction from the source. Source and artifact byte hashes cannot change during validation. Outputs are created once, left untouched if byte-identical, and rejected if different; use a reviewed version increment rather than overwrite. A partially written file is not a valid artifact and must be investigated before rerunning.

The report explicitly identifies actual temporal coverage; absence of repeated windows does not justify claiming temporal explanation performance. A broader consecutive-window experiment, if needed, requires a documented protocol amendment and a separately frozen validation-only synthetic cohort.

## Research limitations

This is a synthetic, sampled, standalone numerical explanation experiment. No conclusions about actual people, mental-health outcomes, causal relationships, real-world transfer, predictive test performance, or actual upstream compatibility follow. No additional packages or modifications to the previous artifacts are necessary.
