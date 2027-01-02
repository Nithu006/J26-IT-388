---

# Dataset Dictionary Update - Step 8

## Document Update Information

- Latest Document Version: 0.6.0
- Current Phase: Phase 1.1 - Dataset Preparation
- Current Implementation: Step 8
- Dataset Added: DS06
- Implementation Status: Pending local validation
- Integration Status: Provisional
- Data Origin: Synthetic

This update supersedes earlier document status,
dataset inventory and current validation command
entries where applicable.

Previous dataset definitions remain unchanged.

## Updated Dataset Architecture

| Dataset ID | Dataset Name | Responsibility |
|---|---|---|
| DS01 | Participant Registry | Shared |
| DS01-B | Common Observation Registry | Shared |
| DS02 | Multilingual Text Dataset | Component 1 / Shared |
| DS03 | Screenshot and Visual Image Dataset | Component 1 / Component 3 |
| DS04 | Behavioral and Temporal Feature Dataset | Component 2 |
| DS05 | Multimodal Fusion Dataset | Component 3 / Component 4 |
| DS06 | Longitudinal Prediction Dataset | Component 4 |
| DS07 | Explainability Reference Dataset | Component 3 / Component 4 |
| DS08 | Explanation Evaluation Dataset | Component 4 |
| DS09 | Decision Support Evaluation Dataset | Component 4 |
| DS10 | Synthetic Development Dataset | Component 4 |

## Additional Identifier Standards

| Identifier | Example | Description |
|---|---|---|
| prediction_id | PRD001 | Unique longitudinal prediction record identifier |
| scenario_id | SCN001 | Unique synthetic temporal scenario identifier |

Current synthetic identifier mapping:

WIN001 -> FUS001 -> PRD001

The mapping is specific to the current
one-record-per-window development contract.

Future model integrations may require multiple
prediction records for the same fusion window.

---

# DS06 - Longitudinal Prediction Dataset

## Dataset Information

- Dataset ID: DS06
- Dataset Name: Longitudinal Prediction Dataset
- File: data/synthetic/longitudinal_predictions.jsonl
- Schema: data/schemas/longitudinal_predictions.schema.json
- Format: JSON Lines
- Primary Key: prediction_id
- Foreign Keys: participant_id, fusion_id, window_id
- Self-referencing Keys: previous_window_record_id, previous_valid_prediction_id
- Source Dataset: DS05
- Contract Version: longitudinal-v0.1.0
- Score Definition Version: provisional-signals-v0.1.0
- Current Data Origin: Synthetic
- Integration Status: Provisional

## Purpose

DS06 maintains participant-specific chronological
prediction records for longitudinal analysis.

It provides the dataset foundation for personalized
baseline estimation, adaptive scoring, temporal
change detection, explainability and decision support.

## Unit of Analysis

One participant within one defined fusion window.

The current implementation uses monthly windows.

All fusion windows are retained, including windows
without numerical predictions.

## Main Field Definitions

| Field                    | Type             | Description                                      |
| ------------------------ | ---------------- | ------------------------------------------------ |
| prediction_id            | string           | Unique longitudinal prediction record identifier |
| participant_id           | string           | DS01 participant reference                       |
| fusion_id                | string           | DS05 fusion record reference                     |
| window_id                | string           | DS04 temporal window reference                   |
| window_start             | datetime         | Inclusive temporal window start                  |
| window_end               | datetime         | Exclusive temporal window end                    |
| prediction_cutoff        | datetime         | Latest permitted input cutoff                    |
| prediction_generated_at  | datetime or null | Prediction generation timestamp                  |
| prediction_status        | string           | Prediction availability or execution status      |
| scores                   | object           | Numerical prediction indicator values            |
| uncertainty              | object           | Prediction uncertainty metadata                  |
| input_information        | object           | Available and used modality information          |
| model_information        | object           | Model and score definition provenance            |
| longitudinal_information | object           | Historical sequence and prediction references    |
| data_quality             | object           | Input availability and coverage metadata         |
| provenance               | object           | Contract and synthetic scenario information      |
| data_origin              | string           | Synthetic or approved real data                  |
| is_clinical_assessment   | boolean          | Always false                                     |

## Prediction Status Values

| Value              | Description                                      |
| ------------------ | ------------------------------------------------ |
| generated          | Numerical prediction output available            |
| insufficient_input | Prediction unavailable due to insufficient input |
| failed             | Prediction processing failed                     |
| not_generated      | Prediction has not been generated                |

The initial generator produces generated and
insufficient_input statuses only.

## Prediction Score Fields

| Field                          | Type           | Range | Description                                |
| ------------------------------ | -------------- | ----- | ------------------------------------------ |
| overall_risk_score             | number or null | 0-1   | Overall model-estimated risk-related score |
| stress_signal_score            | number or null | 0-1   | Stress-related signal score                |
| anxiety_signal_score           | number or null | 0-1   | Anxiety-related signal score               |
| low_mood_signal_score          | number or null | 0-1   | Low-mood-related signal score              |
| social_withdrawal_signal_score | number or null | 0-1   | Social withdrawal-related signal score     |
| sleep_disturbance_signal_score | number or null | 0-1   | Sleep disturbance-related signal score     |

The current score definitions are provisional.

All unavailable prediction scores must be null.

Zero must not be used as a replacement for
missing prediction values.

The scores do not represent clinical diagnoses
or validated psychological measurements.

## Uncertainty Fields

| Field             | Type           | Description                           |
| ----------------- | -------------- | ------------------------------------- |
| available         | boolean        | Indicates uncertainty availability    |
| uncertainty_score | number or null | Normalized uncertainty value          |
| method            | string         | Uncertainty generation method         |
| is_calibrated     | boolean        | Indicates verified calibration status |

### Uncertainty Method Values

| Value           | Description                                     |
| --------------- | ----------------------------------------------- |
| simulated       | Artificial development uncertainty              |
| model_estimated | Uncertainty produced by a model-specific method |
| not_available   | No uncertainty estimate available               |

The initial uncertainty values are simulated
and uncalibrated.

They must not be interpreted as statistical
confidence or clinical reliability.

## Input Information Fields

| Field                   | Type           | Description                                      |
| ----------------------- | -------------- | ------------------------------------------------ |
| available_modality_mask | object         | Available text, image and behavior modalities    |
| used_modality_mask      | object or null | Modalities actually used by the prediction model |
| modality_usage_verified | boolean        | Actual model modality usage verification status  |

Each modality mask contains:

| Field    | Type    | Description                           |
| -------- | ------- | ------------------------------------- |
| text     | integer | Text modality indicator: 0 or 1       |
| image    | integer | Image modality indicator: 0 or 1      |
| behavior | integer | Behavioral modality indicator: 0 or 1 |

Available modalities must not be confused with
actual model usage or model contribution.

The initial used_modality_mask is null.

The synthetic generator does not perform actual
multimodal inference.

## Model Information Fields

| Field                    | Type    | Description                                           |
| ------------------------ | ------- | ----------------------------------------------------- |
| model_name               | string  | Model or generator identifier                         |
| model_version            | string  | Model or generator version                            |
| prediction_origin        | string  | Simulated or Component 3 model output                 |
| score_definition_version | string  | Version of prediction score definitions               |
| is_trained_model         | boolean | Indicates whether a trained model produced the output |

### Current Model Metadata

| Field                    | Value                          |
| ------------------------ | ------------------------------ |
| model_name               | synthetic_trajectory_generator |
| model_version            | simulator-v0.1.0               |
| prediction_origin        | simulated                      |
| score_definition_version | provisional-signals-v0.1.0     |
| is_trained_model         | false                          |

### Prediction Origin Values

| Value            | Description                          |
| ---------------- | ------------------------------------ |
| simulated        | Artificial prediction fixture        |
| component3_model | Actual Component 3 prediction output |

The current dataset supports synthetic development
records only.

## Longitudinal Information Fields

| Field                                | Type           | Description                                       |
| ------------------------------------ | -------------- | ------------------------------------------------- |
| sequence_index                       | integer        | Chronological position within participant history |
| previous_window_record_id            | string or null | Immediately preceding longitudinal window record  |
| previous_valid_prediction_id         | string or null | Most recent earlier generated prediction          |
| days_since_previous_valid_prediction | number or null | Elapsed days between prediction cutoff timestamps |
| is_first_window                      | boolean        | Indicates the first participant window            |

Historical references must belong to the same
participant.

Previous window references may identify records
without generated predictions.

Previous valid prediction references must identify
earlier records with generated predictions.

The first participant window has null historical
references and null elapsed prediction time.

## Data Quality Fields

| Field                         | Type    | Description                                     |
| ----------------------------- | ------- | ----------------------------------------------- |
| available_modality_count      | integer | Number of available modality groups             |
| availability_status           | string  | Complete, partial or unavailable                |
| behavior_coverage_ratio       | number  | Behavioral data coverage ratio                  |
| has_simulated_behavior        | boolean | Simulated behavioral data indicator             |
| feature_availability_verified | boolean | Actual feature availability verification status |

These fields are inherited from DS05.

Modality availability and coverage do not establish
clinical validity or prediction accuracy.

## Provenance Fields

| Field            | Type           | Description                                     |
| ---------------- | -------------- | ----------------------------------------------- |
| contract_version | string         | Longitudinal dataset contract version           |
| source_dataset   | string         | Source dataset identifier: DS05                 |
| scenario_id      | string or null | Synthetic scenario identifier                   |
| scenario_name    | string or null | Synthetic scenario description                  |
| timestamp_basis  | string         | Simulated or observed execution timestamp basis |

## Synthetic Scenario Definitions

| Scenario ID | Participant | Scenario Name                    |
| ----------- | ----------- | -------------------------------- |
| SCN001      | P001        | gradual_increase                 |
| SCN002      | P002        | gradual_decrease                 |
| SCN003      | P003        | stable_low                       |
| SCN004      | P004        | sudden_increase_and_recovery     |
| SCN005      | P005        | fluctuating_with_missing_windows |
| SCN006      | P006        | persistent_elevated              |

Scenario metadata is intended for software testing.

It must not be used as clinical ground truth
or as a predictive input feature.

## Temporal Alignment Rules

Prediction records inherit their temporal window
boundaries and prediction cutoff from DS05.

Participant histories must be chronologically ordered.

Current monthly windows must be contiguous
and non-overlapping.

Prediction generation timestamps must not precede
their prediction cutoff.

Current prediction generation timestamps are simulated.

Actual feature availability and model execution
timestamps require future integration.

## Missing Prediction Rules

A fusion record without available modalities
must retain a longitudinal record.

The initial status is insufficient_input.

All prediction scores remain null.

Uncertainty remains unavailable.

No generation timestamp is assigned.

Missing prediction windows must not be interpreted
as zero risk or confirmed absence of mental health
signals.

## Expected Dataset Summary

| Metric                           | Expected Count |
| -------------------------------- | -------------- |
| Participants                     | 6              |
| Windows per participant          | 12             |
| Total longitudinal records       | 72             |
| Generated synthetic predictions  | 70             |
| Insufficient-input records       | 2              |
| Prediction score fields          | 6              |
| Synthetic scenarios              | 6              |
| Actual trained-model predictions | 0              |
| Clinical ground-truth labels     | 0              |

Expected counts depend on the validated DS05 dataset.

## Integration with Component 3

Component 3 will eventually provide actual model
prediction outputs.

Future integration must preserve:

- Prediction identifiers
- Fusion references
- Actual prediction scores
- Supported prediction indicators
- Actual used modalities
- Model versions
- Score definition versions
- Actual generation timestamps
- Available uncertainty estimates

The synthetic generator must not be represented
as the actual Component 3 prediction model.

## Integration with Component 4

DS06 provides historical prediction records for:

- Personalized baseline estimation
- Adaptive scoring
- Temporal smoothing
- Change-point detection
- Missing prediction handling
- Longitudinal explainability
- Decision support

These algorithms are not implemented by DS06 itself.

DS07 explanation records will reference DS06
prediction identifiers.

## Prediction Comparability

Longitudinal score comparisons require compatible
model versions and score definitions.

Model changes must be distinguished from actual
changes in participant-level prediction patterns.

Future implementations must define model migration,
recalibration and historical score comparability rules.

## Dataset Limitations

The current dataset contains artificial score
trajectories rather than actual model predictions.

The scores are not calculated from source text,
image or behavioral evidence.

Individual indicator scores are generated using
predefined artificial offsets.

Uncertainty values are simulated and uncalibrated.

The dataset cannot establish clinical validity
or real-world predictive performance.

The current interface requires confirmation from
Component 3 and domain experts.

---

## Updated Dataset Inventory

| Dataset ID | Dataset Content                        | Expected Records |
| ---------- | -------------------------------------- | ---------------- |
| DS01       | Participant registry                   | 6                |
| DS01-B     | Observation registry                   | 12               |
| DS02       | Multilingual text samples              | 7                |
| DS03       | Screenshot and visual images           | 4                |
| DS04       | Behavioral feature windows             | 72               |
| DS05       | Multimodal fusion records              | 72               |
| DS06       | Longitudinal prediction records        | 72               |
| DS07       | Explainability reference records       | Pending          |
| DS08       | Explanation evaluation records         | Pending          |
| DS09       | Decision support evaluation records    | Pending          |
| DS10       | Expanded synthetic development records | Pending          |

Actual record counts must be confirmed through
local dataset generation and validation.

## Current Complete Validation Command

python scripts/dataset/validate_longitudinal.py

This command validates:

- DS01
- DS01-B
- DS02
- DS03
- DS04
- DS05
- DS06

## DS06 Generation Command

python scripts/dataset/generate_longitudinal_predictions.py

## DS06 Validation Command

python scripts/dataset/validate_longitudinal.py

## Document Version History Update

| Version | Description                                                                                                                                                                   |
| ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0.6.0   | Added longitudinal prediction dataset, synthetic temporal scenarios, historical prediction references, missing prediction handling, uncertainty metadata and model provenance |

## Step 8 Completion Record

- Schema creation: Pending confirmation
- Dataset generation: Pending confirmation
- Cumulative validation: Pending confirmation
- Negative validation tests: Pending confirmation
- Documentation update: Prepared
- Actual Component 3 integration: Pending
- Expert approval of prediction targets: Pending

---

---

# Dataset Dictionary Update - Step 9

## Document Update Information

- Latest Document Version: 0.7.0
- Current Phase: Phase 1.1 - Dataset Preparation
- Current Implementation: Step 9
- Dataset Added: DS07
- Implementation Status: Pending local validation
- Integration Status: Provisional
- Data Origin: Synthetic

This update supersedes earlier document status,
dataset inventory and current validation command
entries where applicable.

Previous dataset definitions remain unchanged.

## Updated Dataset Architecture

| Dataset ID | Dataset Name                            | Responsibility            |
| ---------- | --------------------------------------- | ------------------------- |
| DS01       | Participant Registry                    | Shared                    |
| DS01-B     | Common Observation Registry             | Shared                    |
| DS02       | Multilingual Text Dataset               | Component 1 / Shared      |
| DS03       | Screenshot and Visual Image Dataset     | Component 1 / Component 3 |
| DS04       | Behavioral and Temporal Feature Dataset | Component 2               |
| DS05       | Multimodal Fusion Dataset               | Component 3 / Component 4 |
| DS06       | Longitudinal Prediction Dataset         | Component 4               |
| DS07       | Explainability Reference Dataset        | Component 3 / Component 4 |
| DS08       | Explanation Evaluation Dataset          | Component 4               |
| DS09       | Decision Support Evaluation Dataset     | Component 4               |
| DS10       | Synthetic Development Dataset           | Component 4               |

## Additional Identifier Standards

| Identifier     | Example | Description                             |
| -------------- | ------- | --------------------------------------- |
| explanation_id | EXP001  | Unique explanation reference identifier |

Current synthetic identifier mapping:

WIN001 -> FUS001 -> PRD001 -> EXP001

The current mapping supports one explanation
reference per prediction record.

Future implementations may support multiple
explanation methods, targets and versions.

---

# DS07 - Explainability Reference Dataset

## Dataset Information

- Dataset ID: DS07
- Dataset Name: Explainability Reference Dataset
- File: data/synthetic/explainability_references.jsonl
- Schema: data/schemas/explainability_references.schema.json
- Format: JSON Lines
- Primary Key: explanation_id
- Foreign Keys: prediction_id, participant_id, fusion_id, window_id
- Direct Source Datasets: DS05, DS06
- Contract Version: explainability-v0.1.0
- Current Data Origin: Synthetic
- Integration Status: Provisional

## Purpose

DS07 establishes traceable relationships between
predictions, available evidence, model attribution
results and human-readable explanations.

It supports multimodal explainability,
longitudinal explainability and future
counselor-facing decision support.

## Unit of Analysis

One explanation reference associated with one
longitudinal prediction record.

The current implementation retains explanation
records for both available and unavailable
predictions.

## Main Field Definitions

| Field                      | Type    | Description                                |
| -------------------------- | ------- | ------------------------------------------ |
| explanation_id             | string  | Unique explanation reference identifier    |
| prediction_id              | string  | DS06 prediction reference                  |
| participant_id             | string  | DS01 participant reference                 |
| fusion_id                  | string  | DS05 fusion reference                      |
| window_id                  | string  | DS04 temporal window reference             |
| explanation_status         | string  | Explanation availability status            |
| target_information         | object  | Prediction output being explained          |
| evidence_references        | object  | Available source modality references       |
| attribution_information    | object  | Model attribution availability and results |
| temporal_explanation       | object  | Historical numerical comparison            |
| human_readable_explanation | object  | Multilingual descriptions                  |
| explanation_quality        | object  | Evaluation and review metadata             |
| provenance                 | object  | Model and explanation origin metadata      |
| data_origin                | string  | Synthetic or approved real data            |
| is_clinical_assessment     | boolean | Always false                               |

## Explanation Status Values

| Value                  | Description                                                  |
| ---------------------- | ------------------------------------------------------------ |
| reference_only         | Source references available without actual model attribution |
| attribution_available  | Actual model attribution results available                   |
| prediction_unavailable | No numerical prediction available to explain                 |
| failed                 | Explanation generation failed                                |

The initial generator produces reference_only
and prediction_unavailable statuses.

## Target Information Fields

| Field                    | Type           | Description                                   |
| ------------------------ | -------------- | --------------------------------------------- |
| target_name              | string         | Specific prediction indicator being explained |
| target_score             | number or null | Corresponding DS06 prediction score           |
| prediction_origin        | string         | Simulated or Component 3 model output         |
| score_definition_version | string         | Prediction score definition version           |

The initial target is overall_risk_score.

Target values must match the corresponding
DS06 prediction record.

## Evidence Reference Fields

| Field           | Type   | Description                   |
| --------------- | ------ | ----------------------------- |
| text            | object | Text modality reference       |
| image           | object | Image modality reference      |
| behavior        | object | Behavioral modality reference |
| reference_level | string | Current reference granularity |

The current reference level is fusion_modality.

Each modality reference contains:

| Field            | Type    | Description                                 |
| ---------------- | ------- | ------------------------------------------- |
| available        | boolean | Modality availability inherited from DS05   |
| source_dataset   | string  | Upstream modality dataset identifier        |
| source_record_id | string  | DS05 fusion record containing the reference |
| source_pointer   | string  | JSON Pointer to the modality section        |
| usage_verified   | boolean | Actual model usage verification status      |

## Modality Source Mapping

| Modality | Upstream Dataset | JSON Pointer         |
| -------- | ---------------- | -------------------- |
| text     | DS02             | /modalities/text     |
| image    | DS03             | /modalities/image    |
| behavior | DS04             | /modalities/behavior |

The source_record_id field contains a DS05
fusion identifier.

The source_dataset field identifies the upstream
dataset associated with the modality.

Modality availability does not establish actual
model usage or predictive influence.

## Attribution Information Fields

| Field                       | Type           | Description                        |
| --------------------------- | -------------- | ---------------------------------- |
| available                   | boolean        | Actual attribution availability    |
| status                      | string         | Attribution computation status     |
| method                      | string or null | Selected attribution method        |
| items                       | array          | Individual attribution results     |
| is_actual_model_attribution | boolean        | Actual model attribution indicator |

## Attribution Status Values

| Value                  | Description                             |
| ---------------------- | --------------------------------------- |
| not_computed           | Attribution has not been computed       |
| prediction_unavailable | No prediction available for attribution |
| computed               | Attribution computation completed       |
| failed                 | Attribution computation failed          |

## Attribution Item Fields

| Field                      | Type   | Description                                                  |
| -------------------------- | ------ | ------------------------------------------------------------ |
| modality                   | string | Text, image, behavior or fusion                              |
| feature_reference          | string | Reference to the attributed model input                      |
| method                     | string | Attribution computation method                               |
| attribution_value          | number | Method-dependent attribution value                           |
| output_space               | string | Model output space used by the method                        |
| reference_configuration_id | string | Baseline, background or perturbation configuration reference |

Attribution values are method-dependent.

They are not automatically normalized to 0-1.

Different attribution methods and output spaces
must not be directly compared without justification.

The current synthetic dataset contains no
attribution items.

## Temporal Explanation Fields

| Field                  | Type           | Description                         |
| ---------------------- | -------------- | ----------------------------------- |
| comparison_status      | string         | Historical comparison availability  |
| previous_prediction_id | string or null | Previous valid prediction reference |
| previous_score         | number or null | Previous prediction target score    |
| current_score          | number or null | Current prediction target score     |
| score_change           | number or null | Current score minus previous score  |
| elapsed_days           | number or null | Time between prediction cutoffs     |
| change_direction       | string         | Numerical direction of score change |
| comparison_type        | string         | Type of temporal comparison         |

## Temporal Comparison Status Values

| Value                          | Description                                   |
| ------------------------------ | --------------------------------------------- |
| available                      | Compatible numerical comparison available     |
| no_previous_prediction         | No earlier valid prediction available         |
| current_prediction_unavailable | Current prediction has no numerical score     |
| incompatible_scores            | Historical scores are not directly comparable |

## Change Direction Values

| Value       | Description                        |
| ----------- | ---------------------------------- |
| increase    | Numerical score change is positive |
| decrease    | Numerical score change is negative |
| unchanged   | Numerical score change equals zero |
| unavailable | No valid numerical comparison      |

The current comparison type is
descriptive_score_comparison.

Temporal descriptions do not establish causality,
clinical deterioration or clinical improvement.

## Human-Readable Explanation Fields

| Field                 | Type    | Description                        |
| --------------------- | ------- | ---------------------------------- |
| en                    | string  | English explanation                |
| si                    | string  | Sinhala explanation                |
| ta                    | string  | Tamil explanation                  |
| generation_method     | string  | Explanation text generation method |
| translation_reviewed  | boolean | Human translation review status    |
| is_causal_explanation | boolean | Causal explanation indicator       |

The current generation method is
deterministic_template.

Translation review remains false.

Descriptions summarize prediction values and
historical numerical comparisons.

They do not claim actual model influence.

## Explanation Quality Fields

| Field                       | Type           | Description                            |
| --------------------------- | -------------- | -------------------------------------- |
| reference_validation_status | string         | Stored reference validation status     |
| faithfulness_score          | number or null | Future explanation faithfulness metric |
| stability_score             | number or null | Future explanation stability metric    |
| human_review_status         | string         | Human explanation review status        |
| expert_review_status        | string         | Domain expert review status            |

Faithfulness and stability values remain null.

Human and expert reviews remain pending.

The current validator reports validation results
without modifying stored quality metadata.

## Provenance Fields

| Field                | Type    | Description                                    |
| -------------------- | ------- | ---------------------------------------------- |
| contract_version     | string  | Explainability contract version                |
| source_datasets      | array   | Direct source dataset identifiers              |
| model_name           | string  | Source prediction model name                   |
| model_version        | string  | Source prediction model version                |
| explanation_origin   | string  | Synthetic reference or model-based explanation |
| is_trained_model     | boolean | Trained prediction model indicator             |
| is_model_explanation | boolean | Actual model explanation indicator             |

## Current Provenance Values

| Field                | Value                 |
| -------------------- | --------------------- |
| contract_version     | explainability-v0.1.0 |
| source_datasets      | DS05, DS06            |
| explanation_origin   | synthetic_reference   |
| is_trained_model     | false                 |
| is_model_explanation | false                 |

## Evidence Integrity Rules

All explanation references must preserve the
correct participant, prediction, fusion and window
relationships.

Evidence references must resolve to the
corresponding DS05 modality section.

Available evidence must not be interpreted
as verified model usage.

Actual feature-level attribution requires access
to the model input representation and model output.

## Temporal Comparison Rules

Historical comparisons use the previous valid
prediction reference inherited from DS06.

Score comparisons require compatible model
and score definition metadata.

Missing predictions retain null target scores.

Unavailable comparisons retain null score changes.

Cross-participant comparisons are not permitted
within individual prediction histories.

## Multilingual Explanation Rules

Every explanation reference contains English,
Sinhala and Tamil descriptions.

The descriptions are generated using deterministic
templates.

All descriptions must preserve the same numerical
values and availability information.

Language quality and translation consistency
require separate human evaluation.

## Synthetic Attribution Rules

The current prediction scores are simulated.

Actual model attribution is unavailable.

Attribution methods remain null.

Attribution items remain empty.

Synthetic records must not claim genuine
model-based explanations.

## Expected Dataset Summary

| Metric                           | Expected Count |
| -------------------------------- | -------------- |
| Participants                     | 6              |
| Explanation reference records    | 72             |
| Reference-only records           | 70             |
| Prediction-unavailable records   | 2              |
| Available temporal comparisons   | 64             |
| Supported explanation languages  | 3              |
| Multilingual descriptions        | 216            |
| Actual model attribution records | 0              |
| Expert-reviewed explanations     | 0              |

Expected counts depend on the validated
DS05 and DS06 datasets.

## Integration with Component 3

Actual model integration must provide:

- Specific prediction output being explained
- Actual model name and version
- Actual input feature representation
- Input preprocessing configuration
- Used modality information
- Attribution method compatibility
- Model access or suitable inference interface
- Reference and perturbation configurations
- Traceable attribution results

DS07 must explain the actual prediction model
rather than an unrelated surrogate classifier.

## Integration with Component 4

DS07 provides the foundation for:

- Text-level explainability
- Image-level explainability
- Behavioral explainability
- Multimodal explainability
- Longitudinal explainability
- Multilingual explanation generation
- Explanation evaluation
- Counselor-facing decision support

Actual XAI algorithms are not implemented
by the current dataset generator.

## Integration with DS08

DS08 will evaluate explanation quality.

Potential evaluation dimensions include:

- Evidence grounding
- Numerical consistency
- Faithfulness
- Stability
- Readability
- Multilingual consistency
- Human usefulness
- Expert appropriateness

Actual model faithfulness and stability
require model-based explanations.

## Dataset Limitations

The current dataset contains synthetic
explanation references.

The dataset does not contain actual model
attribution values.

Evidence references are currently maintained
at fusion-modality level.

Fine-grained token, text-span, image-region
and behavioral-feature attribution references
require actual model integration.

Multilingual descriptions have not been
reviewed by qualified language reviewers.

No clinical validity or XAI effectiveness
can be established from the current dataset.

---

## Updated Dataset Inventory

| Dataset ID | Dataset Content                        | Expected Records |
| ---------- | -------------------------------------- | ---------------- |
| DS01       | Participant registry                   | 6                |
| DS01-B     | Observation registry                   | 12               |
| DS02       | Multilingual text samples              | 7                |
| DS03       | Screenshot and visual images           | 4                |
| DS04       | Behavioral feature windows             | 72               |
| DS05       | Multimodal fusion records              | 72               |
| DS06       | Longitudinal prediction records        | 72               |
| DS07       | Explainability reference records       | 72               |
| DS08       | Explanation evaluation records         | Pending          |
| DS09       | Decision support evaluation records    | Pending          |
| DS10       | Expanded synthetic development records | Pending          |

Actual record counts must be confirmed through
local dataset generation and validation.

## Current Complete Validation Command

python scripts/dataset/validate_explainability.py

This command validates:

- DS01
- DS01-B
- DS02
- DS03
- DS04
- DS05
- DS06
- DS07

## DS07 Generation Command

python scripts/dataset/generate_explainability_references.py

## DS07 Validation Command

python scripts/dataset/validate_explainability.py

## Document Version History Update

| Version | Description                                                                                                                                                                            |
| ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0.7.0   | Added explainability reference dataset, source evidence references, attribution contract, temporal comparisons, multilingual descriptions, explanation quality metadata and provenance |

## Step 9 Completion Record

- Schema creation: Pending confirmation
- Dataset generation: Pending confirmation
- Cumulative validation: Pending confirmation
- Negative validation tests: Pending confirmation
- Documentation update: Prepared
- Actual model attribution: Pending
- Multilingual human review: Pending
- Expert review: Pending

---

---

# Step 9 - Final Validation Record

- Dataset ID: DS07
- Cumulative Dataset Validation: Passed
- Contract Version: explainability-v0.1.0
- Total Participants: 6
- Explanation Records: 72
- Reference-Only Records: 70
- Prediction-Unavailable Records: 2
- Available Temporal Comparisons: 64
- Increasing Comparisons: 33
- Decreasing Comparisons: 31
- Multilingual Descriptions: 216
- Actual Model Attributions: 0
- Human Review: Pending
- Expert Review: Pending
- Clinical Assessment: False

## Final Validation Command

python scripts/dataset/validate_explainability.py

All cumulative dataset validation checks from
DS01 through DS07 passed successfully.

Negative-test and documentation completion should
be confirmed separately.

---

# Dataset Dictionary Update - Step 10

## Document Update Information

- Latest Document Version: 0.8.0
- Current Phase: Phase 1.1 - Dataset Preparation
- Current Implementation: Step 10
- Dataset Added: DS08
- Implementation Status: Pending local validation
- Integration Status: Provisional
- Data Origin: Synthetic

This update supersedes earlier document status,
dataset inventory and current validation command
entries where applicable.

Previous dataset definitions remain unchanged.

## Additional Identifier Standards

| Identifier    | Example              | Description                               |
| ------------- | -------------------- | ----------------------------------------- |
| evaluation_id | EVAL001              | Unique explanation evaluation identifier  |
| review_id     | REV001               | Future individual human review identifier |
| reviewer_id   | Reviewer-specific ID | Pseudonymous reviewer identifier          |

Current synthetic identifier mapping:

WIN001 -> FUS001 -> PRD001 -> EXP001 -> EVAL001

---

# DS08 - Explanation Evaluation Dataset

## Dataset Information

- Dataset ID: DS08
- Dataset Name: Explanation Evaluation Dataset
- File: data/synthetic/explanation_evaluations.jsonl
- Schema: data/schemas/explanation_evaluations.schema.json
- Format: JSON Lines
- Primary Key: evaluation_id
- Foreign Keys: explanation_id, prediction_id, participant_id, fusion_id, window_id
- Direct Source Datasets: DS05, DS06, DS07
- Contract Version: evaluation-v0.1.0
- Evaluation Method Version: technical-checks-v0.1.0
- Current Data Origin: Synthetic
- Integration Status: Provisional

## Purpose

DS08 establishes a structured explanation evaluation
framework for technical consistency, model-based
explanation evaluation and human review.

## Unit of Analysis

One evaluation record associated with one DS07
explanation reference record.

The current implementation supports automated
technical evaluation only.

## Main Field Definitions

| Field                  | Type    | Description                            |
| ---------------------- | ------- | -------------------------------------- |
| evaluation_id          | string  | Unique evaluation identifier           |
| explanation_id         | string  | DS07 explanation reference             |
| prediction_id          | string  | DS06 prediction reference              |
| participant_id         | string  | DS01 participant reference             |
| fusion_id              | string  | DS05 fusion reference                  |
| window_id              | string  | DS04 temporal window reference         |
| automated_evaluation   | object  | Technical evaluation results           |
| model_based_evaluation | object  | Actual model-based evaluation metrics  |
| human_evaluation       | object  | Human review references and summary    |
| evaluation_summary     | object  | Evaluation completion and availability |
| provenance             | object  | Evaluation version and origin          |
| data_origin            | string  | Synthetic or approved real data        |
| is_clinical_assessment | boolean | Always false                           |

## Automated Evaluation Fields

| Field                       | Type           | Description                                |
| --------------------------- | -------------- | ------------------------------------------ |
| checks                      | array          | Individual automated evaluation checks     |
| total_checks                | integer        | Total number of evaluation criteria        |
| passed_checks               | integer        | Number of successful checks                |
| failed_checks               | integer        | Number of failed checks                    |
| not_applicable_checks       | integer        | Number of non-applicable checks            |
| applicable_checks           | integer        | Passed plus failed checks                  |
| technical_consistency_score | number or null | Passed checks divided by applicable checks |
| status                      | string         | Automated evaluation status                |

## Individual Check Fields

| Field     | Type   | Description                          |
| --------- | ------ | ------------------------------------ |
| check_id  | string | Evaluation criterion identifier      |
| criterion | string | Evaluation criterion name            |
| status    | string | Individual check result              |
| details   | string | Description of the evaluation result |

## Automated Evaluation Criteria

| ID   | Criterion                                      |
| ---- | ---------------------------------------------- |
| AC01 | Prediction identity consistency                |
| AC02 | Prediction target score consistency            |
| AC03 | Evidence reference integrity                   |
| AC04 | Modality availability consistency              |
| AC05 | Historical prediction reference consistency    |
| AC06 | Temporal numerical consistency                 |
| AC07 | Missing prediction handling                    |
| AC08 | Multilingual field completeness                |
| AC09 | Multilingual numerical consistency             |
| AC10 | Attribution and synthetic provenance integrity |

## Automated Check Status Values

| Value          | Description                            |
| -------------- | -------------------------------------- |
| passed         | Evaluation criterion satisfied         |
| failed         | Evaluation criterion violated          |
| not_applicable | Evaluation criterion is not applicable |

## Technical Consistency Score

applicable_checks = passed_checks + failed_checks

technical_consistency_score =
passed_checks / applicable_checks

The score remains null if applicable_checks equals zero.

Not-applicable checks are excluded from the denominator.

This score represents technical consistency only.

It does not represent actual XAI effectiveness,
clinical validity or prediction accuracy.

## Model-Based Evaluation Fields

| Field                          | Type           | Description                                              |
| ------------------------------ | -------------- | -------------------------------------------------------- |
| status                         | string         | Model evaluation availability                            |
| comprehensiveness              | number or null | Model output difference after removing selected evidence |
| sufficiency                    | number or null | Model output difference when retaining selected evidence |
| stability_score                | number or null | Protocol-defined normalized explanation stability        |
| attribution_completeness_error | number or null | Method-dependent attribution completeness error          |
| evaluation_protocol_id         | string or null | Evaluation configuration reference                       |
| actual_model_evaluated         | boolean        | Actual model evaluation indicator                        |

## Model Evaluation Status Values

| Value         | Description                            |
| ------------- | -------------------------------------- |
| not_available | Actual model evaluation is unavailable |
| pending       | Evaluation has not yet been performed  |
| completed     | Model evaluation completed             |
| failed        | Model evaluation failed                |

Current model evaluation status is not_available.

All model-based evaluation metrics remain null.

Comprehensiveness and sufficiency may be signed
and are not automatically normalized to 0-1.

Actual metric definitions depend on the model,
output space and evaluation protocol.

## Human Evaluation Fields

| Field                     | Type           | Description                               |
| ------------------------- | -------------- | ----------------------------------------- |
| status                    | string         | Human evaluation progress                 |
| review_references         | array          | Individual reviewer record references     |
| completed_review_count    | integer        | Number of completed reviews               |
| mean_rating               | number or null | Future protocol-defined mean human rating |
| language_review_completed | boolean        | Language review completion indicator      |
| expert_review_completed   | boolean        | Expert review completion indicator        |

## Human Evaluation Status Values

| Value       | Description                         |
| ----------- | ----------------------------------- |
| pending     | Human evaluation not started        |
| in_progress | Human evaluation ongoing            |
| completed   | Required human evaluation completed |

## Human Review Reference Fields

| Field         | Type   | Description                          |
| ------------- | ------ | ------------------------------------ |
| review_id     | string | Unique review record identifier      |
| reviewer_id   | string | Pseudonymous reviewer identifier     |
| reviewer_role | string | Reviewer responsibility or expertise |
| language      | string | Explanation language reviewed        |
| review_status | string | Individual review status             |

## Reviewer Roles

- researcher
- language_reviewer
- counselor
- psychologist
- intended_user

## Review Languages

- en
- si
- ta

## Individual Review Status Values

- pending
- completed
- excluded

## Proposed Human Evaluation Criteria

- Clarity
- Readability
- Evidence grounding
- Language accuracy
- Communication of uncertainty and limitations
- Usefulness
- Domain appropriateness

The proposed rating scale ranges from 1 to 5.

The evaluation questionnaire requires review
before actual data collection.

The current dataset contains no actual human
review references or ratings.

## Evaluation Summary Fields

| Field                          | Type           | Description                              |
| ------------------------------ | -------------- | ---------------------------------------- |
| evaluation_status              | string         | Overall evaluation availability          |
| technical_evaluation_completed | boolean        | Automated evaluation execution completed |
| model_evaluation_completed     | boolean        | Actual model evaluation completed        |
| human_evaluation_completed     | boolean        | Required human evaluation completed      |
| overall_quality_score          | number or null | Future justified aggregate quality score |
| is_clinically_validated        | boolean        | Always false in the current contract     |

## Evaluation Summary Status Values

| Value            | Description                              |
| ---------------- | ---------------------------------------- |
| technical_only   | Automated technical evaluation passed    |
| technical_failed | One or more automated checks failed      |
| pending          | Evaluation is not available              |
| fully_evaluated  | Required evaluation categories completed |

The current implementation does not generate
fully_evaluated records.

The overall_quality_score field remains null.

## Provenance Fields

| Field                        | Type   | Description                         |
| ---------------------------- | ------ | ----------------------------------- |
| contract_version             | string | Evaluation dataset contract version |
| evaluation_method_version    | string | Automated evaluation method version |
| source_datasets              | array  | Direct source dataset identifiers   |
| evaluation_origin            | string | Evaluation origin                   |
| explanation_contract_version | string | Source explanation contract version |

## Evaluation Origin Values

- automated_synthetic_evaluation
- model_based_evaluation
- human_assisted_evaluation

## Current Provenance Values

| Field                        | Value                          |
| ---------------------------- | ------------------------------ |
| contract_version             | evaluation-v0.1.0              |
| evaluation_method_version    | technical-checks-v0.1.0        |
| source_datasets              | DS05, DS06, DS07               |
| evaluation_origin            | automated_synthetic_evaluation |
| explanation_contract_version | explainability-v0.1.0          |

## Evaluation Integrity Rules

Evaluation records must preserve the correct
explanation, prediction, participant, fusion and
window relationships.

Each automated evaluation criterion must occur
exactly once per evaluation record.

Stored check counts must match individual results.

Technical consistency scores must be calculated
from applicable checks.

Evaluation results must be reproducible from the
corresponding source records.

## Historical Evaluation Rules

Historical prediction references must belong to
the same participant.

The previous prediction is independently resolved
from earlier generated prediction records.

Temporal score changes and elapsed days must
match the corresponding source values.

## Missing Prediction Rules

AC07 is applicable only to unavailable predictions.

AC09 is not applicable when the current prediction
score is unavailable.

Missing predictions must not be converted into
zero-valued predictions.

## Multilingual Evaluation Rules

English, Sinhala and Tamil descriptions must exist.

Numerical values must match the expected values
for the current deterministic explanation templates.

Numerical checks do not establish semantic
translation accuracy or readability.

## Model Evaluation Integrity Rules

Actual model-based evaluation metrics must remain
null until actual evaluation is performed.

Synthetic explanations must not claim genuine
model faithfulness or stability measurements.

Model evaluation protocols must identify the
model, output, method and reference configuration.

## Human Evaluation Integrity Rules

Human ratings must originate from actual approved
review activities.

Current review references remain empty.

Completed review count remains zero.

Mean rating remains null.

Language and expert review completion flags
remain false.

## Expected Dataset Summary

| Metric                            | Expected Count |
| --------------------------------- | -------------- |
| Participants                      | 6              |
| Evaluation records                | 72             |
| Automated criteria per record     | 10             |
| Total automated checks            | 720            |
| Applicable checks                 | 648            |
| Passed checks                     | 648            |
| Failed checks                     | 0              |
| Not-applicable checks             | 72             |
| Technical-only evaluation records | 72             |
| Actual model evaluations          | 0              |
| Completed human reviews           | 0              |

The expected technical consistency rate is 100%.

Expected results must be confirmed through local
generation, validation and automated testing.

## Integration with Component 3

Future model-based evaluation requires:

- Actual prediction model
- Model version
- Target output definition
- Actual input feature representation
- Attribution results
- Baseline or perturbation configuration
- Reproducible inference interface
- Approved evaluation dataset and protocol

## Integration with Component 4

DS08 provides the foundation for:

- Explanation consistency evaluation
- Evidence reference evaluation
- Temporal explanation evaluation
- Multilingual explanation evaluation
- Model faithfulness evaluation
- Explanation stability evaluation
- Human and expert evaluation

## Integration with DS09

DS08 evaluation results provide quality and
availability information to the future
decision support evaluation framework.

Technical evaluation success does not establish
clinical suitability or authorize interventions.

## Dataset Limitations

The current dataset evaluates synthetic
explanation references.

Automated evaluation measures technical
consistency rather than actual model faithfulness.

Language completeness and numerical consistency
do not establish semantic translation quality.

Actual model evaluation, human review,
expert evaluation and clinical validation
remain pending.

---

## Updated Dataset Inventory

| Dataset ID | Dataset Content                        | Record Count | Status             |
| ---------- | -------------------------------------- | ------------ | ------------------ |
| DS01       | Participant registry                   | 6            | Validated          |
| DS01-B     | Observation registry                   | 12           | Validated          |
| DS02       | Multilingual text samples              | 7            | Validated          |
| DS03       | Screenshot and visual images           | 4            | Validated          |
| DS04       | Behavioral feature windows             | 72           | Validated          |
| DS05       | Multimodal fusion records              | 72           | Validated          |
| DS06       | Longitudinal prediction records        | 72           | Validated          |
| DS07       | Explainability reference records       | 72           | Validated          |
| DS08       | Explanation evaluation records         | 72 expected  | Pending validation |
| DS09       | Decision support evaluation records    | Pending      | Not implemented    |
| DS10       | Expanded synthetic development records | Pending      | Not implemented    |

## Current Complete Validation Command

python scripts/dataset/validate_explanation_evaluations.py

This command validates:

- DS01
- DS01-B
- DS02
- DS03
- DS04
- DS05
- DS06
- DS07
- DS08

## DS08 Generation Command

python scripts/dataset/generate_explanation_evaluations.py

## DS08 Validation Command

python scripts/dataset/validate_explanation_evaluations.py

## DS08 Automated Unit Testing Command

python -m pytest tests/dataset/test_explanation_evaluation.py -v

## Document Version History Update

| Version | Description                                                                                                                                                                          |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 0.8.0   | Added explanation evaluation dataset, automated evaluation criteria, technical consistency scoring, model evaluation contract, human evaluation references and evaluation provenance |

## Step 10 Completion Record

- Schema creation: Pending confirmation
- Dataset generation: Pending confirmation
- Cumulative validation: Pending confirmation
- Automated unit tests: Pending confirmation
- Negative validation tests: Pending confirmation
- Documentation update: Prepared
- Actual model evaluation: Pending
- Human evaluation: Pending
- Expert evaluation: Pending

---

---

# Step 10 - Completion Record

- Dataset ID: DS08
- Contract Version: evaluation-v0.1.0
- Implementation Status: Completed as reported
- Expected Evaluation Records: 72
- Expected Automated Checks: 720
- Expected Applicable Checks: 648
- Expected Not-Applicable Checks: 72
- Actual Model Evaluation: Pending
- Human Evaluation: Pending
- Expert Evaluation: Pending

The implementation has been reported as completed.

Exact final validation counts and test results
should be recorded from the local terminal output.

---

# Dataset Dictionary Update - Step 11

## Document Update Information

- Latest Document Version: 0.9.0
- Current Phase: Phase 1.1 - Dataset Preparation
- Current Implementation: Step 11
- Dataset Added: DS09
- Implementation Status: Pending local validation
- Integration Status: Provisional
- Data Origin: Synthetic

This update supersedes earlier document status,
dataset inventory and validation command entries
where applicable.

Previous dataset definitions remain unchanged.

## Additional Identifier Standards

| Identifier          | Example | Description                                   |
| ------------------- | ------- | --------------------------------------------- |
| decision_support_id | DSP001  | Unique decision support evaluation identifier |

Current synthetic identifier mapping:

WIN001 -> FUS001 -> PRD001 -> EXP001
-> EVAL001 -> DSP001

---

# DS09 - Decision Support Evaluation Dataset

## Dataset Information

- Dataset ID: DS09
- Dataset Name: Decision Support Evaluation Dataset
- File: data/synthetic/decision_support_evaluations.jsonl
- Schema: data/schemas/decision_support_evaluations.schema.json
- Format: JSON Lines
- Primary Key: decision_support_id
- Foreign Keys: evaluation_id, explanation_id, prediction_id, participant_id, fusion_id, window_id
- Direct Source Datasets: DS05, DS06, DS07, DS08
- Contract Version: decision-support-v0.1.0
- Presentation Policy Version: research-preview-v0.1.0
- Data Origin: Synthetic
- Integration Status: Provisional

## Purpose

DS09 consolidates prediction, temporal, evidence
and explanation evaluation information for future
research interface evaluation.

It does not provide autonomous clinical decisions.

## Unit of Analysis

One decision support evaluation record corresponds
to one DS08 explanation evaluation record.

## Main Field Definitions

| Field                  | Type    | Description                                   |
| ---------------------- | ------- | --------------------------------------------- |
| decision_support_id    | string  | Unique decision support evaluation identifier |
| evaluation_id          | string  | DS08 evaluation reference                     |
| explanation_id         | string  | DS07 explanation reference                    |
| prediction_id          | string  | DS06 prediction reference                     |
| participant_id         | string  | DS01 participant reference                    |
| fusion_id              | string  | DS05 fusion reference                         |
| window_id              | string  | DS04 temporal window reference                |
| prediction_context     | object  | Original prediction information               |
| temporal_context       | object  | Historical comparison information             |
| evidence_context       | object  | Modality availability and coverage            |
| explanation_context    | object  | Explanation and evaluation information        |
| review_information     | object  | Research presentation and review metadata     |
| evaluation_information | object  | Future human evaluation measurements          |
| provenance             | object  | Contract and presentation policy information  |
| data_origin            | string  | Synthetic data origin                         |
| is_clinical_assessment | boolean | Always false                                  |

## Prediction Context Fields

| Field                  | Type           | Description                                |
| ---------------------- | -------------- | ------------------------------------------ |
| prediction_status      | string         | Original prediction status                 |
| overall_risk_score     | number or null | Original simulated score from DS06         |
| prediction_origin      | string         | Simulated prediction origin                |
| uncertainty_available  | boolean        | Uncertainty availability                   |
| uncertainty_score      | number or null | Original uncertainty value                 |
| uncertainty_calibrated | boolean        | Always false in the current implementation |
| is_trained_model       | boolean        | Always false in the current implementation |

Prediction values are inherited from DS06.

Missing prediction scores remain null.

## Temporal Context Fields

| Field                  | Type           | Description                                    |
| ---------------------- | -------------- | ---------------------------------------------- |
| comparison_status      | string         | Temporal comparison availability               |
| previous_prediction_id | string or null | Previous generated prediction reference        |
| previous_score         | number or null | Previous prediction score                      |
| score_change           | number or null | Numerical difference between comparable scores |
| elapsed_days           | number or null | Elapsed time between prediction cutoffs        |
| change_direction       | string         | Direction of numerical change                  |

## Temporal Comparison Status Values

- available
- current_prediction_unavailable
- no_previous_prediction
- incompatible_scores

## Change Direction Values

- increase
- decrease
- unchanged
- unavailable

These values represent numerical changes in
simulated scores, not clinical changes.

## Evidence Context Fields

| Field                    | Type    | Description                              |
| ------------------------ | ------- | ---------------------------------------- |
| modality_mask            | object  | Text, image and behavior availability    |
| available_modality_count | integer | Number of available modalities           |
| availability_status      | string  | Complete, partial or unavailable         |
| behavior_coverage_ratio  | number  | Behavioral window coverage               |
| modality_usage_verified  | boolean | Actual model modality usage verification |

## Availability Status Values

| Value       | Description                     |
| ----------- | ------------------------------- |
| complete    | All three modalities available  |
| partial     | One or two modalities available |
| unavailable | No modalities available         |

Availability does not establish actual model usage.

## Explanation Context Fields

| Field                        | Type           | Description                             |
| ---------------------------- | -------------- | --------------------------------------- |
| explanation_status           | string         | Original DS07 explanation status        |
| technical_evaluation_status  | string         | DS08 automated evaluation status        |
| technical_consistency_score  | number or null | DS08 technical consistency score        |
| actual_attribution_available | boolean        | Actual model attribution availability   |
| model_evaluation_completed   | boolean        | Actual model evaluation completion      |
| human_evaluation_completed   | boolean        | Human explanation evaluation completion |
| available_languages          | array          | Available explanation languages         |

Supported languages:

- en
- si
- ta

Language availability does not establish translation
accuracy or semantic equivalence.

## Review Information Fields

| Field                      | Type    | Description                                         |
| -------------------------- | ------- | --------------------------------------------------- |
| presentation_status        | string  | Research presentation availability                  |
| information_flags          | array   | Information availability and limitation flags       |
| review_status              | string  | Current review status                               |
| reviewer_id                | null    | Reserved for future pseudonymous reviewer reference |
| reviewed_at                | null    | Reserved for future review timestamp                |
| requires_human_review      | boolean | Human review requirement                            |
| clinical_recommendation    | null    | No clinical recommendation generated                |
| clinical_action_authorized | boolean | Always false                                        |

## Presentation Status Values

| Value                      | Description                                           |
| -------------------------- | ----------------------------------------------------- |
| research_preview_available | Generated prediction with passed technical evaluation |
| prediction_unavailable     | Missing prediction with passed technical evaluation   |
| technical_issue            | Failed or non-applicable technical evaluation         |

Presentation statuses do not represent clinical
risk levels or intervention priorities.

## Presentation Policy

Technical evaluation issues take precedence over
prediction availability when determining research
presentation status.

No clinical score thresholds are applied.

## Information Flag Definitions

| Flag                                | Description                                  |
| ----------------------------------- | -------------------------------------------- |
| synthetic_data                      | Record uses synthetic development data       |
| simulated_prediction                | Prediction originates from simulation        |
| prediction_unavailable              | Numerical prediction is unavailable          |
| partial_modality_availability       | One or more modalities are missing           |
| no_modalities_available             | All modalities are unavailable               |
| temporal_comparison_unavailable     | Numerical comparison is unavailable          |
| uncertainty_unavailable             | Uncertainty information is unavailable       |
| uncertainty_not_calibrated          | Available uncertainty is uncalibrated        |
| actual_attribution_unavailable      | Actual model attribution is unavailable      |
| technical_evaluation_failed         | One or more technical checks failed          |
| technical_evaluation_not_applicable | Technical evaluation is not applicable       |
| human_review_pending                | Human review has not been completed          |
| expert_review_pending               | Expert review has not been completed         |
| not_clinically_validated            | Clinical validation has not been established |

Information flags must be unique.

## Evaluation Information Fields

| Field                            | Current Type | Description                        |
| -------------------------------- | ------------ | ---------------------------------- |
| evaluation_status                | string       | Current evaluation status          |
| clarity_rating                   | null         | Future clarity rating              |
| usefulness_rating                | null         | Future perceived usefulness rating |
| interpretation_accuracy          | null         | Future interpretation accuracy     |
| task_completion_time_seconds     | null         | Future task completion duration    |
| reviewer_feedback                | null         | Future reviewer feedback           |
| actual_user_evaluation_completed | boolean      | Actual user evaluation completion  |

Current evaluation status remains pending.

All actual evaluation measurements remain null.

## Proposed Future Evaluation Metrics

- Clarity rating
- Perceived usefulness rating
- Interpretation accuracy
- Task completion time
- Missing-data recognition
- Limitation recognition
- Evidence traceability
- Reviewer agreement

Metric definitions and rating instruments require
approval before actual research data collection.

## Provenance Fields

| Field                       | Type   | Description                          |
| --------------------------- | ------ | ------------------------------------ |
| contract_version            | string | Decision support contract version    |
| presentation_policy_version | string | Research presentation policy version |
| source_datasets             | array  | Direct source dataset identifiers    |
| evaluation_origin           | string | Synthetic evaluation fixture origin  |

## Current Provenance Values

| Field                       | Value                      |
| --------------------------- | -------------------------- |
| contract_version            | decision-support-v0.1.0    |
| presentation_policy_version | research-preview-v0.1.0    |
| source_datasets             | DS05, DS06, DS07, DS08     |
| evaluation_origin           | synthetic_research_fixture |

## Source Relationship Rules

Every DS09 record must reference valid DS05,
DS06, DS07 and DS08 source records.

All source records must refer to the same
participant and temporal window.

Decision support identifiers must be unique.

Every DS08 evaluation must have one DS09 record.

## Prediction Integrity Rules

Prediction scores must match DS06 exactly.

Missing predictions must remain null.

Prediction origin must remain simulated.

No new prediction scores are generated.

## Temporal Integrity Rules

Historical prediction references must match DS07.

Comparable score changes must match the difference
between current and previous prediction scores.

Unavailable comparisons must retain null score
changes and unavailable change directions.

## Evidence Integrity Rules

Modality counts must match modality masks.

Availability status must match the number of
available modalities.

Behavioral coverage must match the source record.

Modality availability does not establish actual
model attribution.

## Human Review Integrity Rules

All current reviews remain pending.

Reviewer identifiers and review timestamps
remain null.

No actual human evaluation ratings are fabricated.

## Clinical Boundary Rules

Clinical recommendations remain null.

Clinical action authorization remains false.

The is_clinical_assessment field remains false.

Technical evaluation success does not establish
clinical validity or clinical usefulness.

## Expected Dataset Summary

| Metric                           | Expected Count |
| -------------------------------- | -------------- |
| Participants                     | 6              |
| Decision support records         | 72             |
| Research previews available      | 70             |
| Predictions unavailable          | 2              |
| Technical issues                 | 0              |
| Available temporal comparisons   | 64             |
| Unavailable temporal comparisons | 8              |
| Complete modality availability   | 1              |
| Partial modality availability    | 69             |
| No modalities available          | 2              |
| Pending human reviews            | 72             |
| Completed human reviews          | 0              |
| Actual user evaluations          | 0              |
| Authorized clinical actions      | 0              |

Expected counts depend on the successfully
validated source datasets.

## Missing Prediction Records

- DSP051: P005, PRD051
- DSP056: P005, PRD056

These records preserve missing prediction
information without fabricating scores.

## Integration with Component 4

DS09 provides structured information for future:

- Longitudinal research review interfaces
- Multimodal evidence presentation
- Multilingual explanation presentation
- Explanation evaluation presentation
- Data quality disclosure
- Research usability evaluation

## Future Comparative Evaluation

A prediction-only research interface may be
compared with a contextual explanation interface.

Matched scenarios and approved evaluation
protocols must be used.

Actual comparative effectiveness remains unknown.

## Dataset Limitations

The current implementation uses synthetic
development data only.

The presentation policy is provisional.

Actual model-based explanation evaluation,
human evaluation, expert review and clinical
validation remain pending.

---

## Updated Dataset Inventory

| Dataset ID | Dataset Content                        | Record Count | Status              |
| ---------- | -------------------------------------- | ------------ | ------------------- |
| DS01       | Participant registry                   | 6            | Validated           |
| DS01-B     | Observation registry                   | 12           | Validated           |
| DS02       | Multilingual text samples              | 7            | Validated           |
| DS03       | Screenshot and visual images           | 4            | Validated           |
| DS04       | Behavioral feature windows             | 72           | Validated           |
| DS05       | Multimodal fusion records              | 72           | Validated           |
| DS06       | Longitudinal prediction records        | 72           | Validated           |
| DS07       | Explainability reference records       | 72           | Validated           |
| DS08       | Explanation evaluation records         | 72 expected  | Completion reported |
| DS09       | Decision support evaluation records    | 72 expected  | Pending validation  |
| DS10       | Expanded synthetic development records | Pending      | Not implemented     |

## Current Complete Validation Command

python scripts/dataset/validate_decision_support.py

This command validates:

- DS01
- DS01-B
- DS02
- DS03
- DS04
- DS05
- DS06
- DS07
- DS08
- DS09

## DS09 Generation Command

python scripts/dataset/generate_decision_support.py

## DS09 Validation Command

python scripts/dataset/validate_decision_support.py

## DS09 Automated Unit Testing Command

python -m pytest tests/dataset/test_decision_support.py -v

## Document Version History Update

| Version | Description                                                                                                                                          |
| ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0.9.0   | Added decision support evaluation dataset, research presentation policy, information flags, review metadata and future usability evaluation contract |

## Step 11 Completion Record

- Schema creation: Pending confirmation
- Dataset generation: Pending confirmation
- Cumulative validation: Pending confirmation
- Automated unit tests: Pending confirmation
- Negative validation tests: Pending confirmation
- Documentation update: Prepared
- Actual user evaluation: Pending
- Expert evaluation: Pending
- Clinical validation: Not established

---

---

## DS10 - Scenario Allocation Correction

### Document Version

- Version: 0.10.1
- Dataset: DS10
- Contract: synthetic-expansion-v0.1.0
- Correction Type: Generator implementation fix

### Initial Test Results

- Total tests: 24
- Passed: 21
- Failed: 3

### Failed Tests

- test_structure_valid
- test_scenario_balance
- test_forced_missing_windows

### Root Cause

The original participant generation algorithm
assigned scenarios in groups of three participants.

The configured participant count of 300 was not
divisible by the complete language-scenario cycle
of 18 participants.

This resulted in unequal scenario representation
of 48 or 51 participants instead of the expected 50.

The missing-window scenario consequently produced
96 forced missing windows instead of 100.

### Corrective Action

The participant allocation algorithm was revised
to independently balance scenario assignments
and rotate language assignments across scenarios.

### Expected Corrected Distribution

- Total participants: 300
- Participants per language: 100
- Participants per scenario: 50
- Participants per language-scenario combination:
  16 or 17
- Forced missing windows: 100
- Total temporal windows: 3600

### Affected Implementation

scripts/dataset/generate_synthetic_expansion.py

Function: build_participants()

### Unchanged Components

- JSON schema
- Dataset configuration
- Validation rules
- Automated unit tests
- Participant-level split strategy
- Existing DS01-DS09 datasets

### Reproducibility Impact

The corrected allocation algorithm changes the
generated synthetic records and their SHA-256 hashes.

DS10 output files and the generation manifest
must be regenerated.

### Verification Status

- Corrected generation: Pending
- Cumulative validation: Pending
- Automated tests: Pending
- Deterministic hash verification: Pending

### Research Limitations

The correction improves synthetic dataset balance.

It does not establish clinical validity, real-world
model performance or independent generalization.

---

---

## Step 13 - Prediction Chronology Audit Correction

### Revision

- Audit revision: 1.0.1
- Affected audit: DQ008
- Affected dataset: DS06
- Correction type: Validator logic correction

### Initial Validation Results

- Quality audit tests: 26 passed, 1 failed
- Complete dataset tests: 87 passed, 1 failed
- Audit checks passed: 8
- Audit checks failed: 1
- Warnings: 1
- Not evaluated: 6

### Identified Issue

The centralized prediction chronology validator
attempted to parse prediction_generated_at
for every DS06 prediction record.

However, unavailable prediction records
correctly contain a null generation timestamp.

Affected records:

- PRD051
- PRD056

Both records have prediction_status
equal to insufficient_input.

### Root Cause

The centralized validator did not account
for status-dependent timestamp requirements.

No defect was identified in the affected
DS06 timestamp values.

### Implemented Correction

The audit_prediction_timing function
now validates timestamps according to
the prediction status.

All prediction records require:

- Valid window_start
- Valid window_end
- Valid prediction_cutoff
- window_start < window_end
- window_end <= prediction_cutoff

Generated predictions additionally require:

- Non-null prediction_generated_at
- Valid timezone-aware generation timestamp
- Generation timestamp >= prediction_cutoff

Insufficient-input predictions require:

- Null prediction_generated_at

Unsupported prediction statuses are rejected.

### Regression Testing

Five additional regression tests were introduced.

Expected quality audit test count: 32

Expected complete dataset test count: 93

### Dataset Preservation

No changes are required to existing
DS06 records, schemas or generators.

### Verification Status

Pending local execution of the corrected
validator and regression tests.

### Expected Final Audit Status

PASS_WITH_LIMITATIONS

---

---

# Phase 1.1 - Final Dataset Foundation Completion

## Document Revision

- Data dictionary version: 0.11.0
- Project ID: J26-IT-388
- Component: Component 4
- Phase: 1.1
- Step: 13
- Development status: COMPLETED
- Dataset audit status: PASS_WITH_LIMITATIONS

## 1. Final Dataset Inventory

| Dataset ID | Description                          | Records |
| ---------- | ------------------------------------ | ------: |
| DS01       | Participant registry                 |       6 |
| DS01-B     | Observation registry                 |      12 |
| DS02       | Multilingual text                    |       7 |
| DS03       | Screenshot and visual image metadata |       4 |
| DS04       | Behavioral temporal features         |      72 |
| DS05       | Multimodal fusion                    |      72 |
| DS06       | Longitudinal predictions             |      72 |
| DS07       | Explainability references            |      72 |
| DS08       | Explanation evaluation               |      72 |
| DS09       | Decision support evaluation          |      72 |
| DS10-P     | Expanded synthetic participants      |     300 |
| DS10-W     | Expanded synthetic temporal windows  |    3600 |
| DS10-S     | Participant split assignments        |     300 |
| Total      | Structured dataset records           |    4661 |

The total represents structured records across
related datasets, not independent participants
or independent training samples.

## 2. Centralized Dataset Quality Validation

Validator:

scripts/dataset/validate_dataset_quality.py

Automated tests:

tests/dataset/test_dataset_quality.py

Generated reports:

- reports/dataset/dataset_quality_report.json
- reports/dataset/dataset_quality_report.md

## 3. Final Verified Audit Results

| Metric                        | Result |
| ----------------------------- | -----: |
| Total audit checks            |     16 |
| Passed checks                 |      9 |
| Failed checks                 |      0 |
| Warnings                      |      1 |
| Not evaluated                 |      6 |
| Quality audit tests passed    |     32 |
| Quality audit tests failed    |      0 |
| Complete dataset tests passed |     93 |
| Complete dataset tests failed |      0 |
| Audit exit code               |      0 |

Overall status: PASS_WITH_LIMITATIONS

## 4. Prediction Chronology Correction

Audit identifier: DQ008

The initial centralized audit incorrectly
attempted to parse null generation timestamps
for unavailable prediction records.

Affected prediction records:

- PRD051
- PRD056

The validator was corrected to apply
status-dependent timestamp validation.

Generated predictions require a valid
generation timestamp at or after the cutoff.

Insufficient-input predictions require
a null generation timestamp.

Final verified results:

- Checked predictions: 72
- Generated predictions: 70
- Insufficient-input predictions: 2
- Chronology errors: 0
- Regression tests passed: 5
- DQ008 status: PASS

No DS06 dataset regeneration was required.

## 5. Dataset Preservation

SHA256 hashes of synthetic dataset files
were compared before and after execution
of the centralized quality audit.

Verification result: PASS

No synthetic dataset files were modified
during the audit execution.

The centralized validator operates as a
read-only dataset inspection process.

Generated quality reports are stored
separately from the synthetic datasets.

## 6. Verified Quality Controls

- Dataset inventory and readability
- Required schema and asset availability
- Cumulative dataset validation
- Exact record duplicate detection
- Participant referential integrity
- DS10 participant-level split isolation
- DS10 temporal integrity
- DS06 prediction chronology
- DS10 synthetic provenance
- Synthetic expansion reproducibility
- Generation manifest reproducibility

## 7. Remaining Limitations

DQ010:
Synthetic scenario templates are shared
across participant-level dataset splits.

DQ011:
Model preprocessing leakage has not
been evaluated.

DQ012:
Model target leakage has not
been evaluated.

DQ013:
Cross-split content leakage has not
been fully evaluated.

DQ014:
Actual upstream component compatibility
has not been evaluated.

DQ015:
Clinical and expert validation has not
been completed.

DQ016:
Real-world generalization has not
been established.

These limitations must remain visible
in future research reports and evaluations.

## 8. Research Interpretation

The completed dataset foundation supports
controlled software development and
synthetic experimental evaluation.

It does not establish:

- Clinical validity
- Real-world predictive accuracy
- Clinical ground-truth labels
- Actual trained-model explanations
- Actual SHAP or LIME attributions
- Expert-validated recommendations
- Real-world generalization
- Complete absence of data leakage

Actual model-based evaluation and approved
expert evaluation remain future activities.

## 9. Standalone Development Readiness

The synthetic dataset foundation can be
used for independent Component 4 development
without requiring completed upstream
Component 1, 2 or 3 implementations.

Future development will follow the
standalone-first, contract-driven strategy.

External component outputs will be
introduced through explicit integration
contracts and adapters.

Simulated outputs must remain distinguishable
from actual model-generated outputs.

## 10. Phase Completion

Phase 1.1:
Dataset Engineering and Validation

Implementation status: COMPLETED

Automated verification status: PASSED

Dataset audit status: PASS_WITH_LIMITATIONS

Next phase:

Phase 1.2 - Integration Independence
and Contract-Driven Architecture

Existing datasets DS01 through DS10
will be preserved as the baseline
development dataset foundation.

---

---

## Phase 1.2 Step 2 - Canonical Observation and Evidence Contract

### Revision Information

- Data dictionary revision: 0.13.0
- Phase: 1.2
- Step: 2
- Contract version: observation-v1.0.0

### Purpose

Establish a common runtime observation
and evidence representation for Component 4.

The runtime contract is separate from
existing dataset storage schemas.

### Contract Files

contracts/schemas/observation.schema.json

contracts/examples/observation.example.json

### Observation Fields

| Field                  | Type     | Description                            |
| ---------------------- | -------- | -------------------------------------- |
| contract_version       | string   | Observation contract version           |
| observation_id         | string   | Observation identifier                 |
| participant_id         | string   | Pseudonymous participant identifier    |
| window_start           | datetime | Observation window start               |
| window_end             | datetime | Observation window end                 |
| prediction_cutoff      | datetime | Latest permitted evidence availability |
| evidence               | array    | Associated evidence records            |
| modality_status        | object   | Modality availability                  |
| data_origin            | string   | Observation provenance                 |
| is_clinical_assessment | boolean  | Always false                           |

### Evidence Record Fields

| Field            | Type           | Description                     |
| ---------------- | -------------- | ------------------------------- |
| evidence_id      | string         | Evidence identifier             |
| participant_id   | string         | Associated participant          |
| evidence_type    | string         | Evidence classification         |
| modality         | string         | Associated modality             |
| language         | string or null | Language metadata               |
| event_start      | datetime       | Evidence event start            |
| event_end        | datetime       | Evidence event end              |
| available_at     | datetime       | Evidence availability timestamp |
| source_component | string         | Originating component           |
| source_dataset   | string         | Source dataset or namespace     |
| source_record_id | string         | Source record identifier        |
| data_origin      | string         | Evidence provenance             |

### Evidence Type Mapping

| Evidence Type | Modality |
| ------------- | -------- |
| text          | text     |
| screenshot    | image    |
| visual_image  | image    |
| behavior      | behavior |

### Supported Language Values

- en: English
- si: Sinhala
- ta: Tamil
- mixed: Multiple languages
- und: Undetermined language
- null: Not applicable or unspecified

Text evidence requires a non-null language.

Behavioral evidence requires null.

### Modality Availability

- available
- unavailable
- unknown

Missing evidence is not replaced
with fabricated evidence.

### Data Origin

Observation origin values:

- synthetic
- external
- mixed

Evidence origin values:

- synthetic
- external

### Temporal Validation

All timestamps must be timezone-aware.

Observation chronology:

window_start < window_end <= prediction_cutoff

Evidence chronology:

- event_start <= event_end
- event_start must be within the window
- event_end must not exceed window_end
- available_at >= event_end
- available_at <= prediction_cutoff

### Integrity Validation

- Schema compatibility
- Participant consistency
- Evidence identifier uniqueness
- Source reference uniqueness
- Temporal consistency
- Modality consistency
- Provenance consistency
- No unsupported clinical claims

### Implementation Files

scripts/architecture/validate_observation_contract.py

tests/architecture/test_observation_contract.py

### Documentation

docs/architecture/observation_evidence_contract.md

### Expected Verification Results

- Observation contract validation: PASS
- Synthetic example evidence records: 3
- Observation contract tests: 32
- Cumulative architecture tests: 52
- Cumulative project tests: 145

### Dataset Impact

No existing DS01-DS10 records were
intentionally modified or regenerated.

No existing dataset schemas were changed.

The example observation is a separate
synthetic contract-testing fixture.

### Current Limitations

Source references are not yet resolved
against actual source datasets.

Cross-observation uniqueness is not
yet evaluated.

External integration remains unverified.

The contract does not perform feature
extraction, prediction, OCR, NLP or
clinical assessment.

### Verification Status

Pending local execution and confirmation.

### Next Step

Phase 1.2 Step 3:

Canonical Feature Contract.

---

---

## Phase 1.2 Step 3 - Canonical Feature Contract

### Revision Information

- Data dictionary revision: 0.14.0
- Phase: 1.2
- Step: 3
- Contract version: feature-v1.0.0

### Purpose

Define an ordered, traceable and
modality-aware feature representation
for Component 4.

The feature contract references the
canonical observation and evidence contract.

### Contract Files

contracts/schemas/feature.schema.json

contracts/examples/feature.example.json

### Feature Set Fields

| Field                    | Type     | Description                    |
| ------------------------ | -------- | ------------------------------ |
| contract_version         | string   | Runtime contract version       |
| feature_set_id           | string   | Feature set identifier         |
| feature_schema_id        | string   | Feature definition identity    |
| feature_schema_version   | string   | Feature definition version     |
| observation_id           | string   | Associated observation         |
| participant_id           | string   | Associated participant         |
| prediction_cutoff        | datetime | Latest permitted evidence time |
| feature_set_generated_at | datetime | Feature set generation time    |
| feature_order            | array    | Ordered feature names          |
| features                 | array    | Individual feature records     |
| data_origin              | string   | Feature set provenance         |
| is_clinical_assessment   | boolean  | Always false                   |

### Individual Feature Fields

| Field             | Type           | Description                    |
| ----------------- | -------------- | ------------------------------ |
| feature_id        | string         | Unique feature identifier      |
| feature_name      | string         | Stable feature name            |
| modality          | string         | Associated modality            |
| value             | number or null | Feature value                  |
| value_status      | string         | Feature availability           |
| unit              | string or null | Measurement unit               |
| evidence_ids      | array          | Supporting evidence references |
| extraction_method | string         | Extraction method identifier   |
| extractor_version | string         | Extractor version              |
| extraction_status | string         | Extraction state               |
| missing_reason    | string or null | Reason for missing value       |
| data_origin       | string         | Feature provenance             |

### Supported Modalities

- text
- image
- behavior

Screenshot-derived features belong
to the image modality.

### Feature Value Status

- available
- missing

Available features require numeric values.

Missing features require null values.

Zero must not be treated as missing.

### Extraction Status

- simulated
- computed
- not_computed

Simulated features require synthetic origin.

Computed status is declared metadata
and does not prove actual extraction.

### Missing Reason Values

- modality_unavailable
- insufficient_evidence
- extraction_failed
- not_computed
- null

Available features require null
missing_reason.

Missing features require a non-null
missing_reason.

### Data Origin Values

- synthetic
- external
- mixed

Feature provenance must remain consistent
with referenced observation evidence.

### Ordered Vector Contract

| Field             | Type  | Description                     |
| ----------------- | ----- | ------------------------------- |
| feature_names     | array | Ordered feature names           |
| values            | array | Numeric or null feature values  |
| availability_mask | array | Feature availability indicators |

Availability mask values:

- 1: Available feature
- 0: Missing feature

The vector preserves missing values.

Model-specific preprocessing is
not performed at this stage.

### Synthetic Example Inventory

| Feature Name                  | Modality | Value | Status       |
| ----------------------------- | -------- | ----- | ------------ |
| text_sentiment_score          | text     | -0.25 | simulated    |
| text_emotion_probability      | text     | 0.35  | simulated    |
| image_ocr_text_length         | image    | 48    | simulated    |
| image_visual_embedding_000    | image    | null  | not_computed |
| behavior_posting_frequency    | behavior | 2.4   | simulated    |
| behavior_activity_variability | behavior | 0.0   | simulated    |

These values are contract fixtures.

They are not actual extracted features
or clinical indicators.

### Temporal Validation

All timestamps must be timezone-aware.

Feature and observation prediction
cutoffs must match.

Feature generation must occur at
or after the prediction cutoff.

Referenced evidence must be available
at or before the prediction cutoff.

### Integrity Validation

- JSON schema compatibility
- Observation contract compatibility
- Participant consistency
- Feature identifier uniqueness
- Feature name uniqueness
- Feature ordering
- Numeric value validity
- Missing value consistency
- Evidence reference existence
- Evidence modality consistency
- Temporal consistency
- Provenance consistency
- No unsupported clinical claims

### Implementation Files

scripts/architecture/validate_feature_contract.py

tests/architecture/test_feature_contract.py

### Documentation

docs/architecture/feature_contract.md

### Expected Verification Results

- Feature contract validation: PASS
- Total example features: 6
- Available simulated features: 5
- Missing features: 1
- Feature contract tests: 43
- Cumulative architecture tests: 95
- Cumulative project tests: 188

### Dataset Impact

No existing DS01-DS10 datasets were
intentionally modified or regenerated.

No existing dataset schemas were changed.

The feature example is a separate
synthetic contract-testing fixture.

### PP2 Research Alignment

The feature contract establishes a
foundation for:

- Multilingual feature representation
- Multimodal feature representation
- Feature-level explainability
- Modality-level explainability
- Personalized longitudinal analysis
- Evidence-grounded decision support

Actual processing and model explanations
will be implemented in later phases.

### Current Limitations

Actual feature extraction is not implemented.

Feature definition registry and
feature-specific value constraints
are not implemented.

Model compatibility is not established.

Cross-modal derived features require
a future contract extension.

External integration remains unverified.

Clinical validity has not been established.

### Verification Status

- Feature contract validation: PASSED
- Contract version: feature-v1.0.0
- Total example features: 6
- Available simulated features: 5
- Missing features: 1
- Evidence traceability: PASSED
- Temporal consistency: PASSED
- Feature ordering: PASSED
- Feature contract tests: 43/43 passed
- Feature test execution time: 2.35 seconds
- Cumulative architecture tests: 95/95 passed
- Cumulative project tests: 188/188 passed
- Cumulative execution time: 18.53 seconds
- Failed tests: 0
- Regression testing: PASSED
- Implementation status: COMPLETED

### Remaining Limitations

- Actual feature extraction is not implemented.
- Model-specific preprocessing is not implemented.
- Feature definition registry is pending.
- Actual model compatibility remains unverified.
- External component integration remains unverified.
- Clinical validity has not been established.

### Next Step

Phase 1.2 Step 4 - Canonical Prediction Contract.

Canonical Prediction Contract.

---

---

## Phase 1.2 Step 4 - Canonical Prediction Contract

### Revision Information

- Data dictionary revision: 0.15.0
- Phase: 1.2
- Step: 4
- Contract version: prediction-v1.0.0

### Purpose

Define a common prediction output
representation for Component 4.

The prediction contract connects
observation evidence and ordered
feature sets to prediction results.

### Contract Files

contracts/schemas/prediction.schema.json

contracts/examples/prediction.example.json

### Prediction Fields

| Field                   | Type             | Description                    |
| ----------------------- | ---------------- | ------------------------------ |
| contract_version        | string           | Runtime contract version       |
| prediction_id           | string           | Prediction identifier          |
| observation_id          | string           | Associated observation         |
| participant_id          | string           | Associated participant         |
| feature_set_id          | string           | Associated feature set         |
| feature_schema_id       | string           | Feature definition identity    |
| feature_schema_version  | string           | Feature definition version     |
| window_start            | datetime         | Observation window start       |
| window_end              | datetime         | Observation window end         |
| prediction_cutoff       | datetime         | Latest permitted evidence time |
| prediction_generated_at | datetime or null | Successful generation time     |
| prediction_status       | string           | Prediction availability        |
| prediction_origin       | string           | Prediction generation origin   |
| execution_mode          | string           | Declared execution mode        |
| target_schema_id        | string           | Target definition identity     |
| target_schema_version   | string           | Target definition version      |
| scores                  | array            | Prediction target scores       |
| model_information       | object           | Declared model metadata        |
| input_information       | object           | Canonical input summary        |
| failure_reason          | string or null   | Unavailable prediction reason  |
| data_origin             | string           | Input data provenance          |
| is_clinical_assessment  | boolean          | Always false                   |

### Prediction Score Fields

| Field              | Type           | Description                |
| ------------------ | -------------- | -------------------------- |
| target_id          | string         | Target identifier          |
| target_name        | string         | Target name                |
| score_semantics    | string         | Score interpretation       |
| value              | number or null | Prediction score           |
| calibration_status | string         | Declared calibration state |
| uncertainty        | object         | Uncertainty metadata       |

### Uncertainty Fields

| Field            | Type           | Description                  |
| ---------------- | -------------- | ---------------------------- |
| status           | string         | Uncertainty estimation state |
| method           | string or null | Estimation method            |
| lower_bound      | number or null | Lower interval bound         |
| upper_bound      | number or null | Upper interval bound         |
| confidence_level | number or null | Declared confidence level    |

### Model Information Fields

| Field                 | Type           | Description                    |
| --------------------- | -------------- | ------------------------------ |
| provider_id           | string         | Prediction provider identifier |
| source_component      | string         | Originating component          |
| model_id              | string         | Model or fixture identifier    |
| model_version         | string         | Model version                  |
| is_trained_model      | boolean        | Declared trained model state   |
| preprocessing_version | string or null | Preprocessing version          |

### Input Information Fields

| Field                     | Type    | Description                        |
| ------------------------- | ------- | ---------------------------------- |
| total_feature_count       | integer | Total canonical features           |
| available_feature_count   | integer | Available canonical features       |
| missing_feature_count     | integer | Missing canonical features         |
| feature_availability_mask | array   | Ordered feature availability       |
| available_modalities      | array   | Modalities with available features |

Input information describes supplied
canonical features, not verified
post-preprocessing model inputs.

### Prediction Status Values

- generated
- insufficient_input
- failed

Generated predictions require numeric
scores and a generation timestamp.

Unavailable predictions require null
scores and a null generation timestamp.

### Prediction Origin Values

- simulated
- reference_model
- external_model

Prediction origin is distinct from
input data origin.

### Execution Mode Values

- standalone
- hybrid
- integrated

Standalone mode requires synthetic
observations and excludes external
prediction models.

Integrated mode requires external
observation and feature provenance
and external model metadata.

### Data Origin Values

- synthetic
- external
- mixed

Prediction data origin must match
feature set data origin.

### Score Semantics

- normalized_score
- probability

Supported numeric range: 0 to 1.

Normalized scores must not be
automatically interpreted as probabilities.

### Calibration Status Values

- not_applicable
- not_evaluated
- calibrated
- uncalibrated

Calibration metadata does not prove
actual calibration performance.

### Uncertainty Status Values

- not_estimated
- estimated

Unestimated uncertainty requires null
method and interval metadata.

Estimated uncertainty requires
complete bounded interval metadata.

### Failure Reason Values

- insufficient_features
- unsupported_input
- provider_unavailable
- execution_error
- invalid_model_output
- null

Failure reason must match
prediction status.

### Synthetic Example Inventory

| Field               | Value              |
| ------------------- | ------------------ |
| Prediction ID       | EXAMPLE-PRD001     |
| Observation ID      | EXAMPLE-OBS001     |
| Feature set ID      | EXAMPLE-FSET001    |
| Prediction origin   | simulated          |
| Prediction status   | generated          |
| Execution mode      | standalone         |
| Target name         | overall_risk_score |
| Score semantics     | normalized_score   |
| Example score       | 0.65               |
| Trained model       | false              |
| Uncertainty status  | not_estimated      |
| Data origin         | synthetic          |
| Clinical assessment | false              |

The example score is manually assigned
for contract testing.

It is not calculated from the feature
values and is not a clinical probability.

### Temporal Validation

All timestamps must be timezone-aware.

Prediction observation times must
match the associated observation.

Prediction generation must occur at
or after feature set generation.

Unavailable predictions must have
null generation timestamps.

### Integrity Validation

- JSON schema compatibility
- Observation contract validation
- Feature contract validation
- Participant consistency
- Feature schema consistency
- Temporal consistency
- Finite score validation
- Missing prediction consistency
- Input availability consistency
- Prediction provenance consistency
- Execution mode consistency
- Uncertainty metadata consistency
- No unsupported clinical claims

### Longitudinal Compatibility

A preliminary helper compares declared
prediction, model, target, feature and
availability metadata.

The helper requires chronological,
non-overlapping observations for the
same participant.

Both predictions must be validated
before comparison.

This helper does not perform
personalized longitudinal scoring
or statistical comparability evaluation.

### Implementation Files

scripts/architecture/validate_prediction_contract.py

tests/architecture/test_prediction_contract.py

### Documentation

docs/architecture/prediction_contract.md

### Expected Verification Results

- Prediction contract validation: PASS
- Example prediction records: 1
- Example target scores: 1
- Prediction contract tests: 72
- Cumulative architecture tests: 167
- Cumulative project tests: 260

### Dataset Impact

No existing DS01-DS10 records were
intentionally modified or regenerated.

No existing dataset schemas were changed.

The prediction example is a separate
synthetic contract-testing fixture.

DS06 remains a dataset storage
representation.

Runtime conversion requires a
future adapter.

### PP2 Research Alignment

The prediction contract provides
a foundation for:

- Multimodal prediction integration
- Model-independent prediction handling
- Evidence-grounded explainability
- Prediction uncertainty representation
- Personalized longitudinal comparisons
- Multilingual decision support presentation

Actual prediction, explanation and
decision support generation remain
future implementation work.

### Current Limitations

Actual model execution is not implemented.

Model capability verification is pending.

Approved target taxonomy mapping
and target definition registry are pending.

Calibration and uncertainty validity
are not established.

Runtime provider enforcement is pending.

Actual external integration is unverified.

Clinical validity has not been established.

### Implementation Verification

- Implementation status: COMPLETED
- Technical validation status: PASSED
- Contract version: prediction-v1.0.0
- Verification environment: Windows
- Python version: 3.12.0
- Pytest version: 8.4.2

#### Prediction Fixture Verification

| Property                  | Verified Result       |
| ------------------------- | --------------------- |
| Prediction ID             | EXAMPLE-PRD001        |
| Observation ID            | EXAMPLE-OBS001        |
| Feature set ID            | EXAMPLE-FSET001       |
| Prediction status         | generated             |
| Prediction origin         | simulated             |
| Execution mode            | standalone            |
| Data origin               | synthetic             |
| Overall risk score        | 0.65                  |
| Score semantics           | normalized_score      |
| Uncertainty status        | not_estimated         |
| Total features            | 6                     |
| Available features        | 5                     |
| Missing features          | 1                     |
| Feature availability mask | [1, 1, 1, 0, 1, 1]    |
| Available modalities      | text, image, behavior |
| Trained model             | false                 |
| Clinical assessment       | false                 |

#### Contract Validation Results

| Validation Check                | Result |
| ------------------------------- | ------ |
| Prediction schema and semantics | PASSED |
| Observation traceability        | PASSED |
| Feature traceability            | PASSED |
| Temporal consistency            | PASSED |
| Prediction provenance           | PASSED |

#### Automated Test Results

| Test Suite           | Passed | Failed |
| -------------------- | -----: | -----: |
| Dataset engineering  |     93 |      0 |
| Dependency register  |     20 |      0 |
| Observation contract |     32 |      0 |
| Feature contract     |     43 |      0 |
| Prediction contract  |     71 |      0 |
| Total                |    259 |      0 |

- Prediction contract test duration: 5.43 seconds
- Cumulative test duration: 26.73 seconds
- Regression testing status: PASSED

#### Research Integrity and Limitations

- The validated prediction is a synthetic contract fixture.
- The score is a normalized simulated score, not a
  calibrated probability.
- No trained model was used to generate the fixture.
- Prediction uncertainty has not been estimated.
- No actual SHAP or LIME attributions were generated.
- External Component 3 integration remains unverified.
- Clinical validity has not been established.
- Automated tests establish technical contract behavior,
  not real-world predictive or explanation performance.

#### Completion Decision

Phase 1.2 Step 4 is technically complete based on
successful contract validation and cumulative automated
test execution.

Next step:
Phase 1.2 Step 5 - Model Capability Contract.

---

## Phase 1.2 Step 5 - Model Capability Contract

### Version Information

- Data dictionary version: 0.16.0
- Contract version: model-capability-v1.0.0
- Component: C4
- Development strategy: standalone-first

### Purpose

The Model Capability Contract defines model identity,
input metadata, output semantics and declared resources
required for explanation method eligibility assessment.

It separates declared support from actual runtime
verification and prevents unsupported explanation claims.

### Contract Files

| File                                              | Purpose                 |
| ------------------------------------------------- | ----------------------- |
| contracts/schemas/model_capability.schema.json    | Capability schema       |
| contracts/examples/model_capability.example.json  | Synthetic example       |
| scripts/architecture/validate_model_capability.py | Semantic validator      |
| tests/architecture/test_model_capability.py       | Automated tests         |
| docs/architecture/model_capability_contract.md    | Technical documentation |

### Top-Level Fields

| Field                         | Type    | Description                    |
| ----------------------------- | ------- | ------------------------------ |
| contract_version              | string  | Fixed contract version         |
| capability_id                 | string  | Capability record identifier   |
| model_information             | object  | Model identity and provenance  |
| input_information             | object  | Model input metadata           |
| output_information            | object  | Supported score semantics      |
| capabilities                  | object  | Declared resource availability |
| supported_explanation_methods | array   | Declared explanation methods   |
| verification_status           | string  | Runtime verification status    |
| is_clinical_assessment        | boolean | Always false                   |

### Model Information

| Field             | Type    | Description                           |
| ----------------- | ------- | ------------------------------------- |
| model_id          | string  | Model or prediction source identifier |
| model_version     | string  | Model or source version               |
| model_family      | string  | Model architecture category           |
| prediction_origin | string  | Prediction source category            |
| source_component  | string  | Responsible component                 |
| is_trained_model  | boolean | Declared trained-model status         |

Supported model families:

- simulated
- linear
- tree
- neural_network
- other
- unknown

Supported prediction origins:

- simulated
- reference_model
- external_model

Supported source components:

- C3
- C4

### Input Information

| Field                  | Type             | Description                       |
| ---------------------- | ---------------- | --------------------------------- |
| feature_schema_id      | string or null   | Model input schema identifier     |
| feature_schema_version | string or null   | Model input schema version        |
| feature_names          | array of strings | Ordered unique feature names      |
| preprocessing_id       | string or null   | Preprocessing resource identifier |
| preprocessing_version  | string or null   | Preprocessing resource version    |

Feature names are ordered and must not contain duplicates.

Unavailable feature metadata must use null schema fields
and an empty feature name list.

Unavailable preprocessing must use null identifiers.

### Output Information

| Field                     | Type             | Description                              |
| ------------------------- | ---------------- | ---------------------------------------- |
| supported_score_semantics | array of strings | Declared supported score representations |

Supported score semantics:

- normalized_score
- probability

Simulated sources support normalized scores only.

Probability semantics do not establish calibration
or clinical validity.

### Capability Fields

All capability fields are Boolean declarations.

| Field                         | Description                           |
| ----------------------------- | ------------------------------------- |
| prediction_callable_available | Prediction function availability      |
| model_object_available        | Trained model object availability     |
| feature_metadata_available    | Ordered feature metadata availability |
| preprocessing_available       | Preprocessing resource availability   |
| background_data_available     | SHAP background resource availability |
| reference_data_available      | LIME reference resource availability  |

### Supported Explanation Method Identifiers

- shap_model_agnostic
- shap_tree
- lime_tabular

### Explanation Eligibility Rules

Model-agnostic SHAP requires:

- Declared trained model.
- Non-simulated prediction origin.
- Prediction callable.
- Feature metadata.
- Preprocessing resources.
- Background data.

Tree SHAP requires:

- Declared trained model.
- Non-simulated prediction origin.
- Tree model family.
- Model object.
- Feature metadata.
- Preprocessing resources.

Tabular LIME requires:

- Declared trained model.
- Non-simulated prediction origin.
- Prediction callable.
- Feature metadata.
- Preprocessing resources.
- Reference data.

These are initial project-specific prerequisites,
not universal explainer requirements.

### Derived Method Assessment

The validator produces method assessment objects.

| Field                          | Type    | Description                      |
| ------------------------------ | ------- | -------------------------------- |
| method                         | string  | Explanation method identifier    |
| eligible                       | boolean | Declared prerequisites satisfied |
| reasons                        | array   | Reasons for ineligibility        |
| declared_supported             | boolean | Method declared by provider      |
| ready_for_runtime_verification | boolean | Eligible and declared supported  |
| runtime_verified               | boolean | Always false in this step        |

Derived assessments are not stored as actual
explanation records.

### Synthetic Example

| Property                       | Expected Result      |
| ------------------------------ | -------------------- |
| Capability ID                  | EXAMPLE-CAP001       |
| Model ID                       | EXAMPLE-MOCK-MODEL   |
| Model family                   | simulated            |
| Prediction origin              | simulated            |
| Source component               | C4                   |
| Trained model                  | false                |
| Available capability resources | 0                    |
| Declared explanation methods   | 0                    |
| Eligible explanation methods   | 0                    |
| Runtime-verified methods       | 0                    |
| Verification status            | not_runtime_verified |
| Clinical assessment            | false                |

### Research Integrity

- Simulated predictions cannot claim actual model
  explanation support.
- Capability declarations do not prove runtime access.
- Eligible explanation methods are not verified methods.
- No SHAP or LIME attributions are generated in this step.
- No actual model training is performed.
- External Component 3 integration remains unverified.
- Clinical validity is not established.

### Dataset Preservation

No changes to DS01-DS10 are intended.

The model capability example is an architecture fixture,
not a new research training dataset.

Existing observation, feature and prediction contracts
are intended to remain unchanged.

### Implementation Verification

- Implementation status: Pending local confirmation
- Contract validation: Pending
- Expected new automated tests: 42
- Expected cumulative architecture tests: 208
- Expected cumulative project tests: 301
- Runtime explanation verification: Not performed

Actual test counts and validation results must be
recorded after local execution.

### Known Limitations

- Model artifacts and callable behavior are not verified.
- Feature order is represented but not checked against
  an actual trained model.
- Cross-contract model compatibility is not yet enforced.
- Background and reference data suitability is unverified.
- Actual explainer compatibility is unverified.

### Next Step

Phase 1.2 Step 6 - Explanation Output Contract.

### Step 6 Compatibility Update

The model capability example identity was aligned with
the existing prediction example during Phase 1.2 Step 6.

- Previous model ID: EXAMPLE-MOCK-MODEL
- Current model ID: synthetic-prediction-fixture
- Previous model version: 1.0.0
- Current model version: fixture-v1.0.0

The capability schema, resource declarations and
explanation eligibility rules remain unchanged.

The original Step 5 verification results describe
the fixture before this compatibility update.

---

## Phase 1.2 Step 6 - Explanation Output Contract

### Version Information

- Data dictionary version: 0.17.0
- Contract version: explanation-v1.0.0
- Component: C4
- Development strategy: standalone-first

### Purpose

The Explanation Output Contract standardizes local
explanation records and connects them to predictions,
features, observations and model capability declarations.

It supports evidence traceability, explanation availability
and future multimodal contribution analysis.

### Implementation Files

| File                                                  | Purpose                                  |
| ----------------------------------------------------- | ---------------------------------------- |
| contracts/schemas/explanation.schema.json             | Explanation schema                       |
| contracts/examples/explanation.example.json           | Unavailable explanation fixture          |
| scripts/architecture/validate_explanation_contract.py | Semantic validator and numerical helpers |
| tests/architecture/test_explanation_contract.py       | Automated tests                          |
| docs/architecture/explanation_output_contract.md      | Architecture documentation               |

### Top-Level Fields

| Field                    | Type             | Description                        |
| ------------------------ | ---------------- | ---------------------------------- |
| contract_version         | string           | Fixed contract version             |
| explanation_id           | string           | Explanation identifier             |
| prediction_id            | string           | Associated prediction              |
| observation_id           | string           | Associated observation             |
| participant_id           | string           | Associated participant             |
| feature_set_id           | string           | Associated feature set             |
| capability_id            | string           | Associated model capability        |
| target_id                | string           | Explained prediction target        |
| explanation_scope        | string           | Local explanation scope            |
| explanation_status       | string           | Explanation availability           |
| explanation_method       | string or null   | Explanation algorithm              |
| explanation_generated_at | datetime or null | Generation timestamp               |
| explainer_version        | string or null   | Explainer implementation version   |
| reference_data_id        | string or null   | Reference resource identifier      |
| output_space             | string or null   | Explained output representation    |
| explained_output         | number or null   | Output being explained             |
| base_value               | number or null   | Explanation baseline               |
| attributions             | array            | Feature attribution records        |
| modality_contributions   | array            | Grouped SHAP attribution summaries |
| failure_reason           | string or null   | Unavailability or failure reason   |
| limitations              | array of strings | Known explanation limitations      |
| actual_model_attribution | boolean          | Actual attribution declaration     |
| data_origin              | string           | Data provenance                    |
| is_clinical_assessment   | boolean          | Always false                       |

### Supported Explanation Scope

- local

### Supported Explanation Statuses

- generated
- unavailable
- failed

Generated explanation acceptance is intentionally
disabled until runtime verification is implemented.

### Supported Explanation Methods

- shap_model_agnostic
- shap_tree
- lime_tabular
- null

### Supported Output Spaces

- normalized_score
- probability
- log_odds
- raw_model_output
- null

### Supported Failure Reasons

- simulated_prediction
- prediction_unavailable
- method_not_eligible
- runtime_not_verified
- unsupported_input
- explainer_execution_error
- invalid_explanation_output
- null

### Feature Attribution Fields

| Field             | Type             | Description                           |
| ----------------- | ---------------- | ------------------------------------- |
| feature_id        | string           | Referenced feature identifier         |
| feature_name      | string           | Referenced feature name               |
| modality          | string           | Text, image or behavior               |
| feature_value     | number           | Original available feature value      |
| attribution_value | number           | Method-specific numerical attribution |
| attribution_kind  | string           | SHAP value or LIME coefficient        |
| direction         | string           | Sign of attribution value             |
| evidence_ids      | array of strings | Referenced source evidence            |

Supported attribution kinds:

- shap_value
- lime_coefficient

Supported directions:

- positive
- negative
- neutral

All attribution values must be finite.

### Modality Contribution Fields

| Field                 | Type           | Description                       |
| --------------------- | -------------- | --------------------------------- |
| modality              | string         | Associated modality               |
| feature_count         | integer        | Number of included attributions   |
| signed_contribution   | number         | Sum of signed SHAP values         |
| absolute_contribution | number         | Sum of absolute SHAP values       |
| absolute_share        | number or null | Share of total absolute magnitude |

Absolute shares use the range 0 to 1.

Multiply by 100 for percentage presentation.

When total absolute attribution magnitude is zero,
absolute shares are null.

### Cross-Contract Relationships

The explanation record references:

- Observation and evidence contract.
- Canonical feature contract.
- Canonical prediction contract.
- Model capability contract.

Prediction validation is reused to avoid duplicating
observation and feature validation logic.

### Model Alignment Rules

The following metadata must be consistent:

- Model ID.
- Model version.
- Source component.
- Trained-model declaration.
- Prediction origin.
- Supported score semantics.

Feature schema identity, feature order and preprocessing
version are checked when declared available.

### Evidence Integrity Rules

- Attribution feature IDs must exist.
- Duplicate feature attributions are rejected.
- Feature names and modalities must match.
- Original feature values must match.
- Evidence references must match.
- Missing features are not assigned evidence-backed
  attributions under this contract version.
- Zero is a valid available feature value.

### Explanation Availability Rules

Unavailable or failed explanations cannot contain:

- Actual attribution claims.
- Numerical attribution results.
- Modality contribution results.
- Explanation generation timestamps.
- Explained output values.
- Baseline values.

Unavailable predictions receive the reason
prediction_unavailable.

Available simulated predictions receive the reason
simulated_prediction.

### Numerical Helper Functions

| Function                         | Purpose                                |
| -------------------------------- | -------------------------------------- |
| attribution_direction            | Determine attribution sign             |
| aggregate_modality_contributions | Group compatible SHAP values           |
| validate_attribution_references  | Verify feature and evidence references |
| validate_shap_additivity         | Check additive numerical consistency   |

The additivity tolerance is 0.000001.

SHAP and LIME values must not be mixed in the same
modality aggregation.

### Hypothetical Numerical Test Fixture

| Feature                       | Modality | Attribution |
| ----------------------------- | -------- | ----------: |
| text_sentiment_score          | text     |        0.15 |
| text_emotion_probability      | text     |        0.05 |
| image_ocr_text_length         | image    |        0.06 |
| behavior_posting_frequency    | behavior |       -0.06 |
| behavior_activity_variability | behavior |        0.05 |

Expected baseline: 0.40

Expected signed attribution sum: 0.25

Expected reconstructed output: 0.65

Expected absolute attribution magnitude: 0.37

These values are hypothetical arithmetic fixtures,
not actual trained-model attributions.

### Synthetic Explanation Example

| Property                 | Expected Result      |
| ------------------------ | -------------------- |
| Explanation ID           | EXAMPLE-EXP001       |
| Prediction ID            | EXAMPLE-PRD001       |
| Observation ID           | EXAMPLE-OBS001       |
| Feature set ID           | EXAMPLE-FSET001      |
| Capability ID            | EXAMPLE-CAP001       |
| Target ID                | DEMO-TARGET001       |
| Explanation scope        | local                |
| Explanation status       | unavailable          |
| Explanation method       | null                 |
| Failure reason           | simulated_prediction |
| Feature attributions     | 0                    |
| Modality contributions   | 0                    |
| Actual model attribution | false                |
| Data origin              | synthetic            |
| Clinical assessment      | false                |

### Compatibility Update

The model capability example identity is updated to:

- Model ID: synthetic-prediction-fixture
- Model version: fixture-v1.0.0

This aligns the Step 5 capability fixture with the
Step 4 prediction fixture.

### Dataset Preservation

No changes to DS01-DS10 are intended.

The explanation example is an architecture fixture,
not a research training dataset.

The existing observation, feature and prediction
contracts remain unchanged.

### Research Integrity

- No actual SHAP or LIME execution is performed.
- Hypothetical attributions are not actual explanations.
- Attribution direction does not establish causality.
- Modality contribution is not clinical risk.
- Numerical additivity does not establish fidelity.
- Clinical validity has not been established.

### Known Limitations

- Runtime-generated explanation acceptance is disabled.
- Actual explainer execution is not verified.
- Generated output semantic validation is incomplete.
- Complete attribution coverage is not yet enforced.
- Reference data suitability is not verified.
- Imputed and transformed features require future
  attribution provenance support.
- Global and longitudinal explanations are not implemented.
- Multilingual explanation presentation is not implemented.
- External integration remains unverified.

### Implementation Verification

- Implementation status: Pending local confirmation
- Contract validation: Pending
- Previous cumulative test baseline: 301
- New explanation tests: Pending collection
- Cumulative regression testing: Pending
- Actual explainer execution: Not performed

Record actual terminal results after local execution.

### Next Step

Phase 1.2 Step 7 - Prediction Provider Interface.

---

## Phase 1.2 Step 7 - Prediction Provider Interface

### Version Information

- Data dictionary version: 0.18.0
- Interface version: prediction-provider-v1.0.0
- Component: C4
- Development strategy: standalone-first

### Purpose

The Prediction Provider Interface defines a common
execution boundary for simulated, independent
reference model and external prediction providers.

It standardizes provider requests and responses
while preserving existing canonical contracts.

### Implementation Files

| File                                                 | Purpose                                     |
| ---------------------------------------------------- | ------------------------------------------- |
| scripts/architecture/prediction_provider.py          | Provider abstraction and execution boundary |
| scripts/architecture/validate_prediction_provider.py | Validation-only fixture provider            |
| tests/architecture/test_prediction_provider.py       | Automated interface tests                   |
| docs/architecture/prediction_provider_interface.md   | Architecture documentation                  |

### ProviderDescriptor Fields

| Field                     | Type             | Description                                                    |
| ------------------------- | ---------------- | -------------------------------------------------------------- |
| provider_id               | string           | Unique provider identity within the intended provider registry |
| provider_version          | string           | Provider implementation version                                |
| prediction_origin         | string           | Declared prediction source                                     |
| supported_execution_modes | tuple of strings | Supported execution modes                                      |

Provider identifiers and versions must be non-empty.

Global provider identity uniqueness will be enforced
by a future provider registry if required.

### Supported Prediction Origins

- simulated
- reference_model
- external_model

### Supported Execution Modes

- standalone
- hybrid
- integrated

External model providers cannot declare standalone mode.

Simulated and reference model providers cannot declare
integrated mode.

### PredictionRequest Fields

| Field          | Type       | Description                    |
| -------------- | ---------- | ------------------------------ |
| request_id     | string     | Request correlation identifier |
| execution_mode | string     | Requested execution mode       |
| observation    | dictionary | Canonical observation record   |
| feature_set    | dictionary | Canonical feature record       |

Request identifiers must be non-empty.

Observation and feature records must satisfy their
existing canonical contracts.

### PredictionResponse Fields

| Field            | Type       | Description                       |
| ---------------- | ---------- | --------------------------------- |
| request_id       | string     | Associated request identifier     |
| provider_id      | string     | Selected provider identifier      |
| prediction       | dictionary | Canonical prediction record       |
| model_capability | dictionary | Canonical model capability record |

The response request ID must match the request.

The response provider ID and prediction model
provider ID must match the selected provider.

### Provider Interface Methods

| Method       | Return Type        | Purpose                                    |
| ------------ | ------------------ | ------------------------------------------ |
| describe     | ProviderDescriptor | Declare provider identity and mode support |
| is_available | boolean            | Report provider availability               |
| predict      | PredictionResponse | Execute a prediction request               |

All concrete providers must implement these methods.

### Validation Functions

| Function                     | Purpose                                       |
| ---------------------------- | --------------------------------------------- |
| is_non_empty_string          | Validate string identifiers                   |
| validate_provider_descriptor | Validate provider metadata                    |
| validate_prediction_request  | Validate request and input contracts          |
| validate_prediction_response | Validate output and cross-contract alignment  |
| execute_prediction           | Execute one selected provider with validation |

Validation functions return lists of errors.

An empty error list represents successful validation.

### Error Types

| Exception                      | Meaning                           |
| ------------------------------ | --------------------------------- |
| PredictionProviderError        | Base provider exception           |
| ProviderConfigurationError     | Invalid provider configuration    |
| InvalidPredictionRequestError  | Invalid request or input contract |
| ProviderUnavailableError       | Provider unavailable              |
| ProviderExecutionError         | Unexpected execution failure      |
| InvalidPredictionResponseError | Invalid provider response         |

Provider exceptions are distinct from valid
canonical prediction failure statuses.

### Execution Mode Integrity

Standalone mode currently requires synthetic
observation data.

Simulated providers require synthetic feature data.

Integrated mode requires external observation and
feature metadata without simulated feature extraction.

Hybrid mode does not imply automatic fallback.

The standalone synthetic-data restriction must be
reviewed before authorized real-data inference.

### Request Integrity Rules

- Observation and feature contracts must be valid.
- Feature ordering must be preserved.
- Missing feature values remain null.
- Zero remains an available numerical value.
- All-missing feature requests may be accepted.
- Provider execution mode must match the request.
- Caller input records are defensively copied.

### Response Integrity Rules

- Request identifiers must match.
- Provider identifiers must match.
- Prediction origin must match provider metadata.
- Prediction execution mode must match the request.
- Canonical prediction validation must pass.
- Model capability validation must pass.
- Model identity and version must be aligned.
- Declared feature metadata must be aligned.
- Declared preprocessing metadata must be aligned.
- Score semantics must be supported.
- Clinical assessment claims are prohibited.

### Execution Boundary

The execution boundary validates one selected
provider and one prediction request.

The provider is executed at most once per
execute_prediction invocation.

No automatic retry or fallback is performed.

Invalid requests and unavailable providers prevent
prediction execution.

Valid insufficient_input or failed prediction
records may be returned as structured responses.

### Validation Fixture

| Property                | Expected Result     |
| ----------------------- | ------------------- |
| Request ID              | EXAMPLE-REQ001      |
| Provider ID             | c4-contract-fixture |
| Provider version        | fixture-v1.0.0      |
| Execution mode          | standalone          |
| Prediction ID           | EXAMPLE-PRD001      |
| Prediction origin       | simulated           |
| Prediction status       | generated           |
| Capability ID           | EXAMPLE-CAP001      |
| Target ID               | DEMO-TARGET001      |
| Score                   | 0.65                |
| Score semantics         | normalized_score    |
| Provider executions     | 1                   |
| Prediction calculation  | Not performed       |
| Trained model execution | false               |
| Clinical assessment     | false               |

The validation fixture provider returns existing
contract records.

It does not calculate new prediction scores.

### Input and Response Preservation

Defensive copies preserve ordinary JSON-compatible
caller records and isolate returned responses.

Persistent provider-side request mutation is rejected.

These checks do not constitute a security sandbox
or independently verify actual model input consumption.

### Dataset Preservation

No changes to DS01-DS10 are intended.

No existing canonical schemas or examples are
intentionally modified.

The validation provider reuses existing architecture
fixtures rather than creating training data.

### PP2 Research Alignment

The interface supports future:

- Independent reference model experiments.
- Multimodal prediction traceability.
- Model-specific explanation generation.
- Longitudinal prediction analysis.
- Multilingual explanation presentation.
- Evidence-grounded decision support.
- External Component 3 integration.

These are intended capabilities, not completed
scientific evaluation results.

### Research Integrity

- Simulated predictions remain explicitly identified.
- Provider metadata does not prove model execution.
- External metadata tests do not establish integration.
- No actual SHAP or LIME execution is performed.
- No clinical assessment is performed.
- Clinical validity has not been established.

### Known Limitations

- Production mock provider is not implemented.
- Actual reference model inference is not implemented.
- External provider communication is not implemented.
- Provider selection gateway is not implemented.
- Runtime explanation resources are not verified.
- Timeout and retry policies are not implemented.
- Request uniqueness and persistence are not enforced.
- Concurrent execution is not implemented.
- Provider version is not yet persisted in the
  canonical prediction record.
- Real-data standalone inference remains unsupported
  under the current prediction contract.
- Scientific and clinical evaluation remain pending.

### Implementation Verification

- Implementation status: Pending local confirmation
- Interface validation: Pending
- Request validation: Pending
- Response validation: Pending
- Model alignment: Pending
- Input preservation: Pending
- Previous cumulative test baseline: 370
- New provider interface tests: Pending collection
- Cumulative regression testing: Pending
- Dataset preservation: Pending local verification
- Actual trained model execution: Not performed

Record actual terminal results after local execution.

---

## Phase 1.2 Step 8 - Mock Prediction Provider

### Version Information

- Data dictionary version: 0.19.0
- Provider implementation version: 1.0.0
- Configuration version: mock-prediction-v1.0.0
- Provider interface: prediction-provider-v1.0.0
- Prediction contract: prediction-v1.0.0
- Capability contract: model-capability-v1.0.0

### Purpose

A concrete mock prediction provider was introduced
to support standalone Component 4 development and
controlled simulation testing.

The provider implements the existing prediction
provider interface without modifying its contract.

### Implementation Files

| Path                                                      | Purpose                    |
| --------------------------------------------------------- | -------------------------- |
| configs/architecture/mock_prediction_config.json          | Simulation configuration   |
| scripts/architecture/mock_prediction_provider.py          | Mock provider              |
| scripts/architecture/validate_mock_prediction_provider.py | Validation script          |
| tests/architecture/test_mock_prediction_provider.py       | Automated tests            |
| docs/architecture/mock_prediction_provider.md             | Architecture documentation |

### Configuration Fields

| Field                      | Type    | Description                                    |
| -------------------------- | ------- | ---------------------------------------------- |
| config_version             | string  | Configuration contract version                 |
| provider_id                | string  | Mock provider identifier                       |
| provider_version           | string  | Provider version                               |
| model_id                   | string  | Simulator identity                             |
| model_version              | string  | Simulator version                              |
| target_schema_id           | string  | Demonstration target schema                    |
| target_schema_version      | string  | Target schema version                          |
| target_id                  | string  | Demonstration target identifier                |
| target_name                | string  | Demonstration target name                      |
| minimum_available_features | integer | Minimum available feature count for simulation |
| scenarios                  | object  | Named sequences of simulated scores            |

### Runtime Parameters

| Parameter      | Type           | Description                     |
| -------------- | -------------- | ------------------------------- |
| scenario_name  | string         | Explicit simulation scenario    |
| sequence_index | integer        | Zero-based scenario position    |
| config         | object or null | Optional configuration override |
| available      | boolean        | Provider availability           |

### Simulation Scenarios

| Scenario                 | Positions |
| ------------------------ | --------: |
| gradual_increase         |         6 |
| gradual_decrease         |         6 |
| stable_low               |         6 |
| sudden_increase_recovery |         6 |
| fluctuating              |         6 |
| persistent_elevated      |         6 |
| Total                    |        36 |

All configured scores are synthetic normalized values.

### Output Contracts

The provider returns a PredictionResponse containing:

- request_id
- provider_id
- prediction
- model_capability

The prediction and capability records follow their
existing canonical contracts.

No new canonical dataset schema is introduced.

### Prediction Status Rules

| Condition                                | Status                      | Score                      |
| ---------------------------------------- | --------------------------- | -------------------------- |
| Minimum available features satisfied     | generated                   | Configured simulated value |
| Minimum available features not satisfied | insufficient_input          | null                       |
| Provider unavailable                     | Explicit provider exception | No response                |

### Missing Feature Handling

Available numerical zero values are not treated
as missing.

Missing feature values remain null.

Feature availability counts and modality masks are
derived from the canonical feature set.

The configured minimum feature count is a technical
simulation policy, not a clinical threshold.

### Deterministic Identity

Prediction identifiers are derived from SHA-256
digests of simulation configuration and canonical
input records.

Capability identifiers are derived from configuration
and feature schema metadata.

Identical inputs and simulation configurations produce
identical canonical prediction records.

### Timestamp Semantics

Generated predictions use a logical simulation
timestamp equal to feature generation time plus
one second.

Insufficient-input predictions use a null generation
timestamp.

Logical timestamps are not measured execution times.

### Model Capability Metadata

| Property                            | Value                 |
| ----------------------------------- | --------------------- |
| Provider ID                         | c4-mock-provider      |
| Model ID                            | c4-scenario-simulator |
| Prediction origin                   | simulated             |
| Execution mode                      | standalone            |
| Model family                        | simulated             |
| Trained model                       | false                 |
| Feature metadata available          | true                  |
| Model object available              | false                 |
| Model prediction callable available | false                 |
| Supported explanation methods       | Empty                 |
| Runtime verification                | not_runtime_verified  |
| Clinical assessment                 | false                 |

### Research Integrity

Mock prediction values are selected from controlled
scenario configurations.

They are not inferred from participant features.

The provider does not generate actual model
attributions, calibrated probabilities or clinical
assessments.

### Dataset Preservation

DS01 through DS10 remain unchanged by this
implementation.

The mock provider reads canonical contract fixtures
for validation and does not overwrite existing
research dataset files.

### Implementation Verification

Status: COMPLETED

The Mock Prediction Provider was successfully
implemented and validated in the J26-IT-388
development workspace.

#### Verified Test Results

| Validation                      | Result          |
| ------------------------------- | --------------- |
| Mock provider validator         | PASSED          |
| Simulation scenarios            | 6/6 validated   |
| Simulation positions            | 36/36 validated |
| Previous regression baseline    | 438 passed      |
| Net increase in automated tests | 99              |
| Cumulative regression tests     | 537/537 passed  |
| Failed tests                    | 0               |
| Cumulative test duration        | 48.96 seconds   |

#### Verified Provider Behaviour

- Provider ID: c4-mock-provider
- Execution mode: standalone
- Prediction origin: simulated
- Generated example score: 0.20
- Partial input available features: 2
- All-missing prediction status: insufficient_input
- All-missing prediction score: null
- Deterministic execution: PASSED
- Input preservation: PASSED
- Actual explanation eligibility: 0
- Trained model execution: false
- Clinical assessment: false

#### Regression Integrity

The combined dataset and architecture test suite
completed successfully with 537 passing tests.

No regression failures were reported.

#### Research Limitations

Successful mock provider validation establishes
technical simulation behaviour only.

It does not establish predictive accuracy,
clinical validity, actual model attribution,
explanation fidelity or external component
compatibility.

Validation of configured scenario positions
does not constitute an actual longitudinal
research experiment.

The standalone dataset quality audit result
must be recorded separately.

#### Completion Status

Phase 1.2 Step 8: COMPLETED

Next step:
Phase 1.2 Step 9 - External Adapter Interfaces.

---

## Phase 1.2 Step 9 - External Adapter Interfaces

### Version Information

- Data dictionary version: 0.20.0
- Adapter interface: external-adapter-v1.0.0
- Configuration: external-adapter-config-v1.0.0
- Previous verified regression baseline: 537 tests

### Purpose

The external adapter layer provides controlled
translation and validation between external
component outputs and canonical C4 contracts.

No existing canonical dataset schema is replaced.

### Implementation Files

| Path                                              | Purpose                    |
| ------------------------------------------------- | -------------------------- |
| configs/architecture/external_adapter_config.json | Integration policy         |
| scripts/architecture/external_adapter.py          | Adapter implementation     |
| scripts/architecture/validate_external_adapter.py | Validation script          |
| tests/architecture/test_external_adapter.py       | Automated tests            |
| docs/architecture/external_adapter_interfaces.md  | Architecture documentation |

### Component Dependency Mapping

| Component | Dependency | Supported records            |
| --------- | ---------- | ---------------------------- |
| C1        | Indirect   | observation, feature_set     |
| C2        | Indirect   | observation, feature_set     |
| C3        | Direct     | prediction, model_capability |

All upstream integrations remain unverified.

### AdapterDescriptor Fields

| Field                     | Type             | Description                        |
| ------------------------- | ---------------- | ---------------------------------- |
| adapter_id                | string           | Adapter identifier                 |
| adapter_version           | string           | Adapter implementation version     |
| source_component          | string           | C1, C2 or C3                       |
| source_schema_id          | string           | Source schema identifier           |
| supported_source_versions | tuple of strings | Explicit supported source versions |
| supported_record_types    | tuple of strings | Supported canonical record types   |
| mapping_version           | string           | Mapping definition version         |

### ExternalRecord Fields

| Field                 | Type   | Description                       |
| --------------------- | ------ | --------------------------------- |
| request_id            | string | Request correlation identifier    |
| source_component      | string | Declared source component         |
| source_schema_id      | string | Source schema identity            |
| source_schema_version | string | Source schema version             |
| source_record_id      | string | Original source record identifier |
| record_type           | string | Target canonical record type      |
| payload               | object | Original source data              |
| data_origin           | string | External source declaration       |

### AdapterContext Fields

| Field       | Type           | Description                   |
| ----------- | -------------- | ----------------------------- |
| observation | object or null | Canonical observation context |
| feature_set | object or null | Canonical feature context     |
| prediction  | object or null | Canonical prediction context  |

Required context depends on the target record type.

### AdapterResult Fields

| Field                    | Type   | Description                       |
| ------------------------ | ------ | --------------------------------- |
| request_id               | string | Request correlation identifier    |
| adapter_id               | string | Executed adapter identifier       |
| adapter_version          | string | Executed adapter version          |
| mapping_version          | string | Applied mapping version           |
| source_component         | string | Source component                  |
| source_schema_id         | string | Original source schema            |
| source_schema_version    | string | Original source schema version    |
| source_record_id         | string | Original source record identifier |
| record_type              | string | Canonical record type             |
| source_payload_digest    | string | SHA-256 source payload digest     |
| canonical_payload_digest | string | SHA-256 canonical output digest   |
| canonical_record         | object | Validated canonical output        |

### Supported Canonical Contracts

| Record type      | Contract version        |
| ---------------- | ----------------------- |
| observation      | observation-v1.0.0      |
| feature_set      | feature-v1.0.0          |
| prediction       | prediction-v1.0.0       |
| model_capability | model-capability-v1.0.0 |

### Mapping Rules

- Source fields are explicitly mapped.
- Nested dictionary paths are supported.
- Missing source fields raise mapping errors.
- Destination field conflicts are rejected.
- Null and numerical zero remain distinct.
- Unicode text is preserved.
- No implicit type coercion is performed.
- Only contract_version may be configured
  as a mapping constant.

### Provenance Rules

Synthetic and mixed source records are rejected
by the external adapter boundary.

External canonical records must retain external
data origin.

C1 and C2 evidence and feature records must
respect component-specific modality restrictions.

C3 predictions must declare external-model origin.

Model capability metadata must align with the
corresponding prediction and feature set.

Declared external provenance is not equivalent
to independently verified source authenticity.

### Error Categories

| Exception                     | Description                   |
| ----------------------------- | ----------------------------- |
| AdapterConfigurationError     | Invalid adapter configuration |
| AdapterUnavailableError       | Adapter unavailable           |
| UnsupportedExternalInputError | Unsupported source or version |
| InvalidExternalInputError     | Invalid input or context      |
| AdapterMappingError           | Field mapping failure         |
| InvalidCanonicalOutputError   | Invalid canonical output      |
| AdapterExecutionError         | Unexpected execution failure  |

### Hypothetical Validation Fixtures

Six adapter validation cases are constructed
using existing synthetic contract examples.

External metadata in these fixtures is hypothetical
and exists only for technical testing.

The fixtures do not represent actual upstream
component outputs or actual trained-model inference.

No generated fixture is added to DS01 through DS10.

### Dataset Preservation

The adapter implementation does not intentionally
modify existing research dataset records.

No canonical dataset schema version is changed.

The validation script uses in-memory copies of
existing contract examples.

### Research Integrity

The adapter layer performs structural translation
and validation only.

It does not infer mental health risk, execute
trained models, generate actual feature
attributions or establish clinical validity.

Payload digests support integrity comparison but
do not establish authenticity or data consent.

### Implementation Verification

### Implementation Verification

Status: COMPLETED

The External Adapter Interfaces implementation
was successfully validated in the J26-IT-388
development workspace.

#### Adapter Validation Results

| Validation                     | Result       |
| ------------------------------ | ------------ |
| External adapter validator     | PASSED       |
| Components covered             | 3            |
| Hypothetical adapter cases     | 6/6 passed   |
| Canonical validation           | PASSED       |
| Deterministic mapping          | PASSED       |
| Input preservation             | PASSED       |
| Version enforcement            | PASSED       |
| Synthetic source rejection     | PASSED       |
| Provenance metadata            | PASSED       |
| Silent fallback                | Disabled     |
| Actual upstream compatibility  | NOT VERIFIED |
| Actual trained model execution | False        |
| Clinical assessment            | False        |

#### Component-Level Validation

| Component | Record type      | Result |
| --------- | ---------------- | ------ |
| C1        | Observation      | PASSED |
| C1        | Feature set      | PASSED |
| C2        | Observation      | PASSED |
| C2        | Feature set      | PASSED |
| C3        | Prediction       | PASSED |
| C3        | Model capability | PASSED |

#### Automated Regression Results

| Metric                     | Result        |
| -------------------------- | ------------- |
| Previous verified baseline | 537 tests     |
| Net increase in tests      | 109           |
| Cumulative passing tests   | 646           |
| Failed tests               | 0             |
| Execution duration         | 53.99 seconds |

The combined dataset and architecture test suite
completed without reported regression failures.

#### Dataset Quality Audit

| Metric         | Result                |
| -------------- | --------------------- |
| Total checks   | 16                    |
| Passed         | 9                     |
| Failed         | 0                     |
| Warnings       | 1                     |
| Not evaluated  | 6                     |
| Overall status | PASS_WITH_LIMITATIONS |

The existing synthetic scenario overlap warning
remains documented under DQ010.

DQ011 through DQ016 remain unevaluated pending
the relevant model development, integration and
research evaluation phases.

#### Research Integrity

Successful adapter validation establishes
tested structural mapping and canonical
contract compatibility for hypothetical fixtures.

It does not establish actual upstream component
compatibility, predictive accuracy, actual model
inference, explanation fidelity or clinical validity.

#### Completion Status

Phase 1.2 Step 9: COMPLETED

Next implementation step:
Phase 1.2 Step 10 - Integration Gateway.

### Limitations

Actual source schema formats and upstream
integration endpoints remain unavailable or
unverified.

No network transport, authentication, model
inference or automatic fallback is implemented.

Adapter result persistence and orchestration
are deferred to later implementation steps.

### Next Implementation Step

Phase 1.2 Step 10 - Integration Gateway.

---

## Phase 1.2 Step 10 - Integration Gateway

### Version Information

- Data dictionary version: 0.21.0
- Gateway interface: integration-gateway-v1.0.0
- Configuration: integration-gateway-config-v1.0.0
- Previous verified regression baseline: 646 tests

### Purpose

The Integration Gateway provides a common
execution interface for registered prediction
providers and external adapters.

It reuses existing canonical contract
validation and execution boundaries.

### Implementation Files

| Path                                                 | Purpose                              |
| ---------------------------------------------------- | ------------------------------------ |
| configs/architecture/integration_gateway_config.json | Gateway policy configuration         |
| scripts/architecture/integration_gateway.py          | Registry and execution orchestration |
| scripts/architecture/validate_integration_gateway.py | Gateway validation                   |
| tests/architecture/test_integration_gateway.py       | Automated tests                      |
| docs/architecture/integration_gateway.md             | Architecture documentation           |

### Gateway Operations

| Operation                  | Description                                           |
| -------------------------- | ----------------------------------------------------- |
| prediction                 | Execute a registered prediction provider              |
| adaptation                 | Execute a registered external adapter                 |
| external_prediction_bundle | Coordinate prediction and model capability adaptation |

### Registry Structures

The gateway maintains separate in-memory
registries for prediction providers and
external adapters.

Each registered route retains its implementation
instance and validated descriptor snapshot.

Duplicate identifiers within the same registry
are rejected.

### ExecutionReceipt Fields

| Field            | Type           | Description                                |
| ---------------- | -------------- | ------------------------------------------ |
| receipt_id       | string         | Deterministic execution receipt identifier |
| gateway_version  | string         | Gateway interface version                  |
| operation        | string         | prediction or adaptation                   |
| request_id       | string         | Original request identifier                |
| route_id         | string         | Executed provider or adapter identifier    |
| route_version    | string         | Registered implementation version          |
| execution_mode   | string or null | Prediction mode or null for adaptation     |
| execution_status | string         | completed for successful execution         |
| input_digest     | string         | SHA-256 execution input digest             |
| output_digest    | string         | SHA-256 execution output digest            |
| fallback_used    | boolean        | False                                      |
| retry_count      | integer        | Zero                                       |

### GatewayPredictionResult Fields

| Field    | Type               | Description                   |
| -------- | ------------------ | ----------------------------- |
| response | PredictionResponse | Validated provider response   |
| receipt  | ExecutionReceipt   | Prediction execution metadata |

### GatewayAdaptationResult Fields

| Field   | Type             | Description                    |
| ------- | ---------------- | ------------------------------ |
| result  | AdapterResult    | Validated canonical adaptation |
| receipt | ExecutionReceipt | Adapter execution metadata     |

### ExternalPredictionBundleRequest Fields

| Field                 | Type           | Description                      |
| --------------------- | -------------- | -------------------------------- |
| bundle_id             | string         | Bundle correlation identifier    |
| prediction_adapter_id | string         | Registered C3 prediction adapter |
| capability_adapter_id | string         | Registered C3 capability adapter |
| prediction_record     | ExternalRecord | External prediction payload      |
| capability_record     | ExternalRecord | External capability payload      |
| observation           | object         | Canonical observation            |
| feature_set           | object         | Canonical feature set            |

### GatewayBundleResult Fields

| Field                 | Type          | Description                      |
| --------------------- | ------------- | -------------------------------- |
| bundle_id             | string        | Original bundle identifier       |
| prediction            | object        | Validated canonical prediction   |
| model_capability      | object        | Validated canonical capability   |
| prediction_adaptation | AdapterResult | Prediction mapping result        |
| capability_adaptation | AdapterResult | Capability mapping result        |
| receipts              | tuple         | Two completed execution receipts |
| bundle_digest         | string        | SHA-256 bundle digest            |

### Error Categories

| Exception                 | Description                           |
| ------------------------- | ------------------------------------- |
| GatewayConfigurationError | Invalid gateway configuration         |
| GatewayRegistrationError  | Invalid or duplicate registration     |
| GatewayRoutingError       | Unknown or unsupported route          |
| GatewayRequestError       | Invalid gateway request               |
| GatewayDescriptorError    | Registered descriptor inconsistency   |
| GatewayExecutionError     | Provider or adapter execution failure |
| GatewayBundleError        | External bundle execution failure     |

### GatewayExecutionError Metadata

| Field      | Type   | Description               |
| ---------- | ------ | ------------------------- |
| operation  | string | Failed operation          |
| route_id   | string | Selected route            |
| request_id | string | Request identifier        |
| cause_type | string | Underlying exception type |

### GatewayBundleError Metadata

| Field              | Type   | Description                    |
| ------------------ | ------ | ------------------------------ |
| bundle_id          | string | Failed bundle identifier       |
| stage              | string | Failed execution stage         |
| cause_type         | string | Underlying exception type      |
| completed_receipts | tuple  | Receipts from completed stages |

### Execution Rules

- Route selection is explicit.
- Existing canonical validators remain active.
- Registered descriptors must remain consistent.
- Original input records are preserved.
- Successful results include execution receipts.
- Silent fallback is prohibited.
- Automatic retries are prohibited.
- Partial bundles are not returned as successful
  completed bundles.

### Execution Status Semantics

A completed gateway execution indicates
successful return of a valid canonical result.

It does not imply that a prediction was generated.

Prediction status remains independently defined
by the canonical prediction contract.

### Digest and Provenance Rules

Execution digests use SHA-256 over deterministic
JSON serialization.

Receipts retain request and route identifiers
without embedding raw evidence payloads.

Receipt identifiers are deterministic and
are not unique execution event identifiers.

Digests do not independently establish
source authenticity, authorization or consent.

### Dataset Preservation

No existing DS01 through DS10 dataset records
are intentionally modified.

No canonical dataset schemas are changed.

Validation reuses existing mock provider and
hypothetical external adapter fixtures.

### Research Integrity

The gateway performs software orchestration
and canonical validation.

It does not independently execute a trained
model, calculate actual SHAP or LIME values,
or establish clinical validity.

Hypothetical external fixtures remain restricted
to technical integration testing.

### Implementation Verification

Status: COMPLETED

The Integration Gateway implementation was
successfully validated in the J26-IT-388
development workspace.

#### Gateway Validation Results

| Validation                       | Result |
| -------------------------------- | ------ |
| Gateway validator                | PASSED |
| Provider registration            | PASSED |
| Standalone prediction            | PASSED |
| Deterministic execution          | PASSED |
| Execution receipt                | PASSED |
| Insufficient input handling      | PASSED |
| Duplicate registration rejection | PASSED |
| Unknown route rejection          | PASSED |
| Unavailable provider handling    | PASSED |
| External prediction bundle       | PASSED |
| Model alignment                  | PASSED |
| Partial bundle failure handling  | PASSED |

#### External Adapter Execution

| Component | Record type      | Result |
| --------- | ---------------- | ------ |
| C1        | Observation      | PASSED |
| C1        | Feature set      | PASSED |
| C2        | Observation      | PASSED |
| C2        | Feature set      | PASSED |
| C3        | Prediction       | PASSED |
| C3        | Model capability | PASSED |

#### Gateway Runtime Verification

| Property                       | Result                     |
| ------------------------------ | -------------------------- |
| Interface version              | integration-gateway-v1.0.0 |
| Registered providers           | 1                          |
| Registered adapters            | 6                          |
| Hypothetical adapter cases     | 6/6 passed                 |
| Standalone example score       | 0.2                        |
| Successful bundle receipts     | 2                          |
| Routing strategy               | Explicit                   |
| Silent fallback                | Disabled                   |
| Automatic retry                | Disabled                   |
| Actual upstream compatibility  | NOT VERIFIED               |
| Actual trained model execution | False                      |
| Clinical assessment            | False                      |

The standalone example score is generated by
the deterministic mock prediction provider.

It does not represent a trained-model prediction,
clinical probability or validated mental health
risk estimate.

#### Automated Regression Results

| Metric                          | Result        |
| ------------------------------- | ------------- |
| Previous verified baseline      | 646 tests     |
| Net increase in automated tests | 114           |
| Cumulative passing tests        | 760           |
| Failed tests                    | 0             |
| Execution duration              | 54.48 seconds |

The combined dataset and architecture regression
suite completed without reported failures.

Separate execution of the previous standalone
mock and external adapter validators was not
independently confirmed in the supplied output.

#### Dataset Quality Audit

| Metric         | Result                |
| -------------- | --------------------- |
| Total checks   | 16                    |
| Passed         | 9                     |
| Failed         | 0                     |
| Warnings       | 1                     |
| Not evaluated  | 6                     |
| Overall status | PASS_WITH_LIMITATIONS |

The existing synthetic scenario overlap warning
remains documented under DQ010.

DQ011 through DQ016 remain unevaluated pending
the relevant model development, integration
and research evaluation phases.

#### Research Integrity

Successful gateway validation establishes tested
software orchestration, explicit routing,
canonical validation reuse, execution receipt
generation and hypothetical adapter integration.

It does not establish actual upstream component
compatibility, predictive accuracy, explanation
fidelity or clinical validity.

Execution receipts are deterministic integrity
metadata rather than authenticated audit records
or unique execution event identifiers.

### Limitations

Registries and execution receipts are
currently in-memory structures.

No persistent execution history, concurrency
management, authentication, network transport
or transactional rollback is implemented.

Automatic execution mode selection is deferred
to Phase 1.2 Step 11.

### Next Implementation Step

Phase 1.2 Step 11 - Execution Mode Management.

---

## Phase 1.2 Step 11 - Execution Mode Management

### Version Information

- Data dictionary version: 0.22.0
- Interface: execution-mode-manager-v1.0.0
- Configuration: execution-mode-config-v1.0.0
- Previous verified regression baseline: 760 tests

### Purpose

The Execution Mode Manager provides centralized
execution policy, dependency readiness management,
explicit mode transitions and gateway-linked
execution provenance.

### Implementation Files

| Path                                                    | Responsibility                 |
| ------------------------------------------------------- | ------------------------------ |
| configs/architecture/execution_mode_config.json         | Mode policy configuration      |
| scripts/architecture/execution_mode_manager.py          | Mode management implementation |
| scripts/architecture/validate_execution_mode_manager.py | Validation pipeline            |
| tests/architecture/test_execution_mode_manager.py       | Automated tests                |
| docs/architecture/execution_mode_management.md          | Architecture documentation     |

### Configuration Fields

| Field                            | Type    | Description                       |
| -------------------------------- | ------- | --------------------------------- |
| config_version                   | string  | Configuration version             |
| interface_version                | string  | Mode manager interface version    |
| default_mode                     | string  | standalone                        |
| allow_automatic_transition       | boolean | False                             |
| allow_silent_fallback            | boolean | False                             |
| allow_automatic_retry            | boolean | False                             |
| require_transition_reason        | boolean | True                              |
| require_explicit_route_selection | boolean | True                              |
| supported_dependencies           | array   | C1, C2 and C3                     |
| modes                            | object  | Supported execution mode policies |

### Mode Policy Fields

| Field                            | Type    | Description                       |
| -------------------------------- | ------- | --------------------------------- |
| allowed_prediction_origins       | array   | Permitted prediction origins      |
| allowed_data_origins             | array   | Permitted canonical data origins  |
| allow_external_adapters          | boolean | External adapter permission       |
| allow_external_prediction_bundle | boolean | External bundle permission        |
| required_verified_dependencies   | array   | Mode-level readiness requirements |

### Supported Execution Modes

| Mode       | Prediction origins                         | Data origins               |
| ---------- | ------------------------------------------ | -------------------------- |
| standalone | simulated, reference_model                 | synthetic                  |
| hybrid     | simulated, reference_model, external_model | synthetic, external, mixed |
| integrated | external_model                             | external                   |

Mode permissions remain subject to provider
descriptors and canonical contract constraints.

### DependencyReadiness Fields

| Field              | Type           | Description                   |
| ------------------ | -------------- | ----------------------------- |
| component_id       | string         | C1, C2 or C3                  |
| status             | string         | Declared readiness state      |
| evidence_reference | string or null | Readiness evidence identifier |
| reason             | string         | Readiness update explanation  |

### Dependency Readiness States

| State                | Meaning                                |
| -------------------- | -------------------------------------- |
| unknown              | Availability not established           |
| unavailable          | Declared unavailable                   |
| available_unverified | Available but compatibility unverified |
| verified             | Compatibility verification declared    |

Verified readiness requires a non-empty
evidence reference.

Readiness declarations are not independently
authenticated by the manager.

### ModeTransition Fields

| Field            | Type    | Description                            |
| ---------------- | ------- | -------------------------------------- |
| transition_id    | string  | Deterministic transition identifier    |
| transition_index | integer | Sequential successful transition index |
| previous_mode    | string  | Previously active mode                 |
| target_mode      | string  | Newly activated mode                   |
| reason           | string  | Explicit transition reason             |
| readiness_digest | string  | SHA-256 dependency readiness digest    |

### ModeSnapshot Fields

| Field                | Type    | Description                      |
| -------------------- | ------- | -------------------------------- |
| interface_version    | string  | Mode manager interface version   |
| active_mode          | string  | Current active mode              |
| transition_count     | integer | Number of successful transitions |
| dependencies         | tuple   | Dependency readiness records     |
| configuration_digest | string  | SHA-256 configuration digest     |
| state_digest         | string  | SHA-256 state digest             |

### ModeExecutionContext Fields

| Field               | Type    | Description                                |
| ------------------- | ------- | ------------------------------------------ |
| context_id          | string  | Deterministic execution context identifier |
| interface_version   | string  | Mode manager interface version             |
| operation           | string  | Managed operation type                     |
| active_mode         | string  | Mode captured before execution             |
| route_id            | string  | Selected provider or adapter route         |
| request_id          | string  | Original request identifier                |
| transition_count    | integer | Transition count before execution          |
| state_digest        | string  | Pre-execution state digest                 |
| gateway_receipt_ids | tuple   | Associated gateway receipt identifiers     |
| fallback_used       | boolean | False                                      |

### Managed Result Structures

| Structure               | Fields                                        |
| ----------------------- | --------------------------------------------- |
| ManagedPredictionResult | GatewayPredictionResult, ModeExecutionContext |
| ManagedAdaptationResult | GatewayAdaptationResult, ModeExecutionContext |
| ManagedBundleResult     | GatewayBundleResult, ModeExecutionContext     |

### Mode Readiness Assessment

| Field                      | Type    | Description                             |
| -------------------------- | ------- | --------------------------------------- |
| mode                       | string  | Assessed execution mode                 |
| dependency_ready           | boolean | Required dependency readiness satisfied |
| required_dependencies      | tuple   | Required dependency identifiers         |
| unverified_dependencies    | tuple   | Dependencies not declared verified      |
| route_availability_checked | boolean | False                                   |

### Provider Eligibility Assessment

| Field                        | Type    | Description                           |
| ---------------------------- | ------- | ------------------------------------- |
| provider_id                  | string  | Selected provider identifier          |
| mode                         | string  | Active execution mode                 |
| prediction_origin            | string  | Declared provider prediction origin   |
| eligible                     | boolean | Mode and readiness policies satisfied |
| reasons                      | tuple   | Eligibility rejection reasons         |
| runtime_availability_checked | boolean | False                                 |

### Error Categories

| Exception                | Description                      |
| ------------------------ | -------------------------------- |
| ModeConfigurationError   | Invalid mode configuration       |
| InvalidModeError         | Unsupported execution mode       |
| ModeTransitionError      | Invalid mode transition          |
| DependencyReadinessError | Required dependency not verified |
| ModePolicyError          | Active mode policy violation     |
| ModeRequestError         | Invalid managed request          |
| ManagedExecutionError    | Gateway execution failure        |

### ManagedExecutionError Fields

| Field      | Type   | Description                       |
| ---------- | ------ | --------------------------------- |
| operation  | string | Failed operation                  |
| mode       | string | Active mode at execution          |
| route_id   | string | Selected execution route          |
| cause_type | string | Underlying gateway exception type |

### Transition Rules

- Standalone is the initial default mode.
- Transitions require an explicit reason.
- Same-mode transitions are rejected.
- Target mode readiness must be satisfied.
- Rejected transitions preserve current state.
- Readiness updates do not activate modes.
- Readiness loss does not trigger fallback.

### External Execution Rules

External adapter execution requires verified
readiness of the corresponding source component.

External prediction bundles require verified
C3 readiness.

Integrated mode requires external canonical
observation and feature origins.

Returned prediction metadata must match the
active execution mode.

### Provenance Rules

State, transition and execution context
identifiers are deterministic.

Execution contexts link the pre-execution mode
state with gateway execution receipts.

These identifiers are not globally unique event
identifiers or authenticated audit signatures.

### Dataset Preservation

No existing DS01 through DS10 records are
intentionally modified.

No existing canonical schemas are changed.

Validation reuses the existing mock provider
and hypothetical external adapter fixtures.

### Research Integrity

Hypothetical readiness declarations are restricted
to technical validation.

They do not establish actual C1, C2 or C3
integration readiness.

The manager does not calculate risk scores,
execute SHAP or LIME, or establish clinical
validity.

### Implementation Verification

Status: COMPLETED - LOCAL VALIDATION PASSED

| Validation                      | Verified Result               |
| ------------------------------- | ----------------------------- |
| Mode manager validator          | PASSED                        |
| Interface version               | execution-mode-manager-v1.0.0 |
| Supported execution modes       | 3                             |
| Default execution mode          | standalone                    |
| Supported external dependencies | 3                             |
| Initial dependency readiness    | unknown                       |
| Standalone prediction           | PASSED                        |
| Standalone example score        | 0.2                           |
| Deterministic execution context | PASSED                        |
| Gateway receipt linkage         | PASSED                        |
| Insufficient input handling     | PASSED                        |
| Unverified transition rejection | PASSED                        |
| Standalone adapter isolation    | PASSED                        |
| Explicit hybrid transition      | PASSED                        |
| Provider mode compatibility     | PASSED                        |
| Adapter readiness enforcement   | PASSED                        |
| Hybrid adapter execution        | PASSED                        |
| Integrated fixture execution    | PASSED                        |
| Integrated bundle provenance    | PASSED                        |
| Integrated bundle receipts      | 2                             |
| Dependency readiness loss       | PASSED                        |
| Explicit recovery transition    | PASSED                        |
| Runtime unavailability handling | PASSED                        |
| Automatic mode transitions      | Disabled                      |
| Silent fallback                 | Disabled                      |
| Automatic retry                 | Disabled                      |
| Previous regression baseline    | 760 passed                    |
| Net additional automated tests  | 145                           |
| Cumulative regression tests     | 905 passed                    |
| Failed automated tests          | 0                             |
| Regression execution duration   | 59.25 seconds                 |
| Integration Gateway regression  | PASSED                        |
| Dataset quality audit           | PASS_WITH_LIMITATIONS         |
| Dataset quality checks          | 16                            |
| Passed quality checks           | 9                             |
| Failed quality checks           | 0                             |
| Quality warnings                | 1                             |
| Quality checks not evaluated    | 6                             |
| Actual upstream readiness       | NOT VERIFIED                  |
| Actual trained model execution  | False                         |
| Clinical assessment             | False                         |

### Verified Implementation Outcome

The Execution Mode Manager successfully passed
local configuration, dependency readiness,
mode transition, provider eligibility and
managed execution validation.

Standalone prediction remains operational without
verified external dependencies.

Hybrid adapter execution requires explicitly
declared readiness of the relevant component.

Integrated fixture execution requires declared
C3 readiness and compatible external prediction
and model capability records.

Loss of required readiness blocks affected
execution without automatically changing the
active mode or substituting another provider.

The existing Integration Gateway validation
continues to pass.

The cumulative automated regression suite
increased from 760 to 905 passing tests,
representing a net increase of 145 tests.

All 905 tests passed in 59.25 seconds.

The dataset quality audit retained its
PASS_WITH_LIMITATIONS status, with zero
failed quality checks.

### Verification Boundaries

External readiness declarations used during
validation are hypothetical test fixtures.

Successful fixture validation does not establish
actual upstream component compatibility,
actual trained model execution, predictive
accuracy, explanation effectiveness or clinical
validity.

The dataset audit confirms the existing tested
quality conditions but does not independently
establish byte-level dataset preservation.

Actual upstream integration remains pending.

### Current Limitations

Readiness declarations and transition history
are maintained in memory.

No independent upstream readiness verification,
persistent state management or concurrency
control is implemented.

Mode policy checks are not security authorization.

Post-adaptation policy rejection does not roll
back completed adapter operations.

### Next Implementation Step

Phase 1.2 Step 12 - Integration Independence Testing.

# Component 4 - Integration Independence Testing

## 1. Document Information

- Project: J26-IT-388
- Component: C4
- Phase: 1.2
- Step: 12
- Interface: integration-independence-v1.0.0
- Report version: 1.0.0
- Development strategy: Standalone-first
- Previous verified regression baseline: 905 tests
- Implementation verification: Pending local validation

## 2. Purpose

Integration Independence Testing evaluates the
combined Component 4 architecture under controlled
standalone, hybrid and integrated execution
conditions.

The purpose is to verify independent technical
operation, contract consistency, dependency
isolation, explicit recovery and research
provenance preservation.

## 3. Testing Scope

The system-level suite exercises:

- Observation and evidence contracts
- Feature contracts
- Prediction contracts
- Model capability contracts
- Model alignment validation
- Prediction provider interface
- Mock prediction provider
- External adapter interfaces
- Integration Gateway
- Execution Mode Manager
- Explanation eligibility assessment

The suite reuses existing validated fixtures
and implementation boundaries.

## 4. Testing Levels

Previous implementation steps established
individual contract and module behavior.

Step 12 extends verification to cross-layer
execution and dependency failure scenarios.

It does not replace the existing automated
regression suite.

## 5. Standalone Independence

Standalone execution is tested when external
dependencies are unknown and unavailable.

All six configured mock scenarios and their
36 score positions are exercised through the
Execution Mode Manager and Integration Gateway.

The scores remain simulated technical fixtures.

The scenario position tests do not constitute
actual longitudinal model inference.

## 6. Missing Input Handling

Partial modality availability is tested using
the existing canonical feature fixture.

Complete feature unavailability must produce
an insufficient_input prediction outcome.

Unavailable prediction scores must remain null.

Missing values must not be silently replaced
with valid zero-valued observations.

## 7. Contract Consistency

The complete standalone execution output is
checked against the existing observation,
feature, prediction and model capability
validators.

Prediction and model capability alignment
is additionally verified.

## 8. Execution Provenance

System-level verification checks linkage between:

- Original request identifier
- Selected execution route
- Mode state digest
- Execution context identifier
- Gateway receipt identifier

These identifiers support deterministic
technical traceability.

They are not authenticated audit signatures.

## 9. Mode Isolation

Standalone mode must reject external adapter
execution.

Integrated mode activation must reject
unverified C3 dependency readiness.

Rejected transitions must preserve existing
mode state and transition history.

## 10. Selective Hybrid Integration

Hybrid testing verifies that a compatible C1
adapter can execute with declared C1 readiness
while C2 and C3 remain unknown.

External records are hypothetical fixtures.

The test does not establish actual C1
compatibility.

## 11. Integrated Fixture Execution

Integrated testing validates the external
prediction and model capability bundle through
the existing Gateway and Mode Manager.

The bundle must retain both execution receipts.

No actual external model inference is performed.

## 12. Dependency Failure Isolation

Loss of required C3 readiness must block
affected integrated execution.

The active execution mode must remain unchanged.

Unavailable providers must not be replaced
automatically by alternative providers.

Partial bundle failure must retain completed
receipt information without returning a
successful complete bundle.

## 13. Explicit Recovery

Recovery from an unavailable integrated
dependency requires an explicit mode transition
or restoration of the required readiness.

The suite verifies an explicit transition from
integrated to standalone followed by a
successful local simulated prediction.

## 14. Explainability Integrity

Simulated prediction capability records must
not declare eligibility for actual model
attribution.

The suite verifies explanation method
eligibility enforcement.

Actual SHAP or LIME explanation generation
is outside the current implementation scope.

## 15. Asset Integrity

Before and after system-level execution,
SHA-256 manifests are calculated for files
under the following directories:

- data/synthetic
- data/schemas
- data/configs
- contracts/schemas
- contracts/examples

Manifest comparison detects:

- Added assets
- Removed assets
- Modified asset contents

Any detected difference causes the overall
independence report to fail.

The check covers selected local assets during
the validation run.

It does not establish historical authenticity
or prove that assets were unchanged before
the run began.

## 16. Scenario Registry

| ID     | Scenario                                 |
| ------ | ---------------------------------------- |
| IIT001 | Standalone with unknown dependencies     |
| IIT002 | Standalone with unavailable dependencies |
| IIT003 | All mock scenario positions              |
| IIT004 | Deterministic cross-layer execution      |
| IIT005 | Partial modality availability            |
| IIT006 | Complete feature unavailability          |
| IIT007 | Canonical contract consistency           |
| IIT008 | Execution provenance linkage             |
| IIT009 | Standalone external adapter isolation    |
| IIT010 | Unverified integrated transition         |
| IIT011 | Hybrid selective integration             |
| IIT012 | Integrated external prediction bundle    |
| IIT013 | Integrated dependency readiness loss     |
| IIT014 | Explicit standalone recovery             |
| IIT015 | Provider failure without substitution    |
| IIT016 | Partial external bundle failure          |
| IIT017 | Simulated explanation eligibility        |
| IIT018 | Input and response preservation          |

## 17. Scenario Execution

Each scenario returns a structured result
containing its identifier, name, category,
status, verification details and optional error.

Individual scenario failures are collected
without automatically terminating the remaining
scenario executions.

Unexpected or non-serializable scenario results
are classified as failures.

## 18. Report Generation

Generated reports:

- reports/architecture/integration_independence_report.json
- reports/architecture/integration_independence_report.md

The JSON report contains structured validation
results, asset integrity information, research
boundaries and a deterministic report digest.

The Markdown report provides a human-readable
representation of the same validation evidence.

## 19. Overall Status Rules

PASS_WITH_LIMITATIONS requires:

- All registered scenarios pass.
- No selected asset additions are detected.
- No selected asset removals are detected.
- No selected asset content changes are detected.

FAIL indicates one or more scenario failures
or an asset preservation failure.

Successful technical validation retains the
limitations associated with simulated and
hypothetical external fixtures.

## 20. Automated Test Strategy

Automated tests verify:

- Scenario registry consistency
- Individual system-level scenarios
- Scenario result serialization
- Expected exception handling
- Failure collection and continuation
- Asset manifest determinism
- Added, removed and modified asset detection
- Complete suite status
- Report digest verification
- Research integrity boundaries
- JSON and Markdown report generation

Intentional asset modification tests use
temporary test directories rather than
research dataset assets.

## 21. Research Relevance

The testing framework supports independent
research development and reproducible technical
integration evidence.

It demonstrates whether the current software
architecture can operate without verified
external components under controlled conditions.

It does not establish predictive accuracy,
clinical effectiveness or the scientific
validity of explanation methods.

## 22. Current Limitations

- External records are hypothetical fixtures.
- Actual upstream compatibility remains unverified.
- Readiness declarations are not authenticated.
- Mock scores are not trained-model predictions.
- Actual longitudinal inference is not performed.
- Actual SHAP and LIME attribution is not performed.
- No network-level integration testing is performed.
- No concurrent execution testing is performed.
- No clinical or expert validation is established.
- Asset preservation covers selected directories
  during the current execution only.
- Report digests are not digital signatures.

## 23. Verification Commands

    python scripts/architecture/validate_integration_independence.py

    python -m pytest tests/architecture/test_integration_independence.py -v

    python -m pytest tests/dataset tests/architecture -q

    python scripts/architecture/validate_execution_mode_manager.py

    python scripts/architecture/validate_integration_gateway.py

    python scripts/dataset/validate_dataset_quality.py

### Implementation Verification

Status: COMPLETED - LOCAL VALIDATION PASSED

| Verification                       | Result                          |
| ---------------------------------- | ------------------------------- |
| Integration independence validator | PASSED                          |
| Interface version                  | integration-independence-v1.0.0 |
| System-level scenarios             | 18                              |
| Passed scenarios                   | 18                              |
| Failed scenarios                   | 0                               |
| Mock scenario positions            | 36                              |
| Asset preservation                 | PASSED                          |
| Monitored asset count              | 41                              |
| JSON report generation             | PASSED                          |
| Markdown report generation         | PASSED                          |
| Previous regression baseline       | 905 passed                      |
| Net additional automated tests     | 83                              |
| Cumulative regression tests        | 988 passed                      |
| Failed automated tests             | 0                               |
| Regression execution duration      | 78.74 seconds                   |
| Mode Manager regression            | PASSED                          |
| Gateway regression                 | PASSED                          |
| Dataset quality audit              | PASS_WITH_LIMITATIONS           |
| Actual upstream compatibility      | NOT VERIFIED                    |
| Actual trained model execution     | False                           |
| Actual explanation generation      | False                           |
| Clinical assessment                | False                           |

The system-level validation successfully
verified all 18 registered scenarios.

All 41 monitored dataset and contract assets
were preserved during the validation run.

The cumulative regression suite increased
from 905 to 988 passing automated tests.

External integration remains verified only
under hypothetical fixtures.

The results establish controlled technical
behavior, not predictive accuracy, actual
explanation effectiveness or clinical validity.

## 25. Next Implementation Step

Phase 1.2 Step 13 - Minimum Integration
Requirements and Phase 2 Readiness.

---

## Phase 1.2 Step 13 - Minimum Integration Requirements

### Version Information

- Data dictionary version: 0.24.0
- Requirements version: minimum-integration-v1.0.0
- Readiness interface: phase1-readiness-v1.0.0
- Previous verified regression baseline: 988

### Purpose

Defines the minimum external integration
requirements and technical readiness conditions
for independent reference model development.

### Implementation Files

| Path                                                       | Responsibility                     |
| ---------------------------------------------------------- | ---------------------------------- |
| configs/architecture/minimum_integration_requirements.json | Versioned integration requirements |
| scripts/architecture/phase1_readiness.py                   | Readiness assessment and reporting |
| scripts/architecture/validate_phase1_readiness.py          | Runtime validation entry point     |
| tests/architecture/test_phase1_readiness.py                | Automated readiness tests          |
| docs/architecture/minimum_integration_requirements.md      | Integration handover documentation |
| reports/architecture/phase1_readiness_report.json          | Structured readiness evidence      |
| reports/architecture/phase1_readiness_report.md            | Human-readable readiness evidence  |

### Requirements Inventory

| Component | Dependency | Requirement count |
| --------- | ---------- | ----------------- |
| C1        | Indirect   | 8                 |
| C2        | Indirect   | 8                 |
| C3        | Direct     | 14                |
| Total     | External   | 30                |

### Requirements Configuration Fields

| Field                   | Type    | Description                                  |
| ----------------------- | ------- | -------------------------------------------- |
| requirements_version    | string  | Requirements configuration version           |
| project_id              | string  | J26-IT-388                                   |
| component_id            | string  | C4                                           |
| development_strategy    | string  | standalone_first                             |
| silent_fallback_allowed | boolean | False                                        |
| components              | object  | External component requirements              |
| canonical_contracts     | object  | Required contract versions                   |
| acceptance_gates        | array   | Integration acceptance gate identifiers      |
| phase2_prerequisites    | object  | Independent development readiness conditions |
| research_boundaries     | object  | Current research verification limitations    |

### Component Requirement Fields

| Field               | Type   | Description                                   |
| ------------------- | ------ | --------------------------------------------- |
| dependency_type     | string | direct or indirect                            |
| verification_status | string | unverified                                    |
| requirements        | object | Requirement identifier to description mapping |

### Regression Result Fields

| Field     | Type    | Description                                        |
| --------- | ------- | -------------------------------------------------- |
| exit_code | integer | Pytest process exit code                           |
| passed    | integer | Passing test count                                 |
| failed    | integer | Failed test count                                  |
| errors    | integer | Test error count                                   |
| skipped   | integer | Skipped test count                                 |
| xfailed   | integer | Expected-failure count                             |
| xpassed   | integer | Unexpected-pass count when separately identifiable |

Regression evidence is extracted from the
current pytest JUnit XML output.

Strict xfail handling is requested.

Non-strict XPASS outcomes may not be separately
identifiable in standard JUnit XML.

### Readiness Report Fields

| Field                                | Type    | Description                            |
| ------------------------------------ | ------- | -------------------------------------- |
| interface_version                    | string  | Readiness interface version            |
| project_id                           | string  | Project identifier                     |
| component_id                         | string  | Component identifier                   |
| phase                                | string  | 1.2                                    |
| step                                 | integer | 13                                     |
| overall_status                       | string  | READY_WITH_LIMITATIONS or NOT_READY    |
| phase1_technical_foundation_complete | boolean | Technical closure decision             |
| phase2_independent_development_ready | boolean | Independent development readiness      |
| actual_external_integration_ready    | boolean | Actual upstream readiness decision     |
| clinical_deployment_ready            | boolean | Clinical deployment readiness          |
| requirements_count                   | integer | Total requirement count                |
| requirements_by_component            | object  | Component requirement counts           |
| checks                               | array   | Readiness validation results           |
| regression                           | object  | Actual regression results              |
| validator_exit_codes                 | object  | Existing validator process outcomes    |
| monitored_assets                     | integer | Current monitored asset count          |
| asset_manifest_digest                | string  | Current asset manifest SHA-256         |
| verification_boundaries              | object  | Research limitations                   |
| next_phase                           | string  | Next development phase                 |
| limitations                          | array   | Explicit readiness limitations         |
| report_digest                        | string  | SHA-256 of report excluding this field |

### Readiness Check Fields

| Field  | Type   | Description                   |
| ------ | ------ | ----------------------------- |
| check  | string | Readiness check identifier    |
| status | string | PASS or FAIL                  |
| errors | array  | Validation error descriptions |

### Readiness Validation Categories

- Integration requirements
- Canonical contract inventory
- Independence report
- Regression suite
- Existing validators

### Dataset Preservation

Existing DS01 through DS10 datasets are not
intentionally modified.

The current asset manifest is compared with
the Step 12 independence report evidence.

The readiness runner also checks preservation
across its complete validation execution.

### Research Integrity

Technical readiness does not establish actual
model performance or clinical effectiveness.

External requirements are proposed integration
deliverables and remain subject to upstream
developer and supervisor agreement.

Synthetic data is not clinical ground truth.

### Implementation Verification

Status: PENDING LOCAL VALIDATION

| Verification                          | Result      |
| ------------------------------------- | ----------- |
| Integration requirements              | Expected 30 |
| Canonical contracts                   | Expected 5  |
| Independence scenarios                | Expected 18 |
| Previous regression baseline          | 988 passed  |
| Additional readiness tests            | Pending     |
| Cumulative regression tests           | Pending     |
| Asset preservation                    | Pending     |
| Phase 1 technical closure             | Pending     |
| Phase 2 independent readiness         | Pending     |
| Actual external integration readiness | False       |
| Clinical deployment readiness         | False       |

### Current Limitations

Actual upstream integration, model training,
explanation generation and scientific evaluation
remain pending.

Report digests are not authenticated signatures.

Independent development readiness does not
constitute institutional or ethics approval.

### Next Implementation Phase

Phase 2 - Independent Reference Model Development.

---

## Phase 2 Step 1 - Reference Model Target Definition

### Version Information

- Data dictionary version: 0.25.0
- Configuration version: reference-target-v1.0.0
- Target schema ID: c4-reference-targets
- Target schema version: 1.0.0
- Target ID: REF-TARGET001
- Previous verified regression baseline: 1053

### Purpose

Establishes a versioned experimental target
definition and deterministic synthetic label
generation rule for independent reference
model development.

### Implementation Files

| Path                                          | Responsibility                          |
| --------------------------------------------- | --------------------------------------- |
| configs/modeling/reference_target_config.json | Target definition and research policies |
| scripts/modeling/reference_target.py          | Label generation and validation         |
| scripts/modeling/validate_reference_target.py | Runtime target validation               |
| tests/modeling/test_reference_target.py       | Automated target and label tests        |
| docs/modeling/reference_target_strategy.md    | Architecture and research methodology   |

### Target Definition

| Property           | Value                          |
| ------------------ | ------------------------------ |
| target_id          | REF-TARGET001                  |
| target_name        | synthetic_elevated_state       |
| learning_task      | binary_classification          |
| prediction_unit    | participant_observation_window |
| prediction_horizon | current_window                 |
| negative_class     | 0                              |
| positive_class     | 1                              |
| positive_threshold | 0.60                           |
| score_semantics    | probability                    |
| calibration_status | not_evaluated                  |

### Target Configuration Fields

| Field                         | Type   | Description                                |
| ----------------------------- | ------ | ------------------------------------------ |
| config_version                | string | Versioned target configuration             |
| target_schema_id              | string | Reference target schema identifier         |
| target_schema_version         | string | Target schema version                      |
| target_id                     | string | Target identifier                          |
| target_name                   | string | Experimental target name                   |
| learning_task                 | string | Binary classification                      |
| prediction_unit               | string | Participant observation window             |
| prediction_horizon            | string | Current window                             |
| label_definition              | object | Synthetic label generation rule            |
| output_definition             | object | Model output semantics                     |
| dataset_policy                | object | Dataset suitability and usage restrictions |
| prohibited_feature_categories | array  | Information excluded from model inputs     |
| candidate_models              | array  | Proposed baseline models                   |
| research_boundaries           | object | Research interpretation restrictions       |

### Label Definition Fields

| Field                | Type    | Description                      |
| -------------------- | ------- | -------------------------------- |
| source               | string  | synthetic_reference_state        |
| source_minimum       | number  | Inclusive minimum of 0.0         |
| source_maximum       | number  | Inclusive maximum of 1.0         |
| positive_threshold   | number  | Experimental threshold of 0.60   |
| positive_operator    | string  | greater_than_or_equal            |
| negative_class       | integer | 0                                |
| positive_class       | integer | 1                                |
| missing_label_policy | string  | exclude_from_supervised_training |

### Generated Label Record Fields

| Field                  | Type            | Description                          |
| ---------------------- | --------------- | ------------------------------------ |
| target_schema_id       | string          | Target schema identifier             |
| target_schema_version  | string          | Target schema version                |
| target_id              | string          | Target identifier                    |
| participant_id         | string          | Synthetic participant identifier     |
| observation_id         | string          | Observation identifier               |
| label_value            | integer or null | Binary label or unavailable label    |
| label_status           | string          | available or missing                 |
| label_provenance       | object          | Label source and generation metadata |
| data_origin            | string          | synthetic                            |
| is_clinical_assessment | boolean         | False                                |

### Label Provenance Fields

| Field            | Type           | Description                       |
| ---------------- | -------------- | --------------------------------- |
| source_kind      | string         | synthetic_reference_state         |
| source_record_id | string         | Declared source record identifier |
| rule_version     | string         | Label generation rule version     |
| reference_state  | number or null | Synthetic reference state         |

The reference state is retained for label
reproducibility and must not be included
in the model feature matrix.

### Label Value Semantics

| Value | Meaning                      |
| ----- | ---------------------------- |
| 0     | Non-elevated synthetic state |
| 1     | Elevated synthetic state     |
| null  | Missing label                |

These values do not represent clinical
diagnoses or validated mental health states.

### Label Generation Rules

1. Reference states must be finite numeric values.
2. Boolean values are not accepted as numeric states.
3. Valid reference states range from 0.0 to 1.0.
4. Values below 0.60 produce label 0.
5. Values at or above 0.60 produce label 1.
6. Null reference states produce missing labels.
7. Unsupported label sources are rejected.
8. Non-synthetic data origins are rejected.

### Dataset Suitability

DS10 remains a candidate dataset.

Supervised training suitability is pending.

No existing dataset records are automatically
converted into supervised learning labels.

### Target Leakage Policy

Direct label information, reference states,
simulated predictions, scenario identities,
participant identities, split assignments,
future information and downstream explanation
outputs are prohibited model inputs.

The actual feature allowlist and generator-level
leakage assessment remain pending.

### Dataset Preservation

Existing DS01 through DS10 assets are not
intentionally modified by this implementation.

No persistent label dataset is generated.

### Implementation Verification

Status: COMPLETED - LOCAL VALIDATION PASSED

| Verification                    | Verified Result       |
| ------------------------------- | --------------------- |
| Target configuration            | PASSED                |
| Label boundary validation       | PASSED                |
| Invalid label source rejection  | PASSED                |
| Label provenance validation     | PASSED                |
| Missing label handling          | PASSED                |
| Unsupported source rejection    | PASSED                |
| Synthetic-only boundary         | PASSED                |
| Label consistency validation    | PASSED                |
| Deterministic generation        | PASSED                |
| Configuration preservation      | PASSED                |
| Runtime validation checks       | 10/10 passed          |
| Previous regression baseline    | 1053 passed           |
| Additional modeling tests       | 43 passed             |
| Modeling test duration          | 0.18 seconds          |
| Cumulative regression tests     | 1096 passed           |
| Regression failures             | 0                     |
| Regression duration             | 84.94 seconds         |
| Dataset quality audit           | PASS_WITH_LIMITATIONS |
| Dataset suitability             | Pending               |
| Actual dataset labels generated | 0                     |
| Model training performed        | False                 |
| Clinical assessment             | False                 |

All reference target validation checks and
43 additional automated tests passed.

The cumulative regression suite increased
from 1053 to 1096 passing tests.

The dataset quality audit retained its
previous PASS_WITH_LIMITATIONS status.

### Dataset Quality Audit Summary

| Audit Metric  | Result |
| ------------- | ------ |
| Total checks  | 16     |
| Passed        | 9      |
| Failed        | 0      |
| Warnings      | 1      |
| Not evaluated | 6      |

Synthetic scenario overlap remains a known
dataset limitation.

Model preprocessing leakage and target leakage
remain unevaluated at the dataset and model
pipeline levels.

Successful target rule validation does not
establish scientific label validity or
supervised training dataset suitability.

### Development Status

The reference target definition and synthetic
label generation rule are technically verified.

Actual dataset inspection, feature eligibility,
label source verification and supervised
training suitability remain pending.

The synthetic threshold of 0.60 remains an
experimental benchmark design parameter.

### Research Limitations

The synthetic threshold is an experimental
design choice.

Declared label provenance does not prove
independent source validity.

Synthetic benchmark labels must not be
represented as clinical ground truth.

Actual predictive validity, explanation
effectiveness and empirical generalization
remain unestablished.

### Next Implementation Step

Phase 2 Step 2 - Reference Model Feature
Inventory and Eligibility.

---

## Phase 2 Step 2 - Reference Model Feature Inventory

### Version Information

- Data dictionary version: 0.26.0
- Configuration version: reference-features-v1.0.0
- Feature schema ID: c4-reference-features
- Feature schema version: 1.0.0
- Target ID: REF-TARGET001
- Previous regression baseline: 1096

### Purpose

Defines the eligible numerical feature
representation for controlled independent
reference model experiments.

### Implementation Files

| Path                                            | Responsibility                             |
| ----------------------------------------------- | ------------------------------------------ |
| configs/modeling/reference_feature_config.json  | Feature definitions and eligibility policy |
| scripts/modeling/reference_features.py          | Inventory and feature vector validation    |
| scripts/modeling/validate_reference_features.py | Runtime validation                         |
| tests/modeling/test_reference_features.py       | Automated tests                            |
| docs/modeling/reference_feature_strategy.md     | Architecture and research methodology      |

### DS10 Inspection Findings

The DS10 generator uses predefined scenario
trajectories and random noise to generate
simulated scores.

Actual text, image and behavioral measurement
features are not available.

DS10 is not suitable as-is for the proposed
supervised reference model.

Its original simulation and integration
testing purposes remain unchanged.

### DS10 Field Classification

| Field                     | Classification        |
| ------------------------- | --------------------- |
| record_type               | metadata              |
| window_id                 | metadata              |
| participant_id            | metadata              |
| language                  | evaluation_group      |
| scenario_name             | prohibited            |
| split                     | partition_metadata    |
| sequence_index            | prohibited            |
| window_start              | temporal_metadata     |
| window_end                | temporal_metadata     |
| simulated_modality_mask   | availability_metadata |
| available_modality_count  | availability_metadata |
| availability_status       | availability_metadata |
| simulation_status         | simulation_metadata   |
| simulated_score           | prohibited            |
| previous_valid_window_id  | temporal_metadata     |
| score_change              | prohibited            |
| actual_evidence_available | provenance_metadata   |
| is_trained_model          | provenance_metadata   |
| data_origin               | provenance_metadata   |
| is_clinical_assessment    | provenance_metadata   |

DS10 model feature allowlist: empty.

DS10 supervised training eligibility: False.

### Proposed DS11 Dataset

| Property                | Value                               |
| ----------------------- | ----------------------------------- |
| Dataset ID              | DS11                                |
| Name                    | Synthetic Reference Model Benchmark |
| Status                  | Proposed                            |
| Data origin             | synthetic                           |
| Prediction target       | REF-TARGET001                       |
| Numerical feature count | 12                                  |
| Clinical assessment     | False                               |
| Dataset generated       | False                               |

### Feature Configuration Fields

| Field                  | Type    | Description                         |
| ---------------------- | ------- | ----------------------------------- |
| config_version         | string  | Configuration version               |
| feature_schema_id      | string  | Feature schema identifier           |
| feature_schema_version | string  | Feature schema version              |
| source_dataset         | string  | Proposed DS11 benchmark             |
| dataset_status         | string  | Proposed dataset status             |
| target_id              | string  | Reference target identifier         |
| data_origin            | string  | Synthetic origin                    |
| allow_unknown_features | boolean | False                               |
| allow_missing_features | boolean | True                                |
| allow_boolean_values   | boolean | False                               |
| missing_value          | null    | Missing measurement representation  |
| is_clinical_assessment | boolean | False                               |
| ds10_training_eligible | boolean | False                               |
| ds10_feature_allowlist | array   | Empty allowlist                     |
| ds10_field_inventory   | object  | Existing DS10 field classifications |
| features               | array   | Ordered feature definitions         |

### Feature Definition Fields

| Field    | Type   | Description                   |
| -------- | ------ | ----------------------------- |
| name     | string | Unique numerical feature name |
| modality | string | text, image or behavior       |
| minimum  | number | Inclusive lower bound         |
| maximum  | number | Inclusive upper bound         |
| unit     | string | Measurement unit              |

### Ordered Feature Inventory

| Index | Feature                        | Modality | Minimum | Maximum |
| ----- | ------------------------------ | -------- | ------- | ------- |
| 0     | text_sentiment_score           | text     | -1      | 1       |
| 1     | text_negative_affect_score     | text     | 0       | 1       |
| 2     | text_positive_affect_score     | text     | 0       | 1       |
| 3     | text_topic_variability         | text     | 0       | 1       |
| 4     | image_ocr_sentiment_score      | image    | -1      | 1       |
| 5     | image_visual_affect_score      | image    | 0       | 1       |
| 6     | image_content_variability      | image    | 0       | 1       |
| 7     | image_ocr_text_density         | image    | 0       | 1       |
| 8     | behavior_posting_frequency     | behavior | 0       | 100     |
| 9     | behavior_activity_variability  | behavior | 0       | 1       |
| 10    | behavior_interaction_frequency | behavior | 0       | 100     |
| 11    | behavior_posting_regularity    | behavior | 0       | 1       |

All features are proposed synthetic
benchmark measurements.

### Ordered Vector Fields

| Field                   | Type    | Description                            |
| ----------------------- | ------- | -------------------------------------- |
| feature_schema_id       | string  | Feature schema identifier              |
| feature_schema_version  | string  | Feature schema version                 |
| feature_names           | array   | Ordered feature names                  |
| values                  | array   | Numerical values or null               |
| availability_mask       | array   | Binary feature availability            |
| available_feature_count | integer | Available measurement count            |
| missing_feature_count   | integer | Missing measurement count              |
| available_modalities    | array   | Modalities containing available values |
| modality_feature_counts | object  | Available feature counts by modality   |
| input_status            | string  | available or insufficient_input        |

### DS10 Inspection Output Fields

| Field                        | Type    | Description                     |
| ---------------------------- | ------- | ------------------------------- |
| dataset_id                   | string  | DS10                            |
| record_count                 | integer | Inspected nonblank records      |
| expected_field_count         | integer | Expected field inventory size   |
| observed_field_count         | integer | Observed unique fields          |
| unexpected_fields            | array   | Unexpected record fields        |
| missing_fields               | array   | Missing required fields         |
| invalid_records              | integer | Records failing selected checks |
| inventory_matches            | boolean | Inventory verification result   |
| eligible_model_features      | array   | Empty allowlist                 |
| supervised_training_eligible | boolean | False                           |
| decision                     | string  | Suitability decision            |

### Missing Value Semantics

Null represents a missing measurement.

Zero represents an available measurement.

All configured feature keys are required.

Unknown keys are rejected.

All-missing vectors are marked as
insufficient_input.

### Target Leakage Policy

Only explicitly allowlisted feature values
may enter the ordered numerical vector.

Direct target fields, identifiers, simulated
scores, scenario identities and future
information are excluded.

Indirect target leakage and generator-level
dependencies remain subject to assessment.

### Dataset Preservation

The existing DS10 temporal window file
is inspected in read-only mode.

The runtime validator compares file
SHA256 digests before and after inspection.

DS11 generation is not performed.

### Implementation Verification

Status: COMPLETED - LOCAL VALIDATION PASSED

| Verification                    | Verified Result       |
| ------------------------------- | --------------------- |
| Feature configuration           | PASSED                |
| DS10 field inventory            | PASSED                |
| DS10 records inspected          | 3600                  |
| DS10 observed fields            | 20                    |
| DS10 eligible model features    | 0                     |
| DS10 training exclusion         | PASSED                |
| DS10 training suitability       | NOT_SUITABLE_AS_IS    |
| Feature allowlist               | PASSED                |
| Proposed feature count          | 12                    |
| Text features                   | 4                     |
| Image features                  | 4                     |
| Behavioral features             | 4                     |
| Complete feature vector         | PASSED                |
| Deterministic feature order     | PASSED                |
| Partial modality handling       | PASSED                |
| Complete feature unavailability | PASSED                |
| Prohibited feature rejection    | PASSED                |
| Numerical range validation      | PASSED                |
| Input preservation              | PASSED                |
| DS10 asset preservation         | PASSED                |
| Runtime validation checks       | 12/12 passed          |
| Previous regression baseline    | 1096                  |
| Additional modeling tests       | 55 passed             |
| Modeling test duration          | 0.43 seconds          |
| Cumulative regression tests     | 1151 passed           |
| Regression failures             | 0                     |
| Regression duration             | 80.28 seconds         |
| Dataset quality audit           | PASS_WITH_LIMITATIONS |
| DS11 generation                 | Not performed         |
| Model training                  | Not performed         |
| Generator-level leakage         | Not evaluated         |
| Clinical assessment             | False                 |

### Dataset Quality Audit Summary

| Audit Metric  | Result |
| ------------- | ------ |
| Total checks  | 16     |
| Passed        | 9      |
| Failed        | 0      |
| Warnings      | 1      |
| Not evaluated | 6      |

The dataset quality audit retained its
previous PASS_WITH_LIMITATIONS status.

Synthetic scenario overlap remains a known
dataset limitation.

Model preprocessing leakage, target leakage
and cross-split content leakage remain
unevaluated.

### Verified Dataset Suitability Decision

All 3600 DS10 temporal window records
were inspected.

The expected inventory of 20 fields
was successfully verified.

No eligible numerical measurement features
were identified for the proposed reference
model.

DS10 is therefore not suitable as-is for
the proposed supervised learning task.

The DS10 temporal window file remained
unchanged during runtime validation.

The original DS10 dataset remains available
for simulation and technical testing.

### Development Status

The reference feature configuration,
feature allowlist, numerical validation
and ordered vector construction are
technically verified.

DS11 remains a proposed synthetic
reference model benchmark.

The next implementation will establish
the dataset generation methodology,
reference label alignment and
generator-level suitability assessment.

### Research Limitations

The proposed numerical features are
experimental synthetic measurements.

Their relationship to actual mental health
outcomes has not been established.

Feature allowlist validation does not
establish complete leakage prevention.

Actual dataset generation, label suitability,
preprocessing and model evaluation remain
pending.

### Next Implementation Step

Phase 2 Step 3 - Dataset and Label Suitability
and Synthetic Reference Benchmark Generation.

---

## Phase 2 Step 3 - DS11 Synthetic Reference Benchmark

### Version Information

- Data dictionary version: 0.27.0
- Dataset ID: DS11
- Dataset version: 1.0.0
- Generator version: 1.0.0
- Configuration: reference-benchmark-v1.0.0
- Target ID: REF-TARGET001
- Feature schema ID: c4-reference-features
- Previous regression baseline: 1151

### Dataset Purpose

Provides a controlled synthetic numerical
benchmark for independent reference model
training and subsequent explainability research.

The dataset does not contain clinical
ground truth or actual social media measurements.

### Implementation Files

| File                                             | Responsibility                        |
| ------------------------------------------------ | ------------------------------------- |
| configs/modeling/reference_benchmark_config.json | Benchmark generation parameters       |
| scripts/modeling/generate_reference_benchmark.py | Deterministic dataset generation      |
| scripts/modeling/validate_reference_benchmark.py | Integrity and suitability assessment  |
| tests/modeling/test_reference_benchmark.py       | Automated validation tests            |
| docs/modeling/reference_benchmark_strategy.md    | Research methodology and architecture |

### Generated Dataset Files

Directory: data/synthetic/reference_benchmark

| File                     | Expected Records |
| ------------------------ | ---------------- |
| participants.jsonl       | 300              |
| feature_records.jsonl    | 3600             |
| label_records.jsonl      | 3600             |
| generation_manifest.json | One manifest     |

### Participant Record Fields

| Field                  | Type    | Description                             |
| ---------------------- | ------- | --------------------------------------- |
| participant_id         | string  | Unique synthetic participant identifier |
| language               | string  | en, si or ta evaluation metadata        |
| data_origin            | string  | synthetic                               |
| is_clinical_assessment | boolean | False                                   |

### Feature Record Fields

| Field                  | Type    | Description                               |
| ---------------------- | ------- | ----------------------------------------- |
| observation_id         | string  | Unique observation identifier             |
| participant_id         | string  | Participant reference                     |
| sequence_index         | integer | Zero-based temporal sequence              |
| window_start           | string  | UTC observation start                     |
| window_end             | string  | UTC observation end                       |
| feature_schema_id      | string  | Reference feature schema identifier       |
| feature_schema_version | string  | Feature schema version                    |
| feature_values         | object  | Twelve allowlisted numerical measurements |
| availability_mask      | array   | Ordered binary availability values        |
| available_modalities   | array   | Available modality names                  |
| input_status           | string  | available or insufficient_input           |
| data_origin            | string  | synthetic                                 |
| is_clinical_assessment | boolean | False                                     |

### Feature Value Representation

The feature_values object uses the
12-feature inventory established in
Phase 2 Step 2.

Missing values are represented by null.

Feature ranges and units remain unchanged.

### Label Record Fields

| Field                  | Type    | Description                         |
| ---------------------- | ------- | ----------------------------------- |
| target_schema_id       | string  | Reference target schema identifier  |
| target_schema_version  | string  | Target schema version               |
| target_id              | string  | REF-TARGET001                       |
| participant_id         | string  | Participant reference               |
| observation_id         | string  | Feature observation reference       |
| label_value            | integer | Binary synthetic label              |
| label_status           | string  | available                           |
| label_provenance       | object  | Synthetic label derivation metadata |
| data_origin            | string  | synthetic                           |
| is_clinical_assessment | boolean | False                               |

### Label Provenance Fields

| Field            | Type   | Description                         |
| ---------------- | ------ | ----------------------------------- |
| source_kind      | string | synthetic_reference_state           |
| source_record_id | string | Logical generated state identifier  |
| rule_version     | string | reference-target-v1.0.0             |
| reference_state  | number | Artificial latent state from 0 to 1 |

The source_record_id identifies a logical
generated state. It does not reference a
separate persisted source record.

The reference_state must never be included
in the numerical model input representation.

### Reference Label Rule

Reference state below 0.60: class 0.

Reference state at least 0.60: class 1.

The threshold is an experimental generation
rule and not a clinical threshold.

### Generation Manifest Fields

| Field                     | Type    | Description                    |
| ------------------------- | ------- | ------------------------------ |
| dataset_id                | string  | DS11                           |
| dataset_version           | string  | Dataset version                |
| dataset_status            | string  | generated                      |
| generator_version         | string  | Generator version              |
| config_digest             | string  | Benchmark configuration SHA256 |
| feature_config_digest     | string  | Feature configuration SHA256   |
| target_config_digest      | string  | Target configuration SHA256    |
| random_seed               | integer | Base generation seed           |
| record_counts             | object  | Record counts by filename      |
| file_digests              | object  | Dataset file SHA256 values     |
| data_origin               | string  | synthetic                      |
| is_clinical_assessment    | boolean | False                          |
| actual_evidence_available | boolean | False                          |
| participant_split_created | boolean | False                          |
| model_training_performed  | boolean | False                          |
| manifest_digest           | string  | Digest of manifest body        |

### Dataset Suitability Report

Reports are stored under reports/modeling.

- reference_benchmark_report.json
- reference_benchmark_report.md

### Suitability Summary Fields

| Field                        | Type    | Description                             |
| ---------------------------- | ------- | --------------------------------------- |
| participant_count            | integer | Synthetic participant count             |
| observation_count            | integer | Feature observation count               |
| label_count                  | integer | Reference label count                   |
| eligible_observation_count   | integer | Observations with available features    |
| excluded_all_missing_count   | integer | All-missing observations                |
| language_counts              | object  | Participant counts by language          |
| class_counts                 | object  | Label distribution                      |
| eligible_class_counts        | object  | Eligible observation label distribution |
| eligible_positive_rate       | number  | Positive class proportion               |
| input_status_counts          | object  | Observation availability distribution   |
| modality_availability_counts | object  | Available windows by modality           |
| feature_statistics           | object  | Per-feature numerical diagnostics       |
| shortcut_warnings            | array   | Selected artificial shortcut warnings   |

### Feature Statistics Fields

| Field                    | Type           | Description                          |
| ------------------------ | -------------- | ------------------------------------ |
| available_count          | integer        | Available measurement count          |
| missing_count            | integer        | Missing measurement count            |
| minimum                  | number         | Observed minimum                     |
| maximum                  | number         | Observed maximum                     |
| mean                     | number         | Observed arithmetic mean             |
| standard_deviation       | number         | Population standard deviation        |
| target_correlation       | number or null | Marginal Pearson correlation         |
| perfect_class_separation | boolean        | Single-feature separation diagnostic |

### Dataset Suitability Status

PASS_WITH_LIMITATIONS indicates successful
integrity checks and no warnings under
the configured shortcut diagnostics.

REQUIRES_REVIEW indicates that one or more
diagnostic warnings require investigation.

Neither status establishes clinical
validity or complete leakage prevention.

### Supervised Observation Eligibility

An observation is initially eligible when:

- Its reference label is available.
- Its feature record passes validation.
- At least one numerical feature is available.

Participant partitioning and final training
eligibility remain subject to subsequent
implementation steps.

### Implementation Verification

Status: COMPLETED_WITH_LIMITATIONS

| Verification                       | Result                |
| ---------------------------------- | --------------------- |
| Benchmark configuration            | Passed                |
| Generated participants             | 300                   |
| Generated feature records          | 3600                  |
| Generated label records            | 3600                  |
| Manifest integrity                 | Passed                |
| Record integrity                   | Passed                |
| Feature-label alignment            | Passed                |
| Deterministic regeneration         | Passed                |
| Direct feature allowlist           | Passed                |
| Existing asset preservation        | Passed                |
| Eligible observations              | 3502                  |
| Excluded all-missing observations  | 98                    |
| Eligible observation percentage    | 97.28%                |
| All-missing observation percentage | 2.72%                 |
| Feature shortcut warnings          | 0                     |
| Dataset suitability                | PASS_WITH_LIMITATIONS |
| Previous regression baseline       | 1151                  |
| Additional modeling tests          | 49 passed             |
| Cumulative regression tests        | 1200 passed           |
| Focused test execution time        | 32.24 seconds         |
| Regression execution time          | 117.66 seconds        |
| Participant split                  | Not created           |
| Model training                     | Not performed         |
| Clinical assessment                | False                 |

### Verified Class Distribution

| Class | Total Observations | Eligible Observations | Excluded Observations |
| ----- | ------------------ | --------------------- | --------------------- |
| 0     | 2144               | 2090                  | 54                    |
| 1     | 1456               | 1412                  | 44                    |
| Total | 3600               | 3502                  | 98                    |

Eligible positive class proportion:
0.40319817247287265 (40.32%).

Both target classes are represented.

The eligible class distribution is within
the configured diagnostic range.

### Verified Language Distribution

| Language     | Participants |
| ------------ | ------------ |
| English (en) | 100          |
| Sinhala (si) | 100          |
| Tamil (ta)   | 100          |
| Total        | 300          |

Language values represent synthetic evaluation
metadata rather than actual language processing.

### Verified Modality Availability

| Modality | Available Windows | Missing Windows | Availability |
| -------- | ----------------- | --------------- | ------------ |
| Text     | 3135              | 465             | 87.08%       |
| Image    | 2405              | 1195            | 66.81%       |
| Behavior | 3182              | 418             | 88.39%       |

Modality availability counts overlap because
one observation can contain multiple modalities.

### Verified Feature Diagnostics

| Feature                        | Target Correlation |
| ------------------------------ | ------------------ |
| text_sentiment_score           | -0.3653            |
| text_negative_affect_score     | 0.4250             |
| text_positive_affect_score     | -0.4047            |
| text_topic_variability         | 0.2114             |
| image_ocr_sentiment_score      | -0.2843            |
| image_visual_affect_score      | 0.3046             |
| image_content_variability      | 0.1577             |
| image_ocr_text_density         | 0.0064             |
| behavior_posting_frequency     | 0.2001             |
| behavior_activity_variability  | 0.4033             |
| behavior_interaction_frequency | -0.1584            |
| behavior_posting_regularity    | -0.4040            |

No warnings were reported under the configured
marginal shortcut diagnostics.

The near-zero marginal correlation of
image_ocr_text_density is consistent with
its deliberately zero latent-state coefficient.

These results describe artificial generation
relationships and not empirical clinical findings.

### Existing Output Protection

The generator rejected a subsequent generation
attempt because the DS11 output directory
already existed.

This behavior is intentional and prevents
silent dataset overwriting.

The existing DS11 dataset subsequently passed
manifest validation, record validation and
deterministic regeneration checks.

No dataset deletion or regeneration is required.

### Central Dataset Quality Audit

| Audit Metric   | Result                |
| -------------- | --------------------- |
| Total checks   | 16                    |
| Passed         | 9                     |
| Failed         | 0                     |
| Warnings       | 1                     |
| Not evaluated  | 6                     |
| Overall status | PASS_WITH_LIMITATIONS |

Existing dataset quality audit limitations
remain applicable.

### Development Status

Phase 2 Step 3 is technically complete.

DS11 is suitable for proceeding to controlled
participant-level partitioning experiments.

Final training eligibility remains subject
to partition and preprocessing validation.

Clinical validity, empirical generalization
and complete leakage prevention have not
been established.

### Research Limitations

All measurements and labels are synthetic.

Features and labels share an artificial
latent reference state.

The benchmark supports controlled
software and modeling experiments only.

Preprocessing leakage and cross-split
leakage remain unevaluated.

The absence of shortcut warnings does
not establish complete target leakage
prevention.

### Next Implementation Step

Phase 2 Step 4 - Participant-Level Dataset
Splitting and Cross-Split Leakage Assessment.

---

## Phase 2 Step 6 - Logistic Regression Reference Model

### Version Information

- Data dictionary version: 0.30.0
- Dataset: DS11
- Dataset version: 1.0.0
- Model: c4-reference-logistic
- Model version: 1.0.0
- Configuration: reference-logistic-v1.0.0
- Previous regression baseline: 1301

### Purpose

Defines the first independently trained
reference classification model for
Component 4 explainability research.

### Implementation Files

| File                                            | Responsibility                   |
| ----------------------------------------------- | -------------------------------- |
| configs/modeling/reference_logistic_config.json | Model configuration              |
| scripts/modeling/reference_logistic.py          | Training and prediction          |
| scripts/modeling/validate_reference_logistic.py | Model verification and reporting |
| tests/modeling/test_reference_logistic.py       | Automated tests                  |
| docs/modeling/reference_logistic_strategy.md    | Research methodology             |

### Generated Artifacts

Directory:
artifacts/modeling/reference_logistic

| File                  | Responsibility             |
| --------------------- | -------------------------- |
| model_parameters.json | Learned model parameters   |
| model_manifest.json   | Model and source integrity |

### Model Training Representation

| Property                 | Value               |
| ------------------------ | ------------------- |
| Algorithm                | Logistic regression |
| Feature count            | 12                  |
| Training observations    | 2453                |
| Training participants    | 210                 |
| Validation observations  | 522                 |
| Validation participants  | 45                  |
| Positive class           | 1                   |
| Classification threshold | 0.50                |
| Preprocessing profile    | logistic_regression |
| Score semantics          | probability         |
| Calibration status       | not_evaluated       |
| Prediction origin        | reference_model     |
| Data origin              | synthetic           |

### Model Parameter Fields

| Field                           | Type    | Description                    |
| ------------------------------- | ------- | ------------------------------ |
| model_id                        | string  | Reference model identifier     |
| model_version                   | string  | Model version                  |
| model_family                    | string  | linear                         |
| algorithm                       | string  | logistic_regression            |
| feature_schema_id               | string  | Feature schema identity        |
| feature_schema_version          | string  | Feature schema version         |
| feature_names                   | array   | Ordered numerical features     |
| feature_count                   | integer | 12                             |
| target_schema_id                | string  | Target schema identity         |
| target_schema_version           | string  | Target schema version          |
| target_id                       | string  | REF-TARGET001                  |
| classes                         | array   | Binary classes 0 and 1         |
| positive_class                  | integer | 1                              |
| coefficients                    | array   | 12 learned coefficients        |
| intercept                       | number  | Learned model intercept        |
| iterations                      | integer | Fitted solver iteration count  |
| hyperparameters                 | object  | Fixed training configuration   |
| classification_threshold        | number  | 0.50                           |
| training_partition              | string  | train                          |
| training_observation_count      | integer | 2453                           |
| training_participant_count      | integer | 210                            |
| training_matrix_digest          | string  | Training matrix SHA256         |
| preprocessing_id                | string  | Preprocessor identity          |
| preprocessing_version           | string  | Preprocessor version           |
| preprocessing_profile           | string  | logistic_regression            |
| preprocessing_parameters_digest | string  | Fitted preprocessing identity  |
| score_semantics                 | string  | probability                    |
| calibration_status              | string  | not_evaluated                  |
| prediction_origin               | string  | reference_model                |
| is_trained_model                | boolean | True after successful training |
| data_origin                     | string  | synthetic                      |
| is_clinical_assessment          | boolean | False                          |
| library_versions                | object  | Numerical library versions     |
| model_digest                    | string  | Model parameter body SHA256    |

### Model Manifest Fields

| Field                                | Type    | Description                    |
| ------------------------------------ | ------- | ------------------------------ |
| dataset_id                           | string  | DS11                           |
| dataset_version                      | string  | Benchmark version              |
| split_version                        | string  | Partition version              |
| model_id                             | string  | Model identity                 |
| model_version                        | string  | Model version                  |
| configuration_digest                 | string  | Model configuration SHA256     |
| source_digests                       | object  | Source file integrity metadata |
| model_digest                         | string  | Model parameter identity       |
| model_file_digest                    | string  | Parameter file SHA256          |
| preprocessing_parameters_digest      | string  | Preprocessing identity         |
| training_matrix_digest               | string  | Training matrix SHA256         |
| validation_matrix_digest             | string  | Validation matrix SHA256       |
| training_partition                   | string  | train                          |
| evaluation_partition                 | string  | validation                     |
| training_observation_count           | integer | 2453                           |
| validation_observation_count         | integer | 522                            |
| test_predictive_evaluation_performed | boolean | False                          |
| model_training_performed             | boolean | True after training            |
| data_origin                          | string  | synthetic                      |
| is_clinical_assessment               | boolean | False                          |
| manifest_digest                      | string  | Manifest body SHA256           |

### Evaluation Metric Fields

| Field                    | Type    | Description                    |
| ------------------------ | ------- | ------------------------------ |
| observation_count        | integer | Evaluated observations         |
| classification_threshold | number  | Binary prediction threshold    |
| accuracy                 | number  | Correct prediction proportion  |
| precision                | number  | Positive predictive precision  |
| recall                   | number  | Positive class sensitivity     |
| specificity              | number  | Negative class recall          |
| f1                       | number  | Precision-recall harmonic mean |
| roc_auc                  | number  | ROC ranking discrimination     |
| average_precision        | number  | Precision-recall summary       |
| brier_score              | number  | Mean squared probability error |
| log_loss                 | number  | Probability prediction loss    |
| confusion_matrix         | object  | TN, FP, FN and TP counts       |

### Coefficient Summary Fields

| Field                | Type   | Description                  |
| -------------------- | ------ | ---------------------------- |
| feature_name         | string | Canonical feature identifier |
| coefficient          | number | Learned model coefficient    |
| absolute_coefficient | number | Coefficient magnitude        |
| direction            | string | positive, negative or zero   |

Coefficients are global fitted model
parameters rather than individual
explanation attributions.

### Probability Output

The model reconstructs positive class
probability estimates from the fitted
coefficients and intercept.

The estimates are bounded between
zero and one.

Probability calibration remains
not evaluated.

### Validation Reports

Directory: reports/modeling

- reference_logistic_report.json
- reference_logistic_report.md

### Model API Compatibility

| Property                 | Value                      |
| ------------------------ | -------------------------- |
| Scikit-learn version     | 1.10.0                     |
| NumPy version            | 2.5.5                      |
| SciPy version            | 1.18.1                     |
| Solver                   | lbfgs                      |
| Regularization           | L2                         |
| Alpha                    | 1.0                        |
| L1 ratio                 | 0.0                        |
| Legacy penalty parameter | Removed                    |
| Legacy C parameter       | Removed from configuration |
| Dependency downgrade     | Not required               |

### Regularization Parameter Fields

| Field         | Type    | Description                      |
| ------------- | ------- | -------------------------------- |
| alpha         | number  | Regularization strength          |
| l1_ratio      | number  | L1 and L2 mixing parameter       |
| solver        | string  | Numerical optimization algorithm |
| max_iter      | integer | Maximum solver iterations        |
| tol           | number  | Convergence tolerance            |
| random_state  | integer | Configured random seed           |
| class_weight  | null    | No class reweighting             |
| fit_intercept | boolean | Include model intercept          |

### Compatibility Correction

The initial model training attempt
failed because the installed library
did not accept the legacy penalty
constructor parameter.

The installed scikit-learn API
documentation was inspected.

The original C value of 1.0 was
mapped to alpha equal to 1.0.

An l1_ratio value of 0.0 preserves
the intended L2 regularization.

A minimal synthetic numerical fitting
experiment completed successfully.

The dependency integrity check
reported no broken requirements.

The configuration and strict
configuration validator were updated.

Additional API compatibility tests
were introduced.

Full DS11 model training and
regression verification remain pending.

No benchmark regeneration or
preprocessing regeneration is required.

### Research Limitations

The reference model operates exclusively
on the synthetic DS11 benchmark.

The model is not clinically validated
and must not be used to assess real
individuals.

Coefficient associations do not
establish causality.

Complete target leakage prevention
and empirical generalization remain
unestablished.

### Next Implementation Step

Phase 2 Step 7 - Random Forest
Reference Model Training.

## Phase 2 Step 8 - XGBoost Reference Model

### Model Registry

| Field                 | Value                |
| --------------------- | -------------------- |
| Implementation ID     | C4-P2-S08            |
| Model ID              | c4-reference-xgboost |
| Model version         | 1.0.0                |
| Model family          | tree                 |
| Algorithm             | xgboost              |
| Dataset               | DS11                 |
| Target                | REF-TARGET001        |
| Feature count         | 12                   |
| Preprocessing profile | random_forest        |
| Training partition    | train                |
| Evaluation partition  | validation           |
| Data origin           | synthetic            |
| Clinical assessment   | False                |

### XGBoost Configuration Fields

| Field            | Type    | Description                          |
| ---------------- | ------- | ------------------------------------ |
| objective        | String  | Binary logistic objective            |
| n_estimators     | Integer | Number of boosting rounds            |
| learning_rate    | Number  | Boosting contribution shrinkage      |
| max_depth        | Integer | Maximum tree depth                   |
| min_child_weight | Number  | Minimum child Hessian weight         |
| subsample        | Number  | Training row sampling ratio          |
| colsample_bytree | Number  | Feature sampling ratio per tree      |
| gamma            | Number  | Minimum loss reduction for splitting |
| reg_alpha        | Number  | L1 regularization coefficient        |
| reg_lambda       | Number  | L2 regularization coefficient        |
| tree_method      | String  | Tree construction algorithm          |
| eval_metric      | String  | Configured evaluation metric         |
| random_state     | Integer | Random seed                          |
| n_jobs           | Integer | CPU execution configuration          |

### Planned Model Artifacts

| Artifact                      | Format   | Purpose                            |
| ----------------------------- | -------- | ---------------------------------- |
| model.ubj                     | UBJSON   | Native XGBoost model               |
| model_metadata.json           | JSON     | Model configuration and provenance |
| model_manifest.json           | JSON     | Artifact integrity manifest        |
| reference_xgboost_report.json | JSON     | Structured evaluation              |
| reference_xgboost_report.md   | Markdown | Human-readable evaluation          |

### Prediction Semantics

Raw prediction margins are transformed
into positive-class probabilities
using the logistic function.

Probability calibration remains
not evaluated.

### Explainability Boundary

Gain importance is a global model
statistic and must not be represented
as an individual SHAP attribution.

Future SHAP explanations must record
their model output space.

### Verification Status

Status: IMPLEMENTATION_IN_PROGRESS

- Configuration: Prepared
- Compatibility verification: Pending
- Native model serialization: Pending
- DS11 training: Pending
- Model evaluation: Pending
- Regression verification: Pending
- Test predictive evaluation: Not performed
- Actual SHAP generation: Not performed
- Clinical assessment: False

### Artifact Integrity Incident

Random Forest report generation failed
because the existing model artifacts
contained zero bytes.

Affected artifacts:

- model.joblib
- model_metadata.json
- model_manifest.json

The validator raised a JSONDecodeError
while reading the empty model metadata.

Modeling configuration files and
preprocessing JSON artifacts passed
JSON readability verification.

File existence alone was insufficient
to establish artifact validity.

### Recovery Procedure

1. Preserve invalid artifacts in a
   separate backup location.
2. Regenerate the Random Forest model
   using the existing training pipeline.
3. Verify artifact existence and size.
4. Verify JSON readability.
5. Execute full model validation.
6. Generate evaluation reports.
7. Revalidate dependent implementations.

### Artifact Recovery Verification

Recovery date: 2026-12-26

The invalid zero-byte Random Forest artifacts
were preserved in a backup location outside
the project repository.

The Random Forest model was regenerated using
the existing DS11 dataset, participant split,
preprocessing pipeline and model configuration.

| Artifact                            | Recovered size (bytes) |
| ----------------------------------- | ---------------------: |
| model.joblib                        |                 947268 |
| model_metadata.json                 |                   6458 |
| model_manifest.json                 |                   2722 |
| reference_random_forest_report.json |                   4664 |
| reference_random_forest_report.md   |                   3055 |

### Recovery Validation

| Verification                  | Status |
| ----------------------------- | ------ |
| Invalid artifact preservation | PASS   |
| Model regeneration            | PASS   |
| Artifact preflight            | PASS   |
| JSON readability              | PASS   |
| Manifest integrity            | PASS   |
| Model reconstruction          | PASS   |
| Source preservation           | PASS   |
| Artifact preservation         | PASS   |
| Validation isolation          | PASS   |
| Probability equivalence       | PASS   |
| Report generation             | PASS   |
| XGBoost revalidation          | PASS   |

### Random Forest Evaluation Results

| Metric            | Training | Validation |
| ----------------- | -------: | ---------: |
| Accuracy          | 0.902568 |   0.785441 |
| Precision         | 0.899073 |   0.703297 |
| Recall            | 0.860947 |   0.688172 |
| Specificity       | 0.931897 |   0.839286 |
| F1-score          | 0.879597 |   0.695652 |
| ROC-AUC           | 0.967233 |   0.856471 |
| Average precision | 0.956677 |   0.755708 |
| Brier score       | 0.089544 |   0.148353 |
| Log loss          | 0.313194 |   0.452775 |

### Model Structure Statistics

| Field                   | Value |
| ----------------------- | ----: |
| Training observations   |  2453 |
| Validation observations |   522 |
| Numerical features      |    12 |
| Decision trees          |   200 |
| Minimum tree depth      |     8 |
| Maximum tree depth      |     8 |
| Mean tree depth         |   8.0 |
| Total tree nodes        | 37738 |

### Validation Confusion Matrix

| Field           | Count |
| --------------- | ----: |
| True negatives  |   282 |
| False positives |    54 |
| False negatives |    58 |
| True positives  |   128 |

### Derived Modality Impurity Importance

| Modality | Aggregated importance |
| -------- | --------------------: |
| Text     |              0.462446 |
| Behavior |              0.386265 |
| Image    |              0.151287 |

These values were calculated from rounded
feature importance values in the generated
Random Forest report.

They are descriptive global statistics,
not local SHAP attributions or causal effects.

### Reproducibility Results

- Training reconstruction difference: 0.0
- Validation reconstruction difference: 0.0
- Training tree-average difference: 0.0
- Validation tree-average difference: 0.0
- Validation labels modified: 522
- Validation feature cells modified: 6264
- Training matrix unchanged: True
- Model structure unchanged: True

### Development Status

Artifact recovery: RESOLVED

Model evaluation: PASS_WITH_LIMITATIONS

XGBoost revalidation: PASS_WITH_LIMITATIONS

### Final Regression Verification

Verification date: 2026-12-26

| Verification                   | Result                |
| ------------------------------ | --------------------- |
| Artifact recovery              | RESOLVED              |
| Model training                 | PASS                  |
| Model evaluation               | PASS_WITH_LIMITATIONS |
| Targeted automated tests       | 76 passed             |
| Targeted test failures         | 0                     |
| Targeted execution duration    | 159.25 seconds        |
| Cumulative tests after Step 7  | 1446                  |
| XGBoost dependent revalidation | PASS                  |

### Development Status

COMPLETED_WITH_LIMITATIONS

The Random Forest reference model has
been successfully generated, persisted,
reconstructed and evaluated.

The zero-byte artifact incident has
been resolved through controlled
regeneration and integrity verification.

The original cause of empty artifact
creation remains unconfirmed.

### Outstanding Research Limitations

- Permutation importance is not verified.
- Actual SHAP generation is pending.
- Actual LIME generation is pending.
- Probability calibration is not evaluated.
- Complete target leakage prevention
  has not been established.
- Empirical generalization is not evaluated.
- Clinical assessment is false.

Permutation importance evaluation:
Not verified in the current report.

Original cause of empty artifact creation:
Unconfirmed.

Test predictive evaluation: Not performed

Clinical assessment: False

## Phase 2 Step 9 - MLP Neural Reference Model

### Implementation Metadata

| Field                 | Value                 |
| --------------------- | --------------------- |
| Model ID              | c4-reference-mlp      |
| Model version         | 1.0.0                 |
| Configuration version | reference-mlp-v1.0.0  |
| Model family          | Neural network        |
| Algorithm             | MLPClassifier         |
| Source dataset        | DS11                  |
| Target ID             | REF-TARGET001         |
| Feature schema        | c4-reference-features |
| Preprocessing profile | logistic_regression   |
| Prediction origin     | reference_model       |
| Data origin           | synthetic             |
| Clinical assessment   | False                 |

### Network Architecture

| Field                         | Value    |
| ----------------------------- | -------- |
| Input features                | 12       |
| First hidden layer            | 32 units |
| Second hidden layer           | 16 units |
| Output layer                  | 1 unit   |
| Hidden activation             | ReLU     |
| Output activation             | Sigmoid  |
| Expected trainable parameters | 961      |

### Experimental Hyperparameters

| Field                    | Value |
| ------------------------ | ----- |
| Optimizer                | Adam  |
| L2 regularization        | 0.01  |
| Learning rate            | 0.001 |
| Batch size               | 64    |
| Maximum iterations       | 300   |
| Random seed              | 42    |
| Early stopping           | False |
| Classification threshold | 0.5   |

### Dataset Partition Policy

| Partition  | Eligible observations | Usage                 |
| ---------- | --------------------: | --------------------- |
| Train      |                  2453 | Model fitting         |
| Validation |                   522 | Predictive evaluation |
| Test       |                   527 | Reserved              |

### Proposed Model Parameter Fields

| Field                | Type         | Description                         |
| -------------------- | ------------ | ----------------------------------- |
| feature_names        | Array        | Ordered input feature names         |
| layer_sizes          | Array        | Neural network dimensions           |
| weights              | Nested array | Trained connection weights          |
| biases               | Nested array | Trained layer biases                |
| parameter_count      | Integer      | Total trainable parameters          |
| activation           | String       | Hidden-layer activation             |
| output_activation    | String       | Output activation                   |
| training_iterations  | Integer      | Completed training iterations       |
| final_loss           | Number       | Final training loss                 |
| loss_curve           | Array        | Recorded training loss history      |
| convergence_status   | String       | Training convergence status         |
| preprocessing_digest | String       | Preprocessing parameter reference   |
| model_digest         | String       | Model parameter integrity reference |

The parameter fields are proposed and
subject to final implementation verification.

### Development Status

IMPLEMENTATION_IN_PROGRESS

- Configuration: Proposed
- Runtime compatibility: Pending
- DS11 model training: Pending
- Model evaluation: Pending
- Automated verification: Pending

### Research Boundaries

The MLP is a synthetic numerical neural
reference model.

Actual multimodal representation learning
has not been performed.

Actual SHAP and LIME generation:
Not performed.

Clinical assessment: False

## MLP Neural Network Reference Model

### Model artifacts

| Artifact                  | Description                                                   |
| ------------------------- | ------------------------------------------------------------- |
| model.joblib              | Locally serialized fitted MLP classifier                      |
| model_metadata.json       | Architecture, parameters, training diagnostics and provenance |
| model_manifest.json       | Source, artifact and configuration integrity information      |
| reference_mlp_report.json | Structured technical and development evaluation results       |
| reference_mlp_report.md   | Human-readable model validation report                        |

### MLP-specific metadata fields

| Field                     | Type             | Description                                 |
| ------------------------- | ---------------- | ------------------------------------------- |
| layer_sizes               | array of integer | Network dimensions [12, 32, 16, 1]          |
| hidden_activation         | string           | ReLU hidden layer activation                |
| output_activation         | string           | Logistic sigmoid output activation          |
| trainable_parameter_count | integer          | Total model parameters; fixed at 961        |
| network_parameters        | object           | Trained weight matrices and bias vectors    |
| network_parameters_digest | string           | Stable digest of trained network parameters |
| training_iterations       | integer          | Completed training iterations               |
| final_training_loss       | number           | Final optimizer training objective          |
| training_loss_curve       | array of number  | Training objective history                  |
| training_stop_status      | string           | Recorded training termination category      |
| convergence_warnings      | array of string  | Captured convergence warnings               |
| training_thread_limit     | integer          | Numerical thread limit used during fitting  |

### Network parameter structure

| Field      | Dimensions | Description                   |
| ---------- | ---------- | ----------------------------- |
| weights[0] | 12 × 32    | Input to first hidden layer   |
| weights[1] | 32 × 16    | First to second hidden layer  |
| weights[2] | 16 × 1     | Second hidden layer to output |
| biases[0]  | 32         | First hidden layer biases     |
| biases[1]  | 16         | Second hidden layer biases    |
| biases[2]  | 1          | Output layer bias             |

### Training stop status values

| Value                   | Meaning                                                                                    |
| ----------------------- | ------------------------------------------------------------------------------------------ |
| STOPPED_BEFORE_LIMIT    | Training ended before the configured iteration limit without captured convergence warnings |
| ITERATION_LIMIT_REACHED | Training reached the configured maximum iteration count                                    |
| CONVERGENCE_WARNING     | A convergence warning was captured before the iteration limit                              |

### MLP validation fields

| Field                   | Type   | Description                                            |
| ----------------------- | ------ | ------------------------------------------------------ |
| model_reconstruction    | object | Parameter and training-loss reconstruction results     |
| probability_equivalence | object | Independent and reconstructed probability comparison   |
| validation_isolation    | object | Validation perturbation and training isolation results |
| network_architecture    | object | Summary of network dimensions and activations          |
| training_diagnostics    | object | Iterations, loss history and warnings                  |
| verification_boundaries | object | Explicit restrictions on interpretation and evaluation |

### Interpretation restrictions

Network parameters and training losses are model
diagnostics, not clinical measurements.

The model produces probabilities for the synthetic
reference target REF-TARGET001.

Probability calibration, real-world generalization
and clinical assessment have not been established.

Test predictive evaluation and actual explanation
generation are excluded from this implementation
step.

## Comparative Reference Model Evaluation

### Comparison assets

| Asset                            | Description                                 |
| -------------------------------- | ------------------------------------------- |
| reference_comparison_config.json | Versioned comparative evaluation protocol   |
| reference_comparison_report.json | Structured comparative experimental results |
| reference_comparison_report.md   | Human-readable comparative research report  |

### Comparative performance fields

| Field                       | Type    | Description                            |
| --------------------------- | ------- | -------------------------------------- |
| model_results               | object  | Per-model development performance      |
| generalization_gaps         | object  | Training-validation metric differences |
| previous_report_equivalence | string  | Recomputed metric consistency status   |
| candidate_model_count       | integer | Number of compared reference models    |

### Participant bootstrap fields

| Field                  | Type    | Description                                           |
| ---------------------- | ------- | ----------------------------------------------------- |
| unit                   | string  | Participant resampling unit                           |
| participant_count      | integer | Number of unique validation participants              |
| requested_repetitions  | integer | Configured bootstrap repetition count                 |
| valid_repetitions      | integer | Successfully evaluated bootstrap samples              |
| skipped_repetitions    | integer | Degenerate bootstrap samples excluded                 |
| confidence_level       | number  | Nominal bootstrap confidence level                    |
| point_estimate         | number  | ROC-AUC calculated on the original validation dataset |
| lower                  | number  | Lower percentile interval boundary                    |
| upper                  | number  | Upper percentile interval boundary                    |
| paired_auc_differences | array   | Pairwise model comparison results                     |
| interval_contains_zero | boolean | Whether a paired interval includes zero               |

### Permutation importance fields

| Field                 | Type            | Description                               |
| --------------------- | --------------- | ----------------------------------------- |
| feature_name          | string          | Canonical reference feature identifier    |
| mean_auc_drop         | number          | Mean decrease in validation ROC-AUC       |
| std_auc_drop          | number          | Dispersion across permutation repetitions |
| repeated_auc_drops    | array of number | Individual permutation experiment results |
| feature_space         | string          | Preprocessed feature representation       |
| is_local_attribution  | boolean         | False for global permutation importance   |
| is_causal_explanation | boolean         | False for this perturbation method        |

### Model selection fields

| Field                               | Type            | Description                          |
| ----------------------------------- | --------------- | ------------------------------------ |
| selection_status                    | string          | PROVISIONAL                          |
| selection_partition                 | string          | Validation partition                 |
| primary_metric                      | string          | ROC-AUC                              |
| secondary_metric                    | string          | Brier score                          |
| ranking                             | array of string | Deterministic candidate model order  |
| selected_model_id                   | string          | Highest-ranked provisional candidate |
| statistical_superiority_established | boolean         | False                                |
| test_evaluation_performed           | boolean         | False                                |

### Interpretation boundaries

All comparative results refer to the DS11 synthetic
reference benchmark.

Confidence intervals describe conditional empirical
uncertainty and do not establish clinical validity.

Permutation importance does not represent clinical
causality or individual prediction attribution.

## Reference Model Artifact Registry

### Registry assets

| Asset                          | Description                                |
| ------------------------------ | ------------------------------------------ |
| registry.json                  | Versioned model registry index             |
| reference_registry_config.json | Registry publication configuration         |
| reference_registry_report.json | Structured registry validation results     |
| reference_registry_report.md   | Human-readable registry validation results |

### Registry identity fields

| Field                   | Type   | Description                               |
| ----------------------- | ------ | ----------------------------------------- |
| registry_schema_version | string | Registry interface and schema version     |
| release_version         | string | Published registry release version        |
| registry_digest         | string | Canonical JSON SHA-256 registry identity  |
| integrity_algorithm     | string | SHA-256 file integrity algorithm          |
| publication_policy      | string | staged_no_overwrite                       |
| runtime_versions        | object | Publication Python and package versions   |
| selection               | object | Provisional comparative model selection   |
| models                  | object | Registered model entries                  |
| files                   | object | Release-relative file integrity inventory |

### Model entry fields

| Field                    | Type   | Description                          |
| ------------------------ | ------ | ------------------------------------ |
| model_id                 | string | Canonical reference model identifier |
| model_version            | string | Registered trained model version     |
| format                   | string | json_parameters, joblib or ubjson    |
| preprocessing_profile    | string | Model-specific preprocessing profile |
| model_digest             | string | Original trained model identity      |
| manifest_digest          | string | Original artifact manifest identity  |
| validation_report_digest | string | Original validation report identity  |
| paths                    | object | Release-relative artifact locations  |

### File inventory fields

| Field      | Type    | Description                           |
| ---------- | ------- | ------------------------------------- |
| sha256     | string  | SHA-256 digest of file contents       |
| size_bytes | integer | Nonzero artifact file length in bytes |

### Registry validation fields

| Field                     | Type    | Description                                         |
| ------------------------- | ------- | --------------------------------------------------- |
| registered_model_count    | integer | Number of registered reference models               |
| registered_file_count     | integer | Number of registered payload files                  |
| registered_file_bytes     | integer | Total registered payload file size                  |
| registry_integrity        | string  | Registry index integrity status                     |
| artifact_integrity        | string  | Registered file verification status                 |
| provenance_linkage        | string  | Model and preprocessing linkage status              |
| runtime_compatibility     | string  | Runtime version verification status                 |
| explicit_model_resolution | string  | Model and version resolution status                 |
| offline_resolution        | string  | Registry resolution without training dataset access |
| registry_preservation     | string  | Registry preservation during validation             |

### Interpretation boundaries

Registry publication does not create a new trained model.

Registry resolution does not execute predictions.

Registry integrity does not establish external artifact
authenticity or clinical validity.

Automatic model fallback remains disabled.

## Reference Inference Result

The reference inference result is an internal runtime
record. It is not an additional training dataset and
does not define a clinical outcome.

| Field                  | Type              | Description                                                     |
| ---------------------- | ----------------- | --------------------------------------------------------------- |
| model_id               | string            | Explicitly resolved reference model identifier                  |
| model_version          | string            | Registered model version                                        |
| registry_digest        | string            | SHA-256 identity of the verified registry release               |
| model_digest           | string            | Registered model metadata identity digest                       |
| preprocessing_profile  | string            | Frozen preprocessing transformation profile                     |
| preprocessing_version  | string            | Registered preprocessing version                                |
| target_schema_id       | string            | Reference target schema identifier                              |
| target_schema_version  | string            | Reference target schema version                                 |
| target_id              | string            | Synthetic supervised learning target identifier                 |
| target_name            | string            | Synthetic elevated-state target name                            |
| prediction_status      | string            | generated or insufficient_input                                 |
| probability            | number or null    | Model-estimated probability for synthetic class 1               |
| feature_names          | array of strings  | Ordered reference model feature names                           |
| availability_mask      | array of integers | Original feature availability before imputation                 |
| imputed_feature_names  | array of strings  | Features replaced with stored training medians during inference |
| score_semantics        | string            | probability                                                     |
| calibration_status     | string            | not_evaluated                                                   |
| prediction_origin      | string            | reference_model                                                 |
| data_origin            | string            | synthetic                                                       |
| trained_model_executed | boolean           | Whether numerical model execution occurred for this result      |
| is_clinical_assessment | boolean           | Always false                                                    |

### Reference inference constraints

- Feature schema: c4-reference-features.
- Feature schema version: 1.0.0.
- Required feature records: 12.
- Missing feature values must be null.
- Available feature values must satisfy their registered
  numeric ranges and units.
- Imputation does not change the original availability mask.
- All-missing input must not generate a probability.
- Reference inference results are not canonical prediction
  records until processed through the provider interface.
- No new model training or preprocessing fitting is
  performed during inference.

## Reference Prediction Provider Integration

Canonical reference predictions reuse prediction-v1.0.0
and model-capability-v1.0.0.

The provider introduces no new mandatory fields to these
existing canonical contracts.

### Reference prediction field interpretation

| Field                              | Expected value or interpretation |
| ---------------------------------- | -------------------------------- |
| prediction_origin                  | reference_model                  |
| execution_mode                     | standalone                       |
| feature_schema_id                  | c4-reference-features            |
| feature_schema_version             | 1.0.0                            |
| target_schema_id                   | c4-reference-targets             |
| target_schema_version              | 1.0.0                            |
| target_id                          | REF-TARGET001                    |
| target_name                        | synthetic_elevated_state         |
| score_semantics                    | probability                      |
| calibration_status                 | not_evaluated                    |
| uncertainty.status                 | not_estimated                    |
| model_information.source_component | C4                               |
| model_information.is_trained_model | true                             |
| preprocessing_version              | 1.0.0                            |
| data_origin                        | synthetic                        |
| is_clinical_assessment             | false                            |

### Provider identifiers

| Identifier                          | Meaning                                        |
| ----------------------------------- | ---------------------------------------------- |
| c4-reference-logistic-provider      | Logistic Regression reference prediction route |
| c4-reference-random-forest-provider | Random Forest reference prediction route       |
| c4-reference-xgboost-provider       | XGBoost reference prediction route             |
| c4-reference-mlp-provider           | MLP reference prediction route                 |

### Internal execution accounting

| Field                         | Type    | Description                              |
| ----------------------------- | ------- | ---------------------------------------- |
| execution_count               | integer | Successfully processed provider requests |
| trained_model_execution_count | integer | Successful numerical model executions    |

Internal execution counters are not additional canonical
schema fields and must not be inserted into prediction
records.

### Additional constraints

- All-missing inputs return insufficient_input.
- An insufficient-input result contains a null probability.
- The original feature availability mask is preserved.
- Model identity remains present for unavailable predictions.
- Gateway completion does not necessarily imply numerical
  model execution.
- Explanation capability verification remains
  not_runtime_verified.
- Reference prediction timestamps represent logical
  benchmark chronology rather than measured latency.

## Phase 2 Closure Evidence Record

The closure evidence record is a research validation
artifact rather than a training dataset.

| Field                 | Type            | Description                                             |
| --------------------- | --------------- | ------------------------------------------------------- |
| run_id                | string          | Unique identifier of the closure validation run         |
| closure_version       | string          | Closure validation interface version                    |
| registry_digest       | string          | Verified reference model registry identity              |
| source_file_count     | integer         | Number of fingerprinted source files                    |
| source_digest         | string          | Combined source snapshot SHA-256 digest                 |
| regression            | object          | Automated test inventory and execution outcomes         |
| dataset_audit         | object          | Dataset quality checks and evaluation outcomes          |
| reference_evidence    | object          | Numerical and canonical inference consistency results   |
| selected_model_id     | string          | Provisionally selected reference model                  |
| selection_status      | string          | PROVISIONAL                                             |
| registry_preservation | boolean         | Whether registered artifacts remained unchanged         |
| source_preservation   | boolean         | Whether fingerprinted source files remained unchanged   |
| evidence_files        | object          | Evidence filenames and SHA-256 checksums                |
| phase2_closed         | boolean         | Whether all closure acceptance criteria were satisfied  |
| overall_status        | string          | PASS_WITH_LIMITATIONS or FAIL                           |
| failure_reason        | optional string | Reason that successful closure could not be established |

### Closure record constraints

- Closure reports must not be used as model training data.
- Closure validation does not establish clinical readiness.
- Unassessed dataset quality checks remain explicitly
  recorded.
- Successful closure does not establish explanation
  correctness.
- The published reference model registry and its
  preprocessing parameters remain unchanged.

## Reference Explainability Experimental Protocol

The reference explainability protocol defines the
experimental conditions used to investigate synthetic
reference model behavior.

| Field                           | Type              | Description                                                 |
| ------------------------------- | ----------------- | ----------------------------------------------------------- |
| protocol_version                | string            | Versioned explanation experimental configuration            |
| protocol_digest                 | string            | SHA-256 identity of the protocol configuration              |
| protocol_status                 | string            | Proposed or subsequently verified protocol state            |
| registry_release                | string            | Associated reference model registry release                 |
| registry_digest                 | string            | Verified model registry identity                            |
| background_sampling.partition   | string            | Training partition used for reference background            |
| background_sampling.sample_size | integer           | Planned background observation count                        |
| evaluation_sampling.partition   | string            | Validation partition used for explanation evaluation        |
| evaluation_sampling.sample_size | integer           | Planned evaluation observation count                        |
| model_specific_methods          | object            | Proposed explanation method for each registered model       |
| comparative_methods             | object            | Proposed model-agnostic comparative methods                 |
| method_id                       | string            | Experimental explanation algorithm identifier               |
| output_space                    | string            | Model output domain explained by an attribution method      |
| baseline                        | string            | Reference value or background definition                    |
| additivity_atol                 | number            | Absolute reconstruction tolerance for additive explanations |
| completeness_atol               | number            | Absolute completeness tolerance for gradient attribution    |
| perturbation_samples            | integer           | Planned local surrogate sampling budget                     |
| coalition_sample_budget         | integer           | Planned model-agnostic SHAP sampling budget                 |
| stability.seeds                 | array of integers | Seeds used for repeated stochastic explanation experiments  |
| stability.top_k                 | integer           | Feature ranking comparison size                             |

### Explanation output spaces

| Output space | Interpretation                             |
| ------------ | ------------------------------------------ |
| log_odds     | Logarithm of positive-class odds           |
| raw_margin   | Native untransformed model output          |
| probability  | Model-estimated positive-class probability |

Attribution magnitudes from incompatible output spaces
must not be directly combined.

### Background and evaluation data constraints

- Background selection must use training observations.
- Explanation evaluation uses validation observations.
- The held-out predictive test partition is excluded.
- Participant isolation must be preserved.
- Target labels must not control observation selection.
- Frozen reference preprocessing must be reused.
- Imputed features remain distinguishable from available
  source features.
- All-missing inputs are not eligible for explanation.

## Reference Explanation Sample Artifact

### Artifact location

artifacts/explainability/reference_explanation_samples/v1.0.0/samples.json

### Artifact purpose

Provides deterministic participant-disjoint background and
evaluation collections derived from the existing synthetic
DS11 reference benchmark.

This artifact is a derived research asset, not a new
independent dataset.

### Artifact-level fields

| Field                           | Type           | Description                             |
| ------------------------------- | -------------- | --------------------------------------- |
| interface_version               | string         | Explanation sample interface version    |
| dataset_id                      | string         | DS11 reference benchmark identifier     |
| dataset_version                 | string         | Source dataset version                  |
| split_version                   | string         | Participant split version               |
| execution_mode                  | string         | Standalone execution mode               |
| data_origin                     | string         | Synthetic data provenance               |
| feature_schema_id               | string         | Reference numerical feature schema      |
| feature_schema_version          | string         | Feature schema version                  |
| feature_names                   | array[string]  | Ordered reference feature names         |
| registry_release                | string         | Frozen reference registry release       |
| registry_digest                 | string         | Registry integrity digest               |
| protocol_file_digest            | string         | SHA-256 of explanation protocol file    |
| preprocessing_parameters_digest | string         | Frozen preprocessing parameter identity |
| split_manifest_digest           | string         | Verified split manifest identity        |
| source_file_digests             | object         | Source file SHA-256 digests             |
| selection_algorithm             | string         | Deterministic sampling algorithm        |
| selection_seed                  | integer        | Primary sampling seed                   |
| background_partition            | string         | Training partition                      |
| evaluation_partition            | string         | Validation partition                    |
| background                      | array[object]  | 64 training reference observations      |
| evaluation                      | array[object]  | 32 explanation evaluation observations  |
| stability_observation_ids       | array[string]  | 8 fixed evaluation observation IDs      |
| stability_seeds                 | array[integer] | Prespecified experiment seeds           |
| research_boundaries             | object         | Research scope and limitations          |
| sample_digest                   | string         | Canonical artifact integrity digest     |

### Observation-level fields

| Field                 | Type                  | Description                                |
| --------------------- | --------------------- | ------------------------------------------ |
| observation_id        | string                | Source synthetic observation identifier    |
| participant_id        | string                | Source synthetic participant identifier    |
| partition             | string                | Assigned development partition             |
| raw_values            | array[number or null] | Original values in reference feature order |
| availability_mask     | array[integer]        | 1 for available, 0 for originally missing  |
| imputed_feature_names | array[string]         | Features requiring median imputation       |
| transformed_values    | object                | Model-compatible numerical representations |

### Transformed representations

| Profile             | Dimensions | Transformation                            |
| ------------------- | ---------- | ----------------------------------------- |
| logistic_regression | 12         | Median imputation and standardization     |
| random_forest       | 12         | Median imputation without standardization |

### Data access and research restrictions

- Only selected training and validation feature records
  become explanation inputs.
- Source-byte integrity verification accesses the shared
  DS11 feature file.
- Physical test-file isolation is not established.
- Target label values are not loaded.
- No test predictive evaluation is performed.
- No preprocessing parameters are refitted.
- No predictive models are retrained.
- No explanation algorithms are executed during preparation.
- No clinical assessment is performed.

## Reference Explanation Model Numerical Interface

### Interface identity

reference-explanation-model-v1.0.0

The interface provides numerical execution representations
for existing DS11-trained synthetic reference models.

It does not introduce a new dataset.

### Numerical representation dictionary

| Representation       | Type            | Shape   | Description                                                      |
| -------------------- | --------------- | ------- | ---------------------------------------------------------------- |
| Input matrix         | float64 ndarray | (n, 12) | Ordered preprocessed reference features                          |
| Probability matrix   | float64 ndarray | (n, 2)  | Binary class probabilities                                       |
| Positive probability | float64 ndarray | (n,)    | Class 1 probability                                              |
| Log-odds output      | float64 ndarray | (n,)    | Logistic Regression linear output                                |
| Raw margin           | float64 ndarray | (n,)    | XGBoost binary classification margin                             |
| Linear coefficients  | float64 ndarray | (12,)   | Frozen Logistic Regression weights                               |
| Linear intercept     | float           | scalar  | Frozen Logistic Regression intercept                             |
| Input gradient       | float64 ndarray | (n, 12) | Derivative of MLP probability with respect to transformed inputs |

### Model interface metadata

| Field                           | Type           | Description                             |
| ------------------------------- | -------------- | --------------------------------------- |
| interface_version               | string         | Explanation model interface version     |
| model_id                        | string         | Registered reference model identifier   |
| model_version                   | string         | Existing trained model version          |
| model_digest                    | string         | Verified model identity                 |
| registry_digest                 | string         | Frozen registry identity                |
| sample_digest                   | string         | Explanation sample identity             |
| preprocessing_profile           | string         | Required model input profile            |
| preprocessing_parameters_digest | string         | Frozen preprocessing identity           |
| feature_names                   | array[string]  | Ordered reference feature names         |
| classes                         | array[integer] | Binary class ordering                   |
| positive_class                  | integer        | Class 1                                 |
| output_spaces                   | array[string]  | Supported numerical output spaces       |
| tree_access                     | boolean        | Detached tree estimator availability    |
| gradient_access                 | boolean        | Analytical neural gradient availability |
| input_space                     | string         | Preprocessed numerical representation   |
| data_origin                     | string         | Synthetic experiment provenance         |
| clinical_assessment             | boolean        | Always false in current implementation  |

### Interpretation restrictions

Probability, log-odds and raw-margin values occupy different
numerical output spaces.

Contribution magnitudes must not be directly compared across
different output spaces.

Input gradients describe local model sensitivity and do not
by themselves constitute complete feature attributions.

Representations are derived from synthetic reference models
and do not establish real-world or clinical validity.

## Reference Exact Linear Attribution Artifact

### Artifact location

artifacts/explainability/reference_linear_attributions/v1.0.0/attributions.json

### Purpose

Stores exact local mathematical feature attributions generated
from the trained Logistic Regression synthetic reference model.

The artifact is derived from DS11 and does not introduce a
new independently collected dataset.

### Artifact-level fields

| Field                              | Type          | Description                             |
| ---------------------------------- | ------------- | --------------------------------------- |
| interface_version                  | string        | Attribution interface version           |
| method                             | string        | Exact linear attribution method         |
| output_space                       | string        | Log-odds                                |
| dataset_id                         | string        | DS11 source benchmark                   |
| dataset_version                    | string        | Source dataset version                  |
| split_version                      | string        | Verified participant split version      |
| model_id                           | string        | Registered Logistic Regression model    |
| model_version                      | string        | Frozen reference model version          |
| model_digest                       | string        | Reference model integrity identity      |
| registry_digest                    | string        | Frozen model registry identity          |
| sample_digest                      | string        | Explanation sample artifact identity    |
| preprocessing_parameters_digest    | string        | Frozen preprocessing identity           |
| model_interface_report_digest      | string        | Step 3.3 report identity                |
| model_interface_report_file_digest | string        | Step 3.3 report file SHA-256            |
| feature_names                      | array[string] | Ordered reference features              |
| positive_class                     | integer       | Positive synthetic target class         |
| background_partition               | string        | Training partition                      |
| background_count                   | integer       | 64 background observations              |
| background_observation_ids         | array[string] | Fixed background observation IDs        |
| evaluation_partition               | string        | Validation partition                    |
| evaluation_count                   | integer       | 32 evaluation observations              |
| reference_baseline                 | object        | Background reference values and outputs |
| linear_parameters                  | object        | Frozen coefficients and intercept       |
| additivity_absolute_tolerance      | number        | Maximum permitted additivity error      |
| explanations                       | array[object] | Local explanation records               |
| research_boundaries                | object        | Disclosed experimental restrictions     |
| artifact_digest                    | string        | Attribution artifact integrity identity |

### Reference baseline fields

| Field                       | Type          | Description                                   |
| --------------------------- | ------------- | --------------------------------------------- |
| strategy                    | string        | Transformed background mean                   |
| reference_mean              | array[number] | 12 transformed reference values               |
| baseline_output             | number        | Reference output in log-odds space            |
| sigmoid_of_baseline_output  | number        | Probability at the reference mean             |
| mean_background_probability | number        | Mean probability over background observations |

### Local explanation fields

| Field                     | Type          | Description                             |
| ------------------------- | ------------- | --------------------------------------- |
| observation_id            | string        | Synthetic source observation identity   |
| participant_id            | string        | Synthetic participant identity          |
| partition                 | string        | Validation partition                    |
| method                    | string        | Exact linear attribution                |
| output_space              | string        | Log-odds                                |
| baseline_output           | number        | Reference model output                  |
| model_output              | number        | Actual model log-odds                   |
| model_probability         | number        | Positive-class model probability        |
| attribution_sum           | number        | Sum of signed feature contributions     |
| reconstructed_output      | number        | Baseline plus attribution sum           |
| additivity_residual       | number        | Model output minus reconstructed output |
| additivity_absolute_error | number        | Absolute reconstruction error           |
| additivity_passed         | boolean       | Result of additivity validation         |
| feature_attributions      | array[object] | Ordered individual feature records      |
| data_origin               | string        | Synthetic provenance                    |
| clinical_assessment       | boolean       | Always false during this experiment     |

### Feature attribution fields

| Field                      | Type           | Description                                            |
| -------------------------- | -------------- | ------------------------------------------------------ |
| feature_index              | integer        | Zero-based feature position                            |
| feature_name               | string         | Reference feature identifier                           |
| raw_value                  | number or null | Original numerical feature value                       |
| preprocessed_value         | number         | Model-compatible feature representation                |
| reference_value            | number         | Mean transformed background feature value              |
| coefficient                | number         | Trained model coefficient                              |
| attribution_value          | number         | Signed contribution in log-odds                        |
| absolute_attribution_value | number         | Magnitude of contribution                              |
| direction                  | string         | increases_output, decreases_output or no_change        |
| source_value_available     | boolean        | Original synthetic feature availability                |
| input_provenance           | string         | Observed synthetic value or training-median imputation |
| is_imputed                 | boolean        | Whether the source feature was missing                 |
| real_world_evidence        | boolean        | Always false for synthetic observations                |

### Interpretation restrictions

Attributions represent numerical model contributions.

They are not causal effects, real-world evidence or clinical
interpretations.

Imputed feature contributions do not represent originally
observed information.

Cross-method attribution magnitudes must not be compared
without considering their numerical output spaces.

## Reference TreeSHAP Attribution Artifact

### Artifact location

artifacts/explainability/reference_tree_shap/v1.0.0/attributions.json

### Purpose

Stores local TreeSHAP explanations for the trained Random Forest
and XGBoost synthetic reference models.

This is a derived DS11 research artifact, not a new dataset.

### Artifact-level dictionary

| Field                              | Type          | Description                                |
| ---------------------------------- | ------------- | ------------------------------------------ |
| interface_version                  | string        | TreeSHAP artifact interface identity       |
| method                             | string        | tree_shap                                  |
| dataset_id                         | string        | DS11 reference benchmark                   |
| dataset_version                    | string        | Source dataset version                     |
| split_version                      | string        | Verified participant split version         |
| registry_digest                    | string        | Frozen reference registry identity         |
| sample_digest                      | string        | Explanation sample artifact identity       |
| preprocessing_parameters_digest    | string        | Frozen preprocessing identity              |
| model_interface_report_digest      | string        | Step 3.3 validation report identity        |
| model_interface_report_file_digest | string        | Step 3.3 report file checksum              |
| xai_lock_digest                    | string        | Explainability environment lock checksum   |
| runtime_versions                   | object        | Actual library versions                    |
| feature_names                      | array[string] | Ordered reference feature identities       |
| background_partition               | string        | Training partition                         |
| background_count                   | integer       | 64 reference observations                  |
| background_observation_ids         | array[string] | Fixed training-background observation IDs  |
| evaluation_partition               | string        | Validation partition                       |
| evaluation_count_per_model         | integer       | 32 observations                            |
| model_count                        | integer       | Two tree-based reference models            |
| model_experiments                  | array[object] | Model-specific TreeSHAP experiment records |
| research_boundaries                | object        | Experimental scope and restrictions        |
| artifact_digest                    | string        | Derived artifact integrity digest          |

### Model experiment dictionary

| Field                         | Type           | Description                               |
| ----------------------------- | -------------- | ----------------------------------------- |
| model                         | object         | Verified model interface description      |
| method                        | string         | TreeSHAP                                  |
| shap_model_output             | string         | probability or raw                        |
| output_space                  | string         | probability or raw_margin                 |
| feature_perturbation          | string         | interventional                            |
| approximate                   | boolean        | False for this experiment                 |
| positive_class                | integer        | Class 1                                   |
| original_shap_shape           | array[integer] | Library output dimensions                 |
| original_baseline_shape       | array[integer] | Library expected-value dimensions         |
| normalized_attribution_shape  | array[integer] | 32 by 12                                  |
| reference_baseline            | object         | Expected model output over the background |
| additivity_absolute_tolerance | number         | Model-specific numerical tolerance        |
| explanations                  | array[object]  | Individual synthetic explanation records  |

### Reference baseline dictionary

| Field                        | Type   | Description                                     |
| ---------------------------- | ------ | ----------------------------------------------- |
| strategy                     | string | interventional_background_expectation           |
| baseline_output              | number | SHAP expected output in the selected space      |
| mean_background_model_output | number | Independently calculated mean background output |

### Local explanation representation

The observation-level representation follows the existing
reference attribution records, including model output, probability,
baseline, attribution sum, reconstructed output, additivity
residual and feature attribution records.

### Feature attribution dictionary

| Field                      | Type           | Description                                    |
| -------------------------- | -------------- | ---------------------------------------------- |
| feature_index              | integer        | Ordered reference feature index                |
| feature_name               | string         | Reference numerical feature name               |
| raw_value                  | number or null | Original numerical input                       |
| preprocessed_value         | number         | Model-compatible numerical input               |
| attribution_value          | number         | Signed TreeSHAP contribution                   |
| absolute_attribution_value | number         | Contribution magnitude                         |
| direction                  | string         | Direction relative to the reference output     |
| source_value_available     | boolean        | Original synthetic feature availability        |
| is_imputed                 | boolean        | Original missingness indicator                 |
| input_provenance           | string         | Available synthetic value or median imputation |
| real_world_evidence        | boolean        | Always false                                   |

### Interpretation restrictions

Random Forest attributions use probability units.

XGBoost attributions use raw-margin units.

Cross-output-space attribution magnitudes are not directly
comparable.

Missingness-aware attributions describe model behavior, not
causal or clinical evidence.

## Reference Integrated Gradients Explanation Artifact

### Asset identity

- Asset: Reference Integrated Gradients attributions
- Version: 1.0.0
- Interface: reference-integrated-gradients-v1.0.0
- Source dataset: DS11 synthetic reference dataset
- Source model: c4-reference-mlp
- Method: integrated_gradients
- Output space: probability
- Background partition: train
- Evaluation partition: validation
- Background observations: 64
- Evaluation observations: 32
- Expected feature attributions: 384

### Artifact location

artifacts/explainability/reference_integrated_gradients/
v1.0.0/attributions.json

### Experiment-level fields

| Field                           | Type    | Description                                      |
| ------------------------------- | ------- | ------------------------------------------------ |
| interface_version               | string  | Explanation interface identity                   |
| method                          | string  | Integrated Gradients method identifier           |
| model_id                        | string  | Explained model identity                         |
| model_version                   | string  | Explained model version                          |
| model_digest                    | string  | Verified model digest                            |
| registry_digest                 | string  | Frozen model registry digest                     |
| sample_digest                   | string  | Frozen explanation sample digest                 |
| preprocessing_digest            | string  | Frozen preprocessing parameter digest            |
| model_report_file_digest        | string  | Previously validated model-access report digest  |
| xai_lock_file_digest            | string  | XAI dependency lock file digest                  |
| preprocessing_profile           | string  | Model-specific preprocessing profile             |
| feature_names                   | array   | Ordered reference feature identifiers            |
| background_count                | integer | Number of training background observations       |
| evaluation_count                | integer | Number of validation observations explained      |
| reference_baseline              | object  | Training-background mean baseline and its output |
| integration_rule                | string  | Composite trapezoidal integration rule           |
| integration_schedule            | array   | Permitted adaptive interval counts               |
| completeness_absolute_tolerance | number  | Maximum accepted absolute completeness error     |
| total_explanations              | integer | Number of generated explanations                 |
| total_feature_attributions      | integer | Number of feature-level attribution records      |
| explanations                    | array   | Observation-level explanations                   |
| artifact_digest                 | string  | Digest of the artifact without its digest field  |

### Observation-level explanation fields

| Field                            | Type    | Description                                         |
| -------------------------------- | ------- | --------------------------------------------------- |
| observation_id                   | string  | Explained synthetic observation identifier          |
| participant_id                   | string  | Associated synthetic participant identifier         |
| partition                        | string  | Validation partition                                |
| baseline_output                  | number  | MLP probability evaluated at the reference baseline |
| model_output                     | number  | Explained positive-class model probability          |
| model_probability                | number  | Probability associated with the explanation         |
| output_difference                | number  | Model output minus baseline output                  |
| attribution_sum                  | number  | Sum of signed feature attributions                  |
| reconstructed_output             | number  | Baseline output plus attribution sum                |
| completeness_residual            | number  | Model output minus reconstructed output             |
| completeness_absolute_error      | number  | Absolute completeness residual                      |
| completeness_passed              | boolean | Whether the predefined tolerance was satisfied      |
| additivity_residual              | number  | Common alias of completeness residual               |
| additivity_absolute_error        | number  | Common alias of completeness absolute error         |
| additivity_passed                | boolean | Common additive reconstruction status               |
| integration_intervals            | integer | Final accepted integration interval count           |
| gradient_evaluation_points       | integer | Number of path points at the accepted resolution    |
| total_gradient_evaluation_points | integer | Gradient path points evaluated across all attempts  |
| integration_history              | array   | Adaptive numerical integration diagnostics          |
| feature_attributions             | array   | Ordered feature contribution records                |

### Integration history fields

| Field                       | Type           | Description                                                  |
| --------------------------- | -------------- | ------------------------------------------------------------ |
| integration_intervals       | integer        | Attempted integration resolution                             |
| gradient_evaluation_points  | integer        | Integration intervals plus one                               |
| completeness_absolute_error | number         | Reconstruction error at the attempted resolution             |
| maximum_attribution_change  | number or null | Maximum per-feature difference from the preceding resolution |

The attribution-change field is null for the first attempt.

It is a diagnostic measure and is not a separate
convergence acceptance criterion.

### Feature-level attribution fields

| Field                      | Type           | Description                                         |
| -------------------------- | -------------- | --------------------------------------------------- |
| feature_index              | integer        | Position in the frozen feature schema               |
| feature_name               | string         | Canonical feature identifier                        |
| raw_value                  | number or null | Original synthetic feature value                    |
| preprocessed_value         | number         | Feature value supplied to the MLP                   |
| reference_value            | number         | Feature value in the reference baseline             |
| attribution_value          | number         | Signed Integrated Gradients contribution            |
| absolute_attribution_value | number         | Magnitude of the contribution                       |
| direction                  | string         | Direction of change relative to baseline output     |
| source_value_available     | boolean        | Whether the original feature value was available    |
| is_imputed                 | boolean        | Whether preprocessing imputed the feature           |
| input_provenance           | string         | Observed synthetic or training-median-imputed input |
| real_world_evidence        | boolean        | False for this synthetic experiment                 |

### Attribution direction semantics

- increases_output: positive contribution relative to baseline.
- decreases_output: negative contribution relative to baseline.
- no_change: exactly zero attribution.

### Research constraints

Integrated Gradients contributions explain the trained model
relative to a selected baseline.

They are not causal effects or clinical indicators.

The artifact does not contain held-out test evaluation results,
newly trained models, or real-world clinical validation.

## Reference Model-Agnostic Explanation Artifact

### Asset identity

- Interface: reference-model-agnostic-v1.0.0
- Dataset: DS11
- Data origin: synthetic
- Execution mode: standalone
- Methods: kernel_shap, lime
- Reference models: 4
- Output being explained: positive-class probability
- Background observations per model: 64
- Evaluation observations per model: 32
- Expected explanations: 256
- Expected feature attribution records: 3072

### Artifact location

artifacts/explainability/reference_model_agnostic/
v1.0.0/attributions.json

### Experiment-level fields

| Field                      | Type    | Description                                             |
| -------------------------- | ------- | ------------------------------------------------------- |
| interface_version          | string  | Model-agnostic explanation interface identity           |
| dataset_id                 | string  | Reference dataset identity                              |
| registry_digest            | string  | Verified frozen model registry digest                   |
| sample_digest              | string  | Frozen explanation sample digest                        |
| source_file_digests        | object  | Protocol, model report and dependency lock file digests |
| runtime_versions           | object  | Verified dependency versions                            |
| feature_names              | array   | Ordered feature schema                                  |
| positive_class             | integer | Explained class identifier                              |
| background_count           | integer | Training background observation count                   |
| evaluation_count           | integer | Evaluation observation count                            |
| method_parameters          | object  | Kernel SHAP and LIME experiment settings                |
| model_experiments          | array   | Model-method experiment results                         |
| total_explanations         | integer | Total observation-level explanations                    |
| total_feature_attributions | integer | Total feature contribution records                      |
| boundaries                 | object  | Research execution and provenance constraints           |
| artifact_digest            | string  | Artifact integrity digest                               |

### Common observation-level fields

| Field                 | Type    | Description                                 |
| --------------------- | ------- | ------------------------------------------- |
| model_id              | string  | Explained reference model                   |
| method                | string  | Explanation method identifier               |
| observation_id        | string  | Explained synthetic observation             |
| participant_id        | string  | Associated synthetic participant            |
| partition             | string  | Validation partition                        |
| output_space          | string  | Probability                                 |
| attribution_semantics | string  | Method-specific contribution interpretation |
| seed                  | integer | Explanation random seed                     |
| model_probability     | number  | Original model positive-class probability   |
| model_output          | number  | Original model output being explained       |
| baseline_output       | number  | Method-specific reference output            |
| baseline_semantics    | string  | Meaning of the reference output             |
| attribution_sum       | number  | Sum of signed feature contributions         |
| reconstructed_output  | number  | Method-specific reconstructed output        |
| feature_attributions  | array   | Ordered feature contribution records        |

### Kernel SHAP-specific fields

| Field                     | Type    | Description                                      |
| ------------------------- | ------- | ------------------------------------------------ |
| coalition_sampling_budget | integer | Requested coalition sampling budget              |
| additivity_residual       | number  | Original model output minus reconstructed output |
| additivity_absolute_error | number  | Absolute additive reconstruction error           |
| additivity_passed         | boolean | Whether the predefined tolerance is satisfied    |

The Kernel SHAP baseline is the mean model probability
over the frozen training background observations.

### LIME-specific fields

| Field                             | Type    | Description                                                |
| --------------------------------- | ------- | ---------------------------------------------------------- |
| neighborhood_sample_count         | integer | Number of perturbed neighborhood samples                   |
| local_surrogate_output            | number  | Prediction of the locally fitted surrogate                 |
| local_r2                          | number  | Weighted coefficient of determination                      |
| local_prediction_absolute_error   | number  | Absolute original-model versus surrogate output difference |
| surrogate_reconstruction_error    | number  | Error reconstructing the surrogate output                  |
| surrogate_center                  | array   | Background-fitted scaler means                             |
| surrogate_scale                   | array   | Background-fitted scaler scales                            |
| r2_reference_passed               | boolean | Whether the R-squared reference is satisfied               |
| prediction_error_reference_passed | boolean | Whether the local prediction error reference is satisfied  |
| quality_reference_passed          | boolean | Whether both quality references are satisfied              |

The LIME baseline is the local surrogate intercept,
not the original model's background probability.

The reconstructed LIME output is not guaranteed to lie
between zero and one and must not be represented as the
original model probability.

### Feature-level fields

| Field                      | Type           | Description                                   |
| -------------------------- | -------------- | --------------------------------------------- |
| feature_index              | integer        | Position in the frozen feature schema         |
| feature_name               | string         | Reference feature identifier                  |
| raw_value                  | number or null | Original synthetic value                      |
| preprocessed_value         | number         | Numerical value presented to the model        |
| source_value_available     | boolean        | Original value availability                   |
| is_imputed                 | boolean        | Whether the feature was imputed               |
| input_provenance           | string         | Observed synthetic or training-median-imputed |
| attribution_value          | number         | Signed method-specific contribution           |
| absolute_attribution_value | number         | Attribution magnitude                         |
| direction                  | string         | Sign of the contribution                      |
| local_coefficient          | number         | LIME-only standardized surrogate coefficient  |
| standardized_value         | number         | LIME-only standardized observation value      |
| real_world_evidence        | boolean        | False in this synthetic experiment            |

### Attribution semantics

Kernel SHAP:

    attribution_value = estimated Shapley contribution

LIME:

    attribution_value = local_coefficient * standardized_value

These quantities have different baseline and reconstruction
semantics. A common probability output does not make them
mathematically interchangeable.

### Research constraints

Low-fidelity LIME results are retained rather than discarded.

The experiment does not perform reference model retraining,
preprocessing refitting, test predictive evaluation or
clinical assessment.

Full multi-seed explanation stability evaluation is pending.

## Reference Multimodal Attribution Aggregation

### Asset identity

- Interface: reference-modality-aggregation-v1.0.0
- Dataset: DS11
- Data origin: synthetic
- Execution mode: standalone
- Source explanation methods: 5
- Model-method routes: 12
- Expected observation-level aggregations: 384
- Expected modality-level records: 1152
- Modalities: text, image, behavior

### Artifact location

artifacts/explainability/reference_modality_aggregation/
v1.0.0/aggregations.json

### Experiment-level fields

| Field                             | Type    | Description                                         |
| --------------------------------- | ------- | --------------------------------------------------- |
| interface_version                 | string  | Aggregation interface identity                      |
| dataset_id                        | string  | Reference dataset identity                          |
| registry_digest                   | string  | Frozen model registry digest                        |
| sample_digest                     | string  | Frozen explanation sample digest                    |
| feature_names                     | array   | Ordered reference feature identifiers               |
| modality_feature_mapping          | object  | Feature identifiers grouped by modality             |
| sources                           | array   | Verified explanation artifact and report identities |
| model_method_experiments          | array   | Model-method aggregation results                    |
| route_count                       | integer | Number of model-method routes                       |
| total_explanations                | integer | Number of aggregated source explanations            |
| total_source_feature_attributions | integer | Number of feature contributions processed           |
| total_modality_records            | integer | Number of generated modality records                |
| boundaries                        | object  | Research execution constraints                      |
| artifact_digest                   | string  | Aggregation artifact integrity digest               |

### Observation-level fields

| Field                                     | Type            | Description                                |
| ----------------------------------------- | --------------- | ------------------------------------------ |
| observation_id                            | string          | Frozen synthetic observation               |
| participant_id                            | string          | Associated synthetic participant           |
| model_id                                  | string          | Reference model                            |
| method                                    | string          | Source explanation method                  |
| output_space                              | string          | Original explanation output space          |
| source_name                               | string          | Source explanation asset                   |
| source_record_digest                      | string          | Digest of original explanation             |
| attribution_semantics                     | string          | Method-specific attribution interpretation |
| baseline_semantics                        | string          | Meaning of original baseline               |
| model_output                              | number          | Original explained model output            |
| model_probability                         | number          | Original positive-class probability        |
| baseline_output                           | number          | Original method-specific baseline          |
| total_signed_contribution                 | number          | Sum of signed feature contributions        |
| total_absolute_attribution_mass           | number          | Sum of absolute feature contributions      |
| source_reconstructed_output               | number          | Original explanation reconstructed output  |
| modality_reconstructed_output             | number          | Reconstruction using modality signed sums  |
| aggregation_reconstruction_absolute_error | number          | Difference between the two reconstructions |
| share_defined                             | boolean         | Whether total attribution mass is nonzero  |
| dominant_modalities_by_absolute_share     | array           | Modalities tied for largest share          |
| source_local_r2                           | number or null  | Original LIME local fit score              |
| source_local_prediction_absolute_error    | number or null  | Original LIME fidelity error               |
| source_quality_reference_passed           | boolean or null | Original LIME fidelity-reference status    |
| modality_records                          | array           | Three ordered modality records             |

### Modality-level fields

| Field                         | Type           | Description                                              |
| ----------------------------- | -------------- | -------------------------------------------------------- |
| modality                      | string         | Text, image or behavior                                  |
| feature_names                 | array          | Four mapped feature identities                           |
| feature_count                 | integer        | Number of mapped features                                |
| observed_feature_names        | array          | Available source features                                |
| imputed_feature_names         | array          | Features imputed during preprocessing                    |
| observed_feature_count        | integer        | Number of available features                             |
| imputed_feature_count         | integer        | Number of imputed features                               |
| feature_availability_fraction | number         | Observed feature count divided by total feature count    |
| availability_status           | string         | all_observed, partially_imputed or all_imputed           |
| signed_contribution           | number         | Net signed modality contribution                         |
| direction                     | string         | Sign of modality contribution                            |
| absolute_attribution_mass     | number         | Sum of absolute feature contributions                    |
| absolute_net_contribution     | number         | Absolute value of signed modality contribution           |
| positive_attribution_mass     | number         | Sum of positive contributions                            |
| negative_attribution_mass     | number         | Magnitudes of negative contributions                     |
| normalized_attribution_share  | number or null | Modality mass divided by total explanation mass          |
| cancellation_fraction         | number or null | Fraction of modality mass cancelled by opposite signs    |
| observed_signed_contribution  | number         | Signed contribution of observed features                 |
| imputed_signed_contribution   | number         | Signed contribution of imputed features                  |
| observed_absolute_mass        | number         | Absolute mass of observed features                       |
| imputed_absolute_mass         | number         | Absolute mass of imputed features                        |
| imputed_mass_fraction         | number or null | Fraction of modality mass attributable to imputed inputs |
| real_world_evidence           | boolean        | False in this synthetic experiment                       |

### Research constraints

No new prediction model execution or feature explanation
generation is performed during aggregation.

Original model-specific output spaces and method-specific
baseline semantics are preserved.

Normalized shares are descriptive contribution proportions,
not model probabilities or clinical indicators.

Feature-wise aggregation does not constitute an independently
computed group Shapley-value explanation.

Missing-feature provenance and LIME fidelity limitations
are retained.
