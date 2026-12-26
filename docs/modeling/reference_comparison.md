# C4 — Comparative Reference Model Evaluation

## 1. Purpose

The comparative evaluation framework establishes
a controlled experimental comparison between four
reference model families:

- Logistic Regression
- Random Forest
- XGBoost
- Multilayer Perceptron

The objective is to evaluate predictive performance,
generalization gaps, uncertainty and global feature
reliance using a shared synthetic benchmark.

## 2. Experimental design

- Dataset: DS11 v1.0.0
- Target: REF-TARGET001
- Feature count: 12
- Training observations: 2453
- Validation observations: 522
- Validation participants: 45
- Reserved test observations: 527
- Classification threshold: 0.5

The trained models retain their original hyperparameters
and respective preprocessing profiles.

Observation identities, participant identities,
feature order, target labels and availability masks
must align across model inputs.

## 3. Evaluation architecture

Persisted model artifacts
-> Artifact and manifest verification
-> Aligned development data
-> Model-specific prediction execution
-> Common metric calculation
-> Participant bootstrap analysis
-> Permutation importance
-> Provisional model selection
-> Comparative evaluation reports

No production prediction providers are modified.

## 4. Performance metrics

The evaluation includes:

- Accuracy
- Precision
- Recall
- Specificity
- F1 score
- ROC-AUC
- Average precision
- Brier score
- Log loss
- Confusion matrix

Training-validation metric differences are recorded
as generalization gap diagnostics.

These differences may indicate overfitting but do not
establish its cause independently.

## 5. Participant-aware uncertainty estimation

Participant groups are sampled with replacement.

All observations belonging to each selected participant
are included in the bootstrap sample.

The same sampled participants are used across all four
candidate models.

The configured experiment uses 1000 repetitions
and nominal 95 percent percentile intervals.

Single-class bootstrap samples are skipped and recorded.

The estimated ROC-AUC remains observation-level.
Participant clustering is accounted for in the resampling
procedure, not through equal participant weighting.

## 6. Paired model comparison

All six possible candidate model pairs are evaluated.

Paired differences are calculated from ROC-AUC values
obtained using identical participant bootstrap samples.

The resulting intervals are exploratory and are not
adjusted for multiple comparisons.

They do not establish definitive statistical superiority.

## 7. Global feature reliance

Model-agnostic permutation importance is implemented
using validation ROC-AUC decrease.

Each of the 12 preprocessed input features is shuffled
independently across observations.

Ten permutations are performed per feature and model.

The same permutation orders are applied to all models.

Negative importance values are retained.

Permutation importance measures model reliance under
a specified perturbation experiment. It is not a causal
explanation or an individual prediction attribution.

Observation-level permutations can disrupt dependencies
between related observations and features.

## 8. Model selection protocol

Candidate models are ranked by:

1. Higher validation ROC-AUC.
2. Lower validation Brier score.
3. Lexicographic model ID.

The protocol is established after the initial individual
model evaluations and before formal comparative analysis.

The selected model is a provisional synthetic reference
candidate, not a clinically validated final model.

## 9. Reproducibility and integrity

The comparative evaluation preserves:

- Existing source datasets
- Existing split assignments
- Existing preprocessing parameters
- Existing model configurations
- Existing trained model artifacts
- Existing model validation reports

Model predictions are recalculated and their aggregate
metrics are checked against existing validation reports.

Bootstrap and permutation experiments use fixed seeds.

A separate validator regenerates the comparison and checks
report equivalence within the same runtime.

## 10. Standalone-first architecture

The comparative evaluation requires no actual upstream
Component 1, 2 or 3 integration.

The prediction provider interface, execution mode manager,
integration gateway and external adapters remain unchanged.

## 11. Research limitations

- Synthetic reference benchmark only
- Existing target leakage limitations
- No reserved test predictive evaluation
- No hyperparameter tuning
- No external generalization established
- No clinical validation established
- No actual SHAP, LIME or Integrated Gradients
- No explanation faithfulness evaluation

The comparative results do not establish the suitability
of any candidate for real-world deployment.
