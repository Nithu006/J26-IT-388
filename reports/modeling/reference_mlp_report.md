# C4 MLP Reference Model Validation

- Model: c4-reference-mlp
- Dataset: DS11
- Overall status: PASS_WITH_LIMITATIONS

## Network architecture

- Layers: [12, 32, 16, 1]
- Hidden activation: ReLU
- Output activation: sigmoid
- Trainable parameters: 961

## Training diagnostics

- Iterations: 300
- Final training loss: 0.18752951
- Training stop status: ITERATION_LIMIT_REACHED
- Convergence warnings: ["Stochastic Optimizer: Maximum iterations (300) reached and the optimization hasn't converged yet."]

Stopping before the iteration limit does not establish mathematical convergence.

## Integrity and reproducibility

| Check | Status |
|---|---|
| Manifest integrity | PASS |
| Source preservation | PASS |
| Artifact preservation | PASS |
| Input preservation | PASS |
| Model reconstruction | PASS |
| Validation isolation | PASS |
| Independent forward propagation | PASS |

## Development performance

| Metric | Train | Validation |
|---|---:|---:|
| observation_count | 2453 | 522 |
| accuracy | 0.931920 | 0.731801 |
| precision | 0.923924 | 0.615000 |
| recall | 0.910256 | 0.661290 |
| specificity | 0.947186 | 0.770833 |
| f1 | 0.917039 | 0.637306 |
| roc_auc | 0.985299 | 0.818052 |
| average_precision | 0.978829 | 0.710904 |
| brier_score | 0.049092 | 0.194337 |
| log_loss | 0.165259 | 0.757388 |

## Confusion matrices

| Partition | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| train | 1363 | 76 | 91 | 923 |
| validation | 259 | 77 | 63 | 123 |

## Majority baseline

- Validation majority-class accuracy: 0.643678

## Research limitations

- Synthetic reference benchmark only.
- Test predictive evaluation not performed.
- Probability calibration not evaluated.
- External generalization not established.
- No clinical assessment.
- No actual SHAP, LIME or Integrated Gradients.
- Technical integrity does not establish complete absence of target leakage.

## Report integrity

- Report digest: `b5ba5e1fe8233a033417e35b4e21196921fe4d052f15e6d7cd844ab9721e0b13`
