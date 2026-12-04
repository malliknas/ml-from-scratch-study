# Implementation plan

## Scope

Build and inspect a binary logistic regression model with Python and NumPy. Implement the forward calculation, numerically stable loss, analytical gradients, gradient-descent updates, preprocessing, metrics, and parameter persistence. This repository currently records the design only.

## Proposed modules

| Module | Responsibility | Acceptance check |
| --- | --- | --- |
| `data.py` | Numerical CSV validation, synthetic data generation, and seeded stratified splits | Reject non-finite features, invalid labels, duplicate identifiers, insufficient class counts, and overlapping partitions |
| `preprocessing.py` | Training-set standardization and reusable transformations | Altering validation/test values must not change fitted means or scales |
| `model.py` | Logits, stable sigmoid, regularized loss, gradients, fitting, and prediction | Match numerical gradient estimates; remain finite for large positive and negative logits |
| `metrics.py` | Classification scores, log loss, and confusion counts | Verify known examples, missing-class cases, and documented undefined ratios |
| `experiment.py` | Training loop, validation-based selection, majority baseline, and experiment metadata | Keep test information outside all selection decisions |
| `serialization.py` | Safe JSON model storage and schema validation | Round-trip predictions; preserve feature order and preprocessing state |
| `report.py` | Loss curves, confusion matrix, score tables, and a two-feature decision-boundary plot | Use actual run outputs and label all dataset/split sizes |
| CLI | Generate, train, and predict commands | Validate configuration before starting work and preserve existing outputs |

Module names and command syntax are proposals, not existing importable code.

## Numerical objective

For `n` examples, use the objective:

```text
J = mean(logaddexp(0, z) - y*z) + (lambda/2) * sum(w*w)
z = X @ w + b
p = stable_sigmoid(z)
dw = X.T @ (p - y) / n + lambda*w
db = mean(p - y)
```

This convention puts the L2 penalty outside the mean loss. Document it consistently in code, configuration, and any reference-model comparison. Finite-difference checks should use small, nonsaturated examples and cover both weights and bias with and without regularization.

## Data procedure

1. Select numeric feature columns explicitly; exclude the row identifier and target from the feature matrix.
2. Validate every label as zero or one and ensure there are enough examples in each class for the requested partitions.
3. Split the data before fitting any preprocessing or selecting features.
4. Fit the standardizer on training data and apply the same transformation to validation and test data.
5. Select learning rate, regularization, epoch/checkpoint policy, and any decision threshold using validation data only.
6. Evaluate the chosen model and training-derived majority baseline on the held-out test set.
7. Save row IDs, data hash, fitted preprocessing, parameters, and configuration so the experiment can be inspected later.

The initial implementation will reject missing values and categorical inputs. Later preprocessing extensions must preserve the same separation of training and evaluation information.

## Proposed run artifacts

```text
runs/<experiment-id>/
  config.json             Validated settings and random seed
  manifest.json           Dataset identity, environment, split IDs
  model.json              Weights, bias, feature order, preprocessing
  history.csv             Training and validation losses by epoch
  metrics.json            Model and baseline held-out scores
  predictions.csv         Held-out row IDs, probabilities, classes, labels
  plots/                  Learning curves, confusion matrix, boundary
```

## Verification before publishing results

- Analytical gradients agree with finite differences.
- Loss and predictions stay finite under large-logit inputs.
- Constant columns are handled without division by zero.
- Fixed seeds reproduce split membership and initial parameters.
- Validation/test data cannot affect fitted preprocessing or selection.
- Save/load preserves predicted probabilities within a declared tolerance.
- Invalid feature order, missing columns, and malformed model files are rejected.
- A controlled learnable problem shows a lower final training loss and a useful comparison with the majority baseline.
- Tests cover classification thresholds, metric edge cases, configuration errors, and output preservation.

The first future work item is the CSV validator and synthetic data generator, followed by stratified partitioning and its tests. Choose the larger experimental dataset before making any performance claims.
