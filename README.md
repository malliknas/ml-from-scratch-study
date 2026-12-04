# Machine Learning from Scratch Study

## Status

Planning stage. This repository records a proposed implementation and experimental procedure. Training code, tests, and measured results have not been produced yet.

## Objective

Implement a basic binary classification model using Python and NumPy, including its mathematical objective, gradients, optimization, preprocessing, and evaluation. Logistic regression is the initial model because its parameters and learning process can be inspected directly.

NumPy will provide array operations. The primary model will not use a library-provided estimator, automatic differentiation, or a deep learning framework. An optional scikit-learn comparison may later check the implementation against a reference estimator under matched settings.

## Proposed workflow

```mermaid
flowchart TD
    A[Validate numerical features and binary labels] --> B[Create training validation and test partitions]
    B --> C[Fit preprocessing on training data only]
    C --> D[Initialize weights and bias]
    D --> E[Compute logits and predicted probabilities]
    E --> F[Compute loss and analytical gradients]
    F --> G[Update parameters with gradient descent]
    G --> H{Stopping condition reached?}
    H -->|No| E
    H -->|Yes| I[Choose settings using validation data]
    I --> J[Evaluate the selected model once on held-out test data]
    J --> K[Save parameters preprocessing and experiment report]
```

### Step-by-step explanation

```mermaid
flowchart TD
    A[1. Give each row numerical features and a label of zero or one] --> B[2. Keep separate data for learning tuning and final testing]
    B --> C[3. Scale features using statistics from the learning data]
    C --> D[4. Use weights and a bias to compute a score]
    D --> E[5. Convert that score into a probability]
    E --> F[6. Measure how far the predictions are from the labels]
    F --> G[7. Adjust the weights using the loss gradients]
    G --> H[8. Inspect validation behavior and select training settings]
    H --> I[9. Measure final performance on the untouched test data]
```

## Model and training method

For feature matrix `X`, weights `w`, and bias `b`, compute logits `z = Xw + b` and probabilities `p = sigmoid(z)`. The planned objective is mean binary cross-entropy plus optional L2 regularization on the weights. The bias will not be regularized.

The loss will be calculated directly from logits using a stable numerical expression. Analytical gradients will update the weights and bias through batch gradient descent. The implementation will record training and validation loss rather than assuming that a fixed epoch count implies successful convergence.

| Component | Planned behavior |
| --- | --- |
| Data validation | Require selected numerical feature columns, finite values, and labels in `{0, 1}` |
| Partitioning | Seeded stratified training/validation/test split with no overlapping rows |
| Standardization | Fit means and scales on training rows only; handle constant columns explicitly |
| Prediction | Return probabilities and class decisions using a recorded threshold |
| Optimization | Batch gradient descent with configurable learning rate, epochs, and L2 penalty |
| Model selection | Compare settings using validation data; preserve selected parameters |
| Evaluation | Accuracy, precision, recall, F1, log loss, and a confusion matrix |
| Baseline | Majority class learned from training labels and evaluated on the same held-out rows |
| Persistence | Store weights, bias, feature order, preprocessing statistics, and training settings |

Missing values and categorical features are deferred extensions. The initial loader should reject unsupported inputs clearly. If imputation, encoding, or feature selection is added later, their fitted state must also use training data only.

## Proposed experiments

1. Verify the equations with a small deterministic toy dataset and finite-difference gradient checks.
2. Generate a larger synthetic binary dataset with a recorded seed and known structure.
3. Train on one partition, select hyperparameters on another, and report final test results separately.
4. Compare with a majority-class baseline and inspect learning curves and individual prediction errors.
5. Examine the effects of feature scaling, learning rate, regularization, class imbalance, and noisy labels.
6. Optionally compare against scikit-learn after matching the objective and optimization settings.

The six rows in [the sample CSV](data/sample.csv) illustrate the proposed input schema only. They are manually constructed fictional values and are too few for a meaningful training, validation, and test experiment. No accuracy claims are made for them.

## Configuration and planned commands

[The example configuration](configs/training.example.json) records the intended options. It points to a future generated dataset; the data generator and commands below are **not implemented**.

```sh
python -m scratch_ml generate --output data/generated.csv --samples 1000 --seed 42
python -m scratch_ml train --config configs/training.example.json --output runs/study-01
python -m scratch_ml predict --model runs/study-01/model.json --data data/new-rows.csv
```

The future trainer should refuse to overwrite an existing run. Reports should include the dataset fingerprint, split membership, seed, selected settings, convergence information, metrics, and plots. Prediction must reuse the saved feature order and preprocessing state.

## Implementation roadmap

| Stage | Deliverable | Status |
| --- | --- | --- |
| 1 | Scope, mathematical approach, example schema, and implementation plan | Recorded |
| 2 | Data validation, synthetic generator, and stratified split | Planned |
| 3 | Training-only preprocessing and logistic regression equations | Planned |
| 4 | Gradient descent, model selection, and persistence | Planned |
| 5 | Metrics, baseline comparison, and plots | Planned |
| 6 | Automated numerical and integration checks | Planned |
| 7 | Measured experiment with documented results | Planned |

See [the implementation plan](docs/implementation-plan.md) for acceptance checks and the next work item.

## Experimental constraints

The held-out test set must not influence preprocessing, feature selection, stopping decisions, or hyperparameter tuning. Class balance and partition sizes should be reported. Very small classes must produce a clear split error rather than silently dropping a class.

Classification metrics must document the positive class and the handling of undefined precision or recall. Synthetic data results will demonstrate the implementation under controlled conditions; they will not establish performance on real applications. Logistic regression has a linear decision boundary in the selected feature space.

## License

MIT. See [LICENSE](LICENSE).
