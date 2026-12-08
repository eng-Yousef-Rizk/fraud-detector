# Experiment Design

## Objective

Measure how different class-imbalance strategies affect fraud detection quality
under an identical data split, model family, and evaluation protocol.

Research questions:

1. How much does each strategy improve recall/F1 over an unweighted baseline at
   a fixed decision threshold?
2. How much does each strategy improve ranking quality (PR-AUC), independent of
   the threshold?
3. What is the cost in precision and training time?

## Dataset

`creditcard.csv` from the Kaggle *Credit Card Fraud Detection* dataset:

- 284,807 transactions collected over two days
- 492 frauds (0.172%)
- 30 numeric features: `Time`, `V1`-`V28`, `Amount`
- Binary target `Class`

The dataset is downloaded manually and never committed; see `data/README.md`.

## Splitting

- Seeded random split (`seed=42`): 70% train, 15% validation, 15% test.
- The seed is fixed in `src/data/preprocessing.py` so every method sees the
  same rows.
- The test set is used once per experiment, for final reporting. Model
  selection and threshold tuning use the validation set only.
- Spark's `randomSplit` is not stratified. Splits are accepted as-is rather
  than resampling the test set, because changing class prevalence in the test
  set would misrepresent real-world performance.

**Known limitation:** a random split ignores the temporal ordering of the two
days. A production model would be evaluated on future transactions. A
time-based split (for example, train on day 1, test on day 2) is a planned
extension and should be reported separately, not mixed with the random-split
results.

## Preprocessing

Implemented in `src/data/preprocessing.py`:

1. Cast `V1`-`V28`, `Time`, and `Amount` to `double`; cast `Class` to `int`.
2. Drop rows with nulls (none are expected in this dataset).
3. Assemble all 30 features into a vector.
4. Standardise the vector with `StandardScaler(withMean=True, withStd=True)`.
   The scaler is fit inside the pipeline on the training split only, avoiding
   leakage.

No feature selection or PCA is applied; the `V` features are already the
result of a PCA transformation.

## Methods to compare

| # | Method | Imbalance handling | Status |
| --- | --- | --- | --- |
| 1 | Logistic regression baseline | None | Implemented |
| 2 | Weighted logistic regression | Class weights (`weightCol`) | Planned |
| 3 | Random undersampling | Majority class downsampled | Planned |
| 4 | Random oversampling | Minority class duplicated | Planned |
| 5 | SMOTE | Synthetic minority samples | Planned |
| 6 | Threshold tuning | Decision threshold moved off 0.5 | Planned |

All methods use logistic regression first so that observed differences are
attributable to the imbalance strategy, not to model capacity. Tree-based
models can be added later as a secondary comparison.

### Baseline

Unweighted logistic regression (`src/models/baseline.py`) with L2
regularisation (`regParam=1e-6`) and up to 100 iterations. Predictions use the
default 0.5 threshold.

### Planned details

- **Class weights:** weight for class *c* = `total / (2 * count_c)`, added as a
  `weightCol`.
- **Undersampling:** keep all frauds and a seeded random sample of legitimate
  transactions at a chosen majority:minority ratio (for example 10:1 and
  100:1). Apply to the training split only.
- **Oversampling:** duplicate fraud rows in the training split. Apply after the
  split to avoid leaking duplicated rows into validation/test.
- **SMOTE:** generate synthetic frauds in feature space. Must be implemented
  with care in a distributed setting; the validation/test sets remain
  untouched.
- **Threshold tuning:** choose the threshold on validation data that maximises
  F1 (and report the precision/recall trade-off), then apply it unchanged to
  the test set.

## Metrics

Primary: **PR-AUC** (area under the precision-recall curve), because the
positive class is 0.172% of the data and ROC-AUC can look optimistic.

Reported for every method, via `src/evaluation/metrics.py`:

- ROC-AUC
- PR-AUC
- Precision, recall, F1 at the chosen threshold
- Accuracy (reported for completeness, not used for selection)
- Confusion matrix (TN, FP, FN, TP)
- Positive prediction rate, to catch degenerate thresholds
- Training time (wall clock), recorded manually per run

Formulas:

- `precision = TP / (TP + FP)`
- `recall = TP / (TP + FN)`
- `F1 = 2 * precision * recall / (precision + recall)`

Metrics are computed on the held-out test split with the final model; no
metric from the test split is used to choose a model or threshold.

## Reproducibility

Each reported run should record:

- Git commit hash
- `pyspark`, Python, and Java versions
- Split seed and hyperparameters
- The generated `results/<run>.json`
- Whether resampling was applied before or after splitting

The baseline notebook writes `results/baseline_metrics.json`. Result files from
all methods should share the same metric keys so they can be compared in one
table.

## Threats to validity

- Random splits can overstate performance relative to a temporal split.
- Spark `randomSplit` is unstratified; small changes in fraud counts per split
  are possible. The fixed seed limits, but does not remove, this variance.
- A single train/test split gives no confidence intervals. Repeating runs with
  multiple seeds is a planned robustness check.
- Resampling changes the effective training distribution; probability
  calibration is not guaranteed and predicted probabilities should not be read
  as real fraud rates without recalibration.
- SMOTE and random oversampling duplicate or synthesise minority points; any
  leakage into validation/test would invalidate the results, so resampling is
  restricted to training data.

## Deliverables

- Working baseline notebook and JSON metrics
- Comparable metrics for each imbalance strategy
- A results table in the README once experiments are run
- Short discussion of precision/recall trade-offs per method
