# Fraud Detector

Comparing approaches to class imbalance in credit card fraud detection using
Python and Apache Spark MLlib.

Credit card fraud data is extremely imbalanced (fraud is a small fraction of
all transactions), so accuracy is a poor guide to model quality. This project
builds a reproducible experimental setup to compare imbalance-handling
strategies under a common protocol, starting with an unweighted logistic
regression baseline.

## Status

Early-stage: the repository contains the baseline scaffold (data loading,
preprocessing, model, evaluation, and an end-to-end notebook). No experiment
results are published yet. Results are generated locally by running the
notebook and are written to `results/`.

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
(Kaggle, Machine Learning Group - ULB):

- 284,807 transactions, 492 fraudulent (0.172%)
- 30 features: `Time`, `V1`-`V28` (PCA-transformed), `Amount`
- Target: `Class` (0 = legitimate, 1 = fraudulent)

The dataset is not committed to this repository. Download `creditcard.csv`
from Kaggle and place it at `data/creditcard.csv`. See `data/README.md` for
details.

## Repository layout

```text
fraud-detector/
├── README.md
├── requirements.txt
├── .gitignore
├── data/                     # Local dataset location (CSV is git-ignored)
│   └── README.md
├── notebooks/
│   └── baseline_experiment.ipynb
├── src/
│   ├── data/
│   │   └── preprocessing.py
│   ├── models/
│   │   └── baseline.py
│   └── evaluation/
│       └── metrics.py
├── results/                  # Generated experiment artifacts
├── docs/
│   └── experiment_design.md
└── spark/
    └── README.md
```

## Requirements

- Python 3.11+
- Java 17 or 21 (required by Spark 4.x; newer Java versions are not
  guaranteed to work)
- Apache Spark via `pyspark` (installed with pip)

## Setup

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Verify the Spark installation:

```bash
python -c "import pyspark; print(pyspark.__version__)"
```

## Running the baseline

1. Download `creditcard.csv` into `data/`.
2. Start Jupyter:

   ```bash
   jupyter lab notebooks/baseline_experiment.ipynb
   ```

3. Run all cells. The notebook trains a logistic regression baseline on a
   seeded random split and writes test metrics to
   `results/baseline_metrics.json`.

The same modules can be used from a script or a `spark-submit` job; see
`spark/README.md`.

## Experiment plan

The full protocol and planned comparisons are described in
[`docs/experiment_design.md`](docs/experiment_design.md). Planned strategies:

- Baseline logistic regression (no imbalance handling)
- Class weighting
- Random undersampling of the majority class
- Oversampling / SMOTE
- Decision-threshold tuning

Primary metric: area under the precision-recall curve (PR-AUC), reported
alongside ROC-AUC, precision, recall, F1, and the confusion matrix.

## Contributing

Experiment changes should keep the train/validation/test protocol and the
evaluation code in `src/evaluation/` unchanged across approaches so that
results remain comparable.
