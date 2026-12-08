# Dataset

Dataset: Credit Card Fraud Detection

Source:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Expected filename: creditcard.csv

Target column: Class
- 0 = Legitimate transaction
- 1 = Fraudulent transaction

## Download

1. Download `creditcardfraud.zip` from the Kaggle page above (a Kaggle account
   is required).
2. Extract `creditcard.csv` into this directory, so the path is
   `data/creditcard.csv`.

The CSV is intentionally ignored by Git: it is large and subject to Kaggle's
terms. Do not commit it.

## Schema

| Column | Description |
| --- | --- |
| `Time` | Seconds elapsed since the first transaction in the dataset |
| `V1`-`V28` | PCA-transformed features (anonymised) |
| `Amount` | Transaction amount |
| `Class` | 1 = fraud, 0 = legitimate |

The dataset contains 284,807 transactions, of which 492 are fraudulent
(0.172%). Because of this imbalance, evaluation focuses on precision, recall,
and PR-AUC rather than accuracy.
