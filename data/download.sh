#!/usr/bin/env bash
# Download the Kaggle "Credit Card Fraud Detection" dataset into data/creditcard.csv.
# Needs Kaggle credentials in the environment (see .env.example). Never commit them.
set -euo pipefail
cd "$(dirname "$0")"
: "${KAGGLE_USERNAME:?Set KAGGLE_USERNAME (see .env.example)}"
: "${KAGGLE_KEY:?Set KAGGLE_KEY (see .env.example)}"
pip install --quiet kaggle
kaggle datasets download -d mlg-ulb/creditcardfraud --unzip -p .
ls -l creditcard.csv
