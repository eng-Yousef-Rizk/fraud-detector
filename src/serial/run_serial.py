"""Serial (single-process) scikit-learn version of the three experiments.

Same protocol as the Spark version: shared split manifest, scaler fit on train
only, threshold 0.5, seed 42, class weights / undersampling on train only.

Usage:
    python3 src/serial/run_serial.py --data data/creditcard.csv \
        --split-file data/split_manifest.csv --out results/serial.csv
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REG_PARAM = 1e-6  # same value as Spark's regParam


def make_model(n_effective_rows: float, seed: int):
    # Spark minimises  mean_loss + regParam/2 * ||w||^2 ; sklearn minimises
    # C * sum_loss + 0.5 * ||w||^2, so C = 1 / (regParam * n_effective_rows).
    c = 1.0 / (REG_PARAM * n_effective_rows)
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c, solver="lbfgs", max_iter=1000, random_state=seed),
    )


def run(df_train, df_test, seed: int):
    feats = [c for c in df_train.columns if c != "Class"]
    xtr, ytr = df_train[feats].to_numpy(), df_train["Class"].to_numpy()
    xte, yte = df_test[feats].to_numpy(), df_test["Class"].to_numpy()
    rng = np.random.default_rng(seed)
    out = []

    def record(name, model, x, y, sample_weight=None):
        t0 = time.perf_counter()
        if sample_weight is None:
            model.fit(x, y)
        else:
            model.fit(x, y, logisticregression__sample_weight=sample_weight)
        secs = time.perf_counter() - t0
        pred = (model.predict_proba(xte)[:, 1] >= 0.5).astype(int)
        out.append({
            "implementation": "serial", "experiment": name, "workers": 1,
            "precision": precision_score(yte, pred, zero_division=0),
            "recall": recall_score(yte, pred),
            "accuracy": accuracy_score(yte, pred),
            "training_time_seconds": secs,
        })

    # 1) baseline
    record("baseline", make_model(len(ytr), seed), xtr, ytr)

    # 2) class weights: w_c = n / (2 * n_c); sum of weights = n
    n = len(ytr)
    w = {c: n / (2.0 * (ytr == c).sum()) for c in (0, 1)}
    sw = np.where(ytr == 1, w[1], w[0])
    record("class_weights", make_model(sw.sum(), seed), xtr, ytr, sw)

    # 3) random undersampling of the majority class to 1:1 (train only)
    fraud_idx = np.flatnonzero(ytr == 1)
    legit_idx = rng.choice(np.flatnonzero(ytr == 0), size=len(fraud_idx), replace=False)
    idx = np.concatenate([fraud_idx, legit_idx])
    record("random_undersampling", make_model(len(idx), seed), xtr[idx], ytr[idx])
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/creditcard.csv"))
    p.add_argument("--split-file", type=Path, default=Path("data/split_manifest.csv"))
    p.add_argument("--out", type=Path, default=Path("results/serial.csv"))
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    df = pd.read_csv(a.data)
    manifest = pd.read_csv(a.split_file).set_index("row_id")["split"]
    split = manifest.reindex(df.index)
    train, test = df[split == "train"], df[split == "test"]
    rows = run(train, test, a.seed)
    res = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out, index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
