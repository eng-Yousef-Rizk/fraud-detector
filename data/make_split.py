"""Create the shared train/test split used by BOTH the serial and Spark runs.

Output: a manifest CSV with columns ``row_id,split`` (80/20, stratified on
``Class``, seed 42). ``row_id`` is the 0-based row position in the CSV file.

Usage:
    python3 data/make_split.py --data data/creditcard.csv --out data/split_manifest.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/creditcard.csv"))
    p.add_argument("--out", type=Path, default=Path("data/split_manifest.csv"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-size", type=float, default=0.2)
    a = p.parse_args()

    y = pd.read_csv(a.data, usecols=["Class"])["Class"]
    ids = y.index.to_numpy()
    train_ids, test_ids = train_test_split(
        ids, test_size=a.test_size, random_state=a.seed, stratify=y.to_numpy()
    )
    manifest = pd.DataFrame(
        {"row_id": list(train_ids) + list(test_ids),
         "split": ["train"] * len(train_ids) + ["test"] * len(test_ids)}
    ).sort_values("row_id")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(a.out, index=False)
    print(f"wrote {a.out}: train={len(train_ids)} (fraud={int(y.iloc[train_ids].sum())}) "
          f"test={len(test_ids)} (fraud={int(y.iloc[test_ids].sum())})")


if __name__ == "__main__":
    main()
