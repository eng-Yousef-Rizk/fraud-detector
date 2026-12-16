"""Build the small committed sample (< 5 MB): all frauds + a random legit subset.

Usage:
    python3 data/make_sample.py --data data/creditcard.csv --out data/sample/creditcard_sample.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/creditcard.csv"))
    p.add_argument("--out", type=Path, default=Path("data/sample/creditcard_sample.csv"))
    p.add_argument("--legit", type=int, default=4508)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    df = pd.read_csv(a.data)
    fraud = df[df["Class"] == 1]
    legit = df[df["Class"] == 0].sample(n=a.legit, random_state=a.seed)
    sample = pd.concat([fraud, legit]).sort_index()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(a.out, index=False)
    size_mb = a.out.stat().st_size / 1e6
    print(f"wrote {a.out}: {len(sample)} rows ({len(fraud)} fraud), {size_mb:.2f} MB")
    if size_mb >= 5:
        raise SystemExit("sample must be < 5 MB")


if __name__ == "__main__":
    main()
