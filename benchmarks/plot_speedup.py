"""Read benchmarks/results.csv -> median per worker count, speedup, efficiency,
benchmarks/summary.csv and docs/speedup.png.  speedup = T1/TN, efficiency = speedup/N.
Two timings are reported: whole-job wall time and the sum of the 3 model-fit times.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    df = pd.read_csv(ROOT / "benchmarks/results.csv")
    med = df.groupby("workers")[["wall_seconds", "train_seconds_sum"]].median().sort_index()
    for col, short in (("wall_seconds", "wall"), ("train_seconds_sum", "train")):
        med[f"speedup_{short}"] = med[col].iloc[0] / med[col]
        med[f"efficiency_{short}"] = med[f"speedup_{short}"] / med.index.to_series()
    med.round(3).to_csv(ROOT / "benchmarks/summary.csv")
    print(med.round(3).to_string())

    fig, ax = plt.subplots(figsize=(6, 4.2))
    workers = list(med.index)
    ax.plot(workers, workers, "k--", label="ideal (speedup = N)")
    ax.plot(workers, med["speedup_wall"], "o-", label="whole job (wall time)")
    ax.plot(workers, med["speedup_train"], "s-", label="model fitting only")
    ax.set_xticks(workers)
    ax.set_xlabel("number of workers (1 core each)")
    ax.set_ylabel("speedup  T1 / TN  (median of 3 runs)")
    ax.set_title("Spark speedup, Credit Card Fraud (284,807 rows)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    (ROOT / "docs").mkdir(exist_ok=True)
    fig.savefig(ROOT / "docs/speedup.png", dpi=150)
    print("wrote docs/speedup.png and benchmarks/summary.csv")


if __name__ == "__main__":
    main()
