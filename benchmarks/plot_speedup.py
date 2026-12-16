#!/usr/bin/env python3
"""Create docs/speedup.png and benchmarks/summary.csv from measured runs."""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_WORKERS = (1, 2, 4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot measured Spark speedup.")
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "benchmarks" / "results.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs" / "speedup.png",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "benchmarks" / "summary.csv",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"Benchmark CSV not found: {args.input}")

    with args.input.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    successful = [
        row for row in rows
        if row.get("status") == "success" and row.get("execution_time_seconds")
    ]

    medians: dict[int, float] = {}
    means: dict[int, float] = {}
    run_counts: dict[int, int] = {}

    for workers in EXPECTED_WORKERS:
        times = [
            float(row["execution_time_seconds"])
            for row in successful
            if int(row["workers"]) == workers
        ]
        run_counts[workers] = len(times)
        if len(times) != 3:
            raise ValueError(
                f"Expected exactly 3 successful runs for {workers} worker(s); "
                f"found {len(times)}. Complete the benchmark before plotting."
            )
        medians[workers] = statistics.median(times)
        means[workers] = statistics.mean(times)

    baseline = medians[1]
    speedups = {workers: baseline / medians[workers] for workers in EXPECTED_WORKERS}
    efficiencies = {
        workers: speedups[workers] / workers
        for workers in EXPECTED_WORKERS
    }

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with args.summary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "workers",
                "successful_runs",
                "mean_time_seconds",
                "median_time_seconds",
                "speedup",
                "parallel_efficiency",
            ]
        )
        for workers in EXPECTED_WORKERS:
            writer.writerow(
                [
                    workers,
                    run_counts[workers],
                    f"{means[workers]:.6f}",
                    f"{medians[workers]:.6f}",
                    f"{speedups[workers]:.6f}",
                    f"{efficiencies[workers]:.6f}",
                ]
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    x_values = list(EXPECTED_WORKERS)
    y_values = [speedups[w] for w in EXPECTED_WORKERS]
    ideal_values = list(EXPECTED_WORKERS)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    bars = ax.bar(x_values, y_values, width=0.55, label="Measured speedup")
    ax.plot(
        x_values,
        ideal_values,
        linestyle="--",
        marker="o",
        linewidth=1.5,
        label="Ideal linear speedup",
    )

    for bar, workers in zip(bars, EXPECTED_WORKERS):
        ax.annotate(
            f"{speedups[workers]:.2f}x\n{medians[workers]:.1f}s median",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_title("Spark MLlib End-to-End Scaling (Median of 3 Runs)")
    ax.set_xlabel("Number of Spark Workers")
    ax.set_ylabel("Speedup relative to 1 worker")
    ax.set_xticks(x_values, [str(value) for value in x_values])
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Speedup chart saved to: {args.output}")
    print(f"Summary table saved to: {args.summary}")
    for workers in EXPECTED_WORKERS:
        print(
            f"{workers} worker(s): median={medians[workers]:.3f}s, "
            f"speedup={speedups[workers]:.3f}x, "
            f"efficiency={efficiencies[workers] * 100:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
