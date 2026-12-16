#!/usr/bin/env python3
"""Check Spark pipeline correctness against a single-worker Spark reference.

The current repository does not contain the src/serial or src/distributed
packages mentioned in README.md. This test therefore compares the existing
PySpark baseline on local[1] with the same baseline on the Spark standalone
cluster. It uses the real Kaggle dataset and the project's fixed split seed.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pyspark.sql import SparkSession  # noqa: E402

from src.data.preprocessing import (  # noqa: E402
    FEATURE_COLUMNS,
    LABEL_COLUMN,
    clean_transactions,
    load_transactions,
    split_transactions,
)
from src.evaluation.metrics import evaluate_binary_classifier  # noqa: E402
from src.models.baseline import DEFAULT_MAX_ITER, DEFAULT_REG_PARAM, train_baseline  # noqa: E402

FLOAT_METRICS = (
    "precision",
    "recall",
    "f1",
    "pr_auc",
    "roc_auc",
    "accuracy",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the Spark fraud pipeline and optionally compare it with "
            "a single-worker reference JSON."
        )
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=REPO_ROOT / "data" / "creditcard.csv",
        help="Path to the Kaggle creditcard.csv file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "results" / "correctness_current.json",
        help="Where to write this run's correctness report.",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Optional JSON report created by a local[1] reference run.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--partitions", type=int, default=8)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--reg-param", type=float, default=DEFAULT_REG_PARAM)
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    return parser.parse_args()


def class_counts(df: Any) -> dict[str, int]:
    counts = {
        int(row[LABEL_COLUMN]): int(row["count"])
        for row in df.groupBy(LABEL_COLUMN).count().collect()
    }
    legit = counts.get(0, 0)
    fraud = counts.get(1, 0)
    return {"rows": legit + fraud, "legit": legit, "fraud": fraud}


def build_report(spark: SparkSession, args: argparse.Namespace) -> dict[str, Any]:
    raw_df = load_transactions(spark, args.data_path)
    cleaned_df = clean_transactions(raw_df)

    # Use a fixed hash partitioning key so local and cluster runs use the same
    # number of partitions and the same data split protocol.
    cleaned_df = cleaned_df.repartition(
        args.partitions, *FEATURE_COLUMNS, LABEL_COLUMN
    ).cache()
    cleaned_df.count()

    train_df, validation_df, test_df = split_transactions(
        cleaned_df,
        seed=args.seed,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
    )
    train_df = train_df.cache()
    test_df = test_df.cache()

    train_counts = class_counts(train_df)
    validation_counts = class_counts(validation_df)
    test_counts = class_counts(test_df)

    if train_counts["fraud"] == 0 or train_counts["legit"] == 0:
        raise AssertionError(f"Training split must contain both classes: {train_counts}")
    if test_counts["fraud"] == 0 or test_counts["legit"] == 0:
        raise AssertionError(f"Test split must contain both classes: {test_counts}")

    model = train_baseline(
        train_df,
        reg_param=args.reg_param,
        max_iter=args.max_iter,
    )
    predictions = model.transform(test_df).cache()
    prediction_rows = predictions.count()

    if prediction_rows != test_counts["rows"]:
        raise AssertionError(
            f"Prediction row count {prediction_rows} != test row count {test_counts['rows']}"
        )

    predicted_values = {
        int(row["prediction"])
        for row in predictions.select("prediction").distinct().collect()
    }
    if not predicted_values.issubset({0, 1}):
        raise AssertionError(f"Predictions must be binary, got: {predicted_values}")

    metrics = evaluate_binary_classifier(predictions)
    confusion = {
        "tn": int(metrics["true_negatives"]),
        "fp": int(metrics["false_positives"]),
        "fn": int(metrics["false_negatives"]),
        "tp": int(metrics["true_positives"]),
    }
    if sum(confusion.values()) != test_counts["rows"]:
        raise AssertionError(
            "Confusion-matrix total does not equal the number of test rows: "
            f"{confusion} vs {test_counts['rows']}"
        )

    metric_values = {name: float(metrics[name]) for name in FLOAT_METRICS}
    for name, value in metric_values.items():
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise AssertionError(f"Metric {name} is outside [0, 1]: {value}")

    report = {
        "status": "PASS",
        "execution_mode": (
            "single-worker-reference"
            if spark.sparkContext.master.startswith("local")
            else "distributed-spark"
        ),
        "spark_master": spark.sparkContext.master,
        "spark_version": spark.version,
        "python_version": platform.python_version(),
        "seed": args.seed,
        "partitions": args.partitions,
        "hyperparameters": {
            "model": "LogisticRegression",
            "reg_param": args.reg_param,
            "max_iter": args.max_iter,
            "decision_threshold": 0.5,
        },
        "split_counts": {
            "train": train_counts,
            "validation": validation_counts,
            "test": test_counts,
        },
        "predicted_fraud_count": confusion["tp"] + confusion["fp"],
        "predicted_legitimate_count": confusion["tn"] + confusion["fn"],
        "confusion_matrix": confusion,
        "metrics": metric_values,
    }

    predictions.unpersist()
    train_df.unpersist()
    test_df.unpersist()
    cleaned_df.unpersist()
    return report


def compare_with_reference(
    reference: dict[str, Any],
    current: dict[str, Any],
    tolerance: float,
) -> list[str]:
    checks: list[str] = []

    if reference["seed"] != current["seed"]:
        raise AssertionError("The reference and current runs use different seeds.")
    if reference["partitions"] != current["partitions"]:
        raise AssertionError("The reference and current runs use different partition counts.")
    if reference["split_counts"] != current["split_counts"]:
        raise AssertionError(
            "The train/validation/test class counts differ between runs.\n"
            f"Reference: {reference['split_counts']}\n"
            f"Current:   {current['split_counts']}"
        )
    checks.append("Train/validation/test split counts match.")

    if reference["predicted_fraud_count"] != current["predicted_fraud_count"]:
        raise AssertionError(
            "Predicted fraud counts differ: "
            f"reference={reference['predicted_fraud_count']}, "
            f"current={current['predicted_fraud_count']}"
        )
    checks.append("Predicted fraud count matches exactly.")

    for metric_name in FLOAT_METRICS:
        expected = float(reference["metrics"][metric_name])
        actual = float(current["metrics"][metric_name])
        difference = abs(expected - actual)
        if difference > tolerance:
            raise AssertionError(
                f"{metric_name} differs by {difference:.8g}, "
                f"which exceeds tolerance {tolerance:.8g} "
                f"(reference={expected:.8f}, current={actual:.8f})."
            )
    checks.append(f"All six evaluation metrics are within absolute tolerance {tolerance:g}.")
    return checks


def main() -> int:
    args = parse_args()
    if args.partitions < 1:
        raise ValueError("--partitions must be at least 1.")
    if args.tolerance < 0:
        raise ValueError("--tolerance cannot be negative.")
    if not args.data_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {args.data_path}\n"
            "Download creditcard.csv from Kaggle and place it in data/."
        )

    spark = (
        SparkSession.builder
        .appName("fraud-detector-correctness-check")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    try:
        report = build_report(spark, args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Correctness report saved to: {args.output}")

        if args.reference:
            if not args.reference.is_file():
                raise FileNotFoundError(f"Reference report not found: {args.reference}")
            reference = json.loads(args.reference.read_text(encoding="utf-8"))
            checks = compare_with_reference(reference, report, args.tolerance)
            for check in checks:
                print(f"[PASS] {check}")
            print("[PASS] Single-worker and distributed Spark results agree.")
        else:
            print("[PASS] Dataset schema, split classes, predictions, and metrics are valid.")
            print(
                "Reference comparison was skipped. Supply --reference to compare "
                "this run with a local[1] report."
            )
        return 0
    finally:
        spark.stop()


if __name__ == "__main__":
    raise SystemExit(main())
