"""Run the three core Spark MLlib imbalance experiments on a Spark cluster.

Compares under the identical seeded data split and evaluation protocol:
1. Baseline (unweighted logistic regression)
2. Class Weights (inverse class frequency weights via ``weightCol``)
3. Random Undersampling (majority class downsampled on training split only)

Saves comparison results to ``results/experiments_comparison.csv`` and
``results/experiments_comparison.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pyspark import SparkConf  # noqa: E402
from pyspark.ml import PipelineModel  # noqa: E402
from pyspark.sql import DataFrame, SparkSession  # noqa: E402

from src.distributed.data.preprocessing import (  # noqa: E402
    LABEL_COLUMN,
    build_feature_pipeline,
    clean_transactions,
    load_transactions,
    split_from_manifest,
    split_transactions,
)
from src.distributed.evaluation.metrics import (  # noqa: E402
    confusion_counts,
    evaluate_binary_classifier,
    positive_rate,
)
from src.distributed.models.baseline import (  # noqa: E402
    DEFAULT_MAX_ITER,
    DEFAULT_REG_PARAM,
    train_baseline,
)
from src.distributed.models.class_weights import (  # noqa: E402
    add_class_weights,
    build_weighted_pipeline,
)
from src.distributed.models.undersampling import (  # noqa: E402
    build_undersampled_classifier,
    calibrate_undersampled_probabilities,
    undersample_majority,
)

CSV_COLUMNS = [
    "experiment",
    "strategy",
    "precision",
    "recall",
    "f1",
    "pr_auc",
    "roc_auc",
    "accuracy",
    "positive_prediction_rate",
    "training_time_seconds",
    "tp",
    "fp",
    "tn",
    "fn",
    "train_rows",
    "train_fraud",
    "train_legit",
    "test_rows",
    "test_fraud",
    "test_legit",
]


def _class_counts(df: DataFrame, label_column: str = LABEL_COLUMN) -> dict[int, int]:
    rows = df.groupBy(label_column).count().collect()
    counts = {int(row[label_column]): int(row["count"]) for row in rows}
    return {
        0: counts.get(0, 0),
        1: counts.get(1, 0),
    }


def _git_commit_hash() -> str | None:
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return output.strip() or None
    except Exception:
        return None


def _metrics_from_counts(counts: dict[str, int]) -> dict[str, float]:
    tn = counts["true_negatives"]
    fp = counts["false_positives"]
    fn = counts["false_negatives"]
    tp = counts["true_positives"]
    total = tn + fp + fn + tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    accuracy = (tp + tn) / total if total else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
    }


def _evaluate_model(
    *,
    experiment: str,
    strategy: str,
    model: PipelineModel,
    test_df: DataFrame,
    test_counts: dict[int, int],
    train_counts: dict[int, int],
    fit_seconds: float,
    timing_scope: str,
    extra: dict[str, Any] | None = None,
    dal_pozzolo_beta: float | None = None,
) -> dict[str, Any]:
    predictions = model.transform(test_df).cache()
    metrics = evaluate_binary_classifier(predictions)
    pos_rate = positive_rate(predictions)

    record: dict[str, Any] = {
        "experiment": experiment,
        "strategy": strategy,
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "pr_auc": metrics["pr_auc"],
        "roc_auc": metrics["roc_auc"],
        "accuracy": metrics["accuracy"],
        "positive_prediction_rate": pos_rate,
        "training_time_seconds": float(fit_seconds),
        "tp": metrics["true_positives"],
        "fp": metrics["false_positives"],
        "tn": metrics["true_negatives"],
        "fn": metrics["false_negatives"],
        "train_rows": train_counts[0] + train_counts[1],
        "train_fraud": train_counts[1],
        "train_legit": train_counts[0],
        "test_rows": test_counts[0] + test_counts[1],
        "test_fraud": test_counts[1],
        "test_legit": test_counts[0],
        "timing_scope": timing_scope,
    }
    if extra:
        record.update(extra)

    if dal_pozzolo_beta is not None:
        calibrated_df = calibrate_undersampled_probabilities(
            predictions,
            beta=dal_pozzolo_beta,
            threshold=0.5,
        )
        cal_counts = confusion_counts(
            calibrated_df,
            prediction_column="calibrated_prediction",
        )
        cal_rates = _metrics_from_counts(cal_counts)
        cal_pos_rate = positive_rate(
            calibrated_df,
            prediction_column="calibrated_prediction",
        )
        record["dal_pozzolo_calibration"] = {
            "reference": "Dal Pozzolo et al. (2015)",
            "beta": dal_pozzolo_beta,
            "threshold": 0.5,
            "note": (
                "PR-AUC and ROC-AUC are invariant under monotonic prior "
                "calibration; threshold-dependent metrics reflect p >= 0.5 "
                "after prior correction."
            ),
            "pr_auc": metrics["pr_auc"],
            "roc_auc": metrics["roc_auc"],
            **cal_rates,
            "positive_prediction_rate": cal_pos_rate,
            "tp": cal_counts["true_positives"],
            "fp": cal_counts["false_positives"],
            "tn": cal_counts["true_negatives"],
            "fn": cal_counts["false_negatives"],
        }

    predictions.unpersist()
    return record


def _build_spark_session(app_name: str, master: str | None) -> SparkSession:
    builder = SparkSession.builder.appName(app_name)
    if master:
        builder = builder.master(master)
    builder = SparkSession.builder.appName(app_name)
    if master:
        builder = builder.master(master)

    spark = builder.config("spark.ui.showConsoleProgress", "false").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def _print_summary(records: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 96)
    print("SPARK MLLIB IMBALANCE EXPERIMENTS COMPARISON (TEST SET)")
    print("=" * 96)
    header = (
        f"{'Experiment':<22} {'Precision':>10} {'Recall':>8} {'F1':>8} "
        f"{'PR-AUC':>8} {'ROC-AUC':>8} {'Fit(s)':>8} {'TP':>5} {'FP':>6} {'FN':>5} {'TN':>7}"
    )
    print(header)
    print("-" * 96)
    for row in records:
        print(
            f"{row['experiment']:<22} "
            f"{row['precision']:>10.4f} "
            f"{row['recall']:>8.4f} "
            f"{row['f1']:>8.4f} "
            f"{row['pr_auc']:>8.4f} "
            f"{row['roc_auc']:>8.4f} "
            f"{row['training_time_seconds']:>8.4f} "
            f"{row['tp']:>5d} "
            f"{row['fp']:>6d} "
            f"{row['fn']:>5d} "
            f"{row['tn']:>7d}"
        )
    print("=" * 96)

    for row in records:
        cal = row.get("dal_pozzolo_calibration")
        if cal:
            print(
                "\n[Dal Pozzolo et al., 2015 Prior Calibration @ threshold=0.5 "
                f"for {row['experiment']} (beta={cal['beta']:.6f})]"
            )
            print(
                f"  Precision={cal['precision']:.4f} | Recall={cal['recall']:.4f} | "
                f"F1={cal['f1']:.4f} | PR-AUC={cal['pr_auc']:.4f} | "
                f"TP={cal['tp']} FP={cal['fp']} FN={cal['fn']} TN={cal['tn']}"
            )


def _write_results(
    results_dir: Path,
    records: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> tuple[Path, Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "experiments_comparison.csv"
    json_path = results_dir / "experiments_comparison.json"

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in records:
            writer.writerow({col: row[col] for col in CSV_COLUMNS})

    payload = {
        "metadata": metadata,
        "experiments": records,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return csv_path, json_path


def run_experiments(args: argparse.Namespace) -> tuple[Path, Path]:
    spark = _build_spark_session(args.app_name, args.master)
    try:
        raw_df = load_transactions(spark, args.data_path)
        cleaned_df = clean_transactions(raw_df)
        if args.split_file:
            # Shared 80/20 stratified split (same rows as the scikit-learn run).
            train_df, test_df = split_from_manifest(cleaned_df, args.split_file)
            validation_df = test_df.limit(0)  # no validation set in manifest mode
        else:
            train_df, validation_df, test_df = split_transactions(
                cleaned_df,
                seed=args.seed,
                train_fraction=args.train_fraction,
                validation_fraction=args.validation_fraction,
            )

        # Materialize train and test splits before timing .fit() so lazy CSV
        # parsing and splitting are excluded from model training times.
        train_df = train_df.cache()
        test_df = test_df.cache()
        train_counts = _class_counts(train_df)
        validation_counts = _class_counts(validation_df)
        test_counts = _class_counts(test_df)

        if train_counts[0] == 0 or train_counts[1] == 0:
            raise ValueError(f"Training split missing a class: {train_counts}")
        if test_counts[0] == 0 or test_counts[1] == 0:
            raise ValueError(f"Test split missing a class: {test_counts}")

        print(
            "Dataset split summary (seed="
            f"{args.seed}): "
            f"train={train_counts[0] + train_counts[1]:,} (fraud={train_counts[1]}), "
            f"val={validation_counts[0] + validation_counts[1]:,} (fraud={validation_counts[1]}), "
            f"test={test_counts[0] + test_counts[1]:,} (fraud={test_counts[1]})"
        )

        records: list[dict[str, Any]] = []

        # 1. Baseline (No imbalance handling)
        print("\n[1/3] Running Baseline (No Handling)...")
        t0 = time.perf_counter()
        baseline_model = train_baseline(
            train_df,
            reg_param=args.reg_param,
            max_iter=args.max_iter,
        )
        baseline_fit_s = time.perf_counter() - t0
        records.append(
            _evaluate_model(
                experiment="baseline",
                strategy="Unweighted Logistic Regression (no imbalance handling)",
                model=baseline_model,
                test_df=test_df,
                test_counts=test_counts,
                train_counts=train_counts,
                fit_seconds=baseline_fit_s,
                timing_scope="Pipeline.fit(train_df)",
            )
        )

        # 2. Class Weights (train split only)
        print("[2/3] Running Class Weights...")
        weighted_train_df, class_weights = add_class_weights(train_df)
        weighted_train_df = weighted_train_df.cache()
        weighted_train_df.count()
        weighted_pipeline = build_weighted_pipeline(
            reg_param=args.reg_param,
            max_iter=args.max_iter,
        )
        t0 = time.perf_counter()
        weighted_model = weighted_pipeline.fit(weighted_train_df)
        weighted_fit_s = time.perf_counter() - t0
        weighted_train_df.unpersist()
        records.append(
            _evaluate_model(
                experiment="class_weights",
                strategy="Balanced Inverse Class Frequency Weights (weightCol)",
                model=weighted_model,
                test_df=test_df,
                test_counts=test_counts,
                train_counts=train_counts,
                fit_seconds=weighted_fit_s,
                timing_scope="Pipeline.fit(weighted_train_df)",
                extra={
                    "class_weights": {
                        "0": class_weights[0],
                        "1": class_weights[1],
                    }
                },
            )
        )

        # 3. Random Undersampling (train split only)
        print("[3/3] Running Random Undersampling...")
        # Fit feature scaler on full train_df so feature scaling matches Exp 1 & 2
        # without leaking test data or distorting scaler statistics.
        feature_model = build_feature_pipeline().fit(train_df)
        undersampled_train_df, us_stats = undersample_majority(
            train_df,
            seed=args.seed,
            majority_to_minority_ratio=args.undersample_ratio,
        )
        undersampled_features_df = feature_model.transform(undersampled_train_df).cache()
        undersampled_features_df.count()
        us_classifier = build_undersampled_classifier(
            reg_param=args.reg_param,
            max_iter=args.max_iter,
        )
        t0 = time.perf_counter()
        us_lr_model = us_classifier.fit(undersampled_features_df)
        us_fit_s = time.perf_counter() - t0
        undersampled_features_df.unpersist()
        undersampled_model = PipelineModel(stages=[*feature_model.stages, us_lr_model])

        us_train_counts = {
            0: us_stats["sampled_train_legit"],
            1: us_stats["sampled_train_fraud"],
        }
        records.append(
            _evaluate_model(
                experiment="random_undersampling",
                strategy=(
                    "Random Undersampling on training split only "
                    f"(ratio {args.undersample_ratio:g}:1)"
                ),
                model=undersampled_model,
                test_df=test_df,
                test_counts=test_counts,
                train_counts=us_train_counts,
                fit_seconds=us_fit_s,
                timing_scope="LogisticRegression.fit(undersampled_features_df)",
                extra={"undersampling_stats": us_stats},
                dal_pozzolo_beta=us_stats["beta"],
            )
        )

        train_df.unpersist()
        test_df.unpersist()

        metadata = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": _git_commit_hash(),
            "spark_version": spark.version,
            "spark_master": spark.sparkContext.master,
            "python_version": platform.python_version(),
            "data_path": str(args.data_path),
            "seed": args.seed,
            "split_file": str(args.split_file) if args.split_file else None,
            "resampling_applied_after_split": True,
            "split_fractions": {
                "train": args.train_fraction,
                "validation": args.validation_fraction,
                "test": round(1.0 - args.train_fraction - args.validation_fraction, 6),
            },
            "split_counts": {
                "train": {
                    "rows": train_counts[0] + train_counts[1],
                    "fraud": train_counts[1],
                    "legit": train_counts[0],
                },
                "validation": {
                    "rows": validation_counts[0] + validation_counts[1],
                    "fraud": validation_counts[1],
                    "legit": validation_counts[0],
                },
                "test": {
                    "rows": test_counts[0] + test_counts[1],
                    "fraud": test_counts[1],
                    "legit": test_counts[0],
                },
            },
            "hyperparameters": {
                "model": "LogisticRegression",
                "reg_param": args.reg_param,
                "max_iter": args.max_iter,
                "elastic_net_param": 0.0,
                "decision_threshold": 0.5,
                "undersample_ratio": args.undersample_ratio,
            },
        }

        csv_path, json_path = _write_results(args.results_dir, records, metadata)
        _print_summary(records)
        print(f"\nSaved CSV results to:  {csv_path}")
        print(f"Saved JSON results to: {json_path}")
        return csv_path, json_path
    finally:
        spark.stop()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run baseline, class-weighted, and undersampled Spark MLlib fraud experiments."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=REPO_ROOT / "data" / "creditcard.csv",
        help="Path to creditcard.csv (default: <repo>/data/creditcard.csv)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="Directory for comparison outputs (default: <repo>/results)",
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=None,
        help="Shared train/test manifest (row_id,split). Overrides the random 70/15/15 split.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--reg-param", type=float, default=DEFAULT_REG_PARAM)
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    parser.add_argument(
        "--undersample-ratio",
        type=float,
        default=1.0,
        help="Majority:minority ratio for random undersampling (default: 1.0)",
    )
    parser.add_argument(
        "--master",
        type=str,
        default=None,
        help="Optional Spark master URL override (normally supplied by spark-submit)",
    )
    parser.add_argument(
        "--app-name",
        type=str,
        default="fraud-detector-experiments",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_experiments(parse_args())
