"""Evaluation metrics for binary fraud classifiers.

Spark's ``BinaryClassificationEvaluator`` provides ROC-AUC and PR-AUC. The
confusion-matrix-derived metrics are computed from the grouped label/prediction
counts so no extra dependency (for example scikit-learn) is required.
"""

from __future__ import annotations

from typing import TypedDict

from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.distributed.data.preprocessing import LABEL_COLUMN

PREDICTION_COLUMN = "prediction"
RAW_PREDICTION_COLUMN = "rawPrediction"


class ConfusionCounts(TypedDict):
    """Confusion matrix cells for a binary classifier."""

    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int


class BinaryMetrics(ConfusionCounts):
    """Metrics reported for every experiment."""

    roc_auc: float
    pr_auc: float
    accuracy: float
    precision: float
    recall: float
    f1: float


def confusion_counts(
    predictions: DataFrame,
    *,
    label_column: str = LABEL_COLUMN,
    prediction_column: str = PREDICTION_COLUMN,
) -> ConfusionCounts:
    """Count true/false positives and negatives."""
    rows = predictions.groupBy(label_column, prediction_column).count().collect()

    counts = {
        "true_negatives": 0,
        "false_positives": 0,
        "false_negatives": 0,
        "true_positives": 0,
    }
    for row in rows:
        label = int(row[label_column])
        prediction = int(row[prediction_column])
        count = int(row["count"])
        if label == 0:
            key = "true_negatives" if prediction == 0 else "false_positives"
        else:
            key = "false_negatives" if prediction == 0 else "true_positives"
        counts[key] += count
    return counts  # type: ignore[return-value]


def evaluate_binary_classifier(
    predictions: DataFrame,
    *,
    label_column: str = LABEL_COLUMN,
    prediction_column: str = PREDICTION_COLUMN,
    raw_prediction_column: str = RAW_PREDICTION_COLUMN,
) -> BinaryMetrics:
    """Compute ranking metrics and threshold-based metrics.

    PR-AUC is the primary metric because fraudulent transactions are rare;
    ROC-AUC is reported for comparability with published work.
    """
    evaluator = BinaryClassificationEvaluator(
        labelCol=label_column,
        rawPredictionCol=raw_prediction_column,
    )
    roc_auc = evaluator.setMetricName("areaUnderROC").evaluate(predictions)
    pr_auc = evaluator.setMetricName("areaUnderPR").evaluate(predictions)

    counts = confusion_counts(
        predictions,
        label_column=label_column,
        prediction_column=prediction_column,
    )
    tn = counts["true_negatives"]
    fp = counts["false_positives"]
    fn = counts["false_negatives"]
    tp = counts["true_positives"]

    total = tn + fp + fn + tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    accuracy = (tp + tn) / total if total else 0.0

    return {
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        **counts,
    }


def positive_rate(
    predictions: DataFrame, *, prediction_column: str = PREDICTION_COLUMN
) -> float:
    """Fraction of rows predicted as fraud (useful for threshold sanity checks)."""
    row = predictions.agg(
        F.avg(F.col(prediction_column).cast("double")).alias("positive_rate")
    ).first()
    return float(row["positive_rate"]) if row else 0.0
