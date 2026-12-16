"""Class-weighted logistic regression for imbalanced fraud detection.

Computes balanced inverse class frequency weights strictly from the training
split and passes them via ``weightCol`` to Spark MLlib's ``LogisticRegression``.
"""

from __future__ import annotations

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.distributed.data.preprocessing import LABEL_COLUMN, build_feature_pipeline
from src.distributed.models.baseline import (
    DEFAULT_MAX_ITER,
    DEFAULT_REG_PARAM,
    FEATURES_COLUMN,
    PREDICTION_COLUMN,
    PROBABILITY_COLUMN,
    RAW_PREDICTION_COLUMN,
)

WEIGHT_COLUMN = "classWeight"


def compute_class_weights(
    train_df: DataFrame,
    *,
    label_column: str = LABEL_COLUMN,
) -> dict[int, float]:
    """Compute balanced inverse class frequency weights on ``train_df`` only.

    Uses ``weight_c = total / (2 * count_c)``, matching the protocol in
    ``docs/experiment_design.md`` and ``class_weight='balanced'``.
    """
    rows = train_df.groupBy(label_column).count().collect()
    counts = {int(row[label_column]): int(row["count"]) for row in rows}

    neg_count = counts.get(0, 0)
    pos_count = counts.get(1, 0)
    if neg_count <= 0 or pos_count <= 0:
        raise ValueError(
            f"Both classes (0 and 1) must be present in training data; got {counts}"
        )

    total = neg_count + pos_count
    return {
        0: float(total / (2.0 * neg_count)),
        1: float(total / (2.0 * pos_count)),
    }


def add_class_weights(
    train_df: DataFrame,
    *,
    label_column: str = LABEL_COLUMN,
    weight_column: str = WEIGHT_COLUMN,
) -> tuple[DataFrame, dict[int, float]]:
    """Attach a ``weight_column`` to ``train_df`` from training class counts."""
    weights = compute_class_weights(train_df, label_column=label_column)
    weighted_df = train_df.withColumn(
        weight_column,
        F.when(F.col(label_column) == 1, F.lit(weights[1]))
        .otherwise(F.lit(weights[0]))
        .cast("double"),
    )
    return weighted_df, weights


def build_weighted_pipeline(
    *,
    weight_column: str = WEIGHT_COLUMN,
    reg_param: float = DEFAULT_REG_PARAM,
    max_iter: int = DEFAULT_MAX_ITER,
    elastic_net_param: float = 0.0,
) -> Pipeline:
    """Return a feature pipeline plus a class-weighted logistic regression."""
    feature_pipeline = build_feature_pipeline()
    classifier = LogisticRegression(
        featuresCol=FEATURES_COLUMN,
        labelCol=LABEL_COLUMN,
        predictionCol=PREDICTION_COLUMN,
        probabilityCol=PROBABILITY_COLUMN,
        rawPredictionCol=RAW_PREDICTION_COLUMN,
        weightCol=weight_column,
        regParam=reg_param,
        elasticNetParam=elastic_net_param,
        maxIter=max_iter,
    )
    return Pipeline(stages=[*feature_pipeline.getStages(), classifier])


def train_weighted(
    train_df: DataFrame,
    *,
    weight_column: str = WEIGHT_COLUMN,
    reg_param: float = DEFAULT_REG_PARAM,
    max_iter: int = DEFAULT_MAX_ITER,
    elastic_net_param: float = 0.0,
) -> tuple[PipelineModel, dict[int, float]]:
    """Compute class weights on ``train_df``, fit the pipeline, and return both."""
    weighted_df, weights = add_class_weights(
        train_df,
        weight_column=weight_column,
    )
    pipeline = build_weighted_pipeline(
        weight_column=weight_column,
        reg_param=reg_param,
        max_iter=max_iter,
        elastic_net_param=elastic_net_param,
    )
    return pipeline.fit(weighted_df), weights
