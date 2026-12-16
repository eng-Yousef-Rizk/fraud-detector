"""Baseline model: logistic regression without imbalance handling.

This is the reference point for the project. Any class weighting, resampling,
or threshold tuning must be compared against this model under the same data
split and evaluation protocol.
"""

from __future__ import annotations

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.sql import DataFrame

from src.distributed.data.preprocessing import (
    FEATURE_COLUMNS,
    LABEL_COLUMN,
    build_feature_pipeline,
)

FEATURES_COLUMN = "features"
PREDICTION_COLUMN = "prediction"
PROBABILITY_COLUMN = "probability"
RAW_PREDICTION_COLUMN = "rawPrediction"

# A small L2 penalty keeps the baseline stable without materially changing its
# behaviour on standardised features.
DEFAULT_REG_PARAM = 1e-6
DEFAULT_MAX_ITER = 100


def build_baseline_pipeline(
    *,
    reg_param: float = DEFAULT_REG_PARAM,
    max_iter: int = DEFAULT_MAX_ITER,
    elastic_net_param: float = 0.0,
) -> Pipeline:
    """Return a feature pipeline plus an unweighted logistic regression.

    Args:
        reg_param: L2 regularisation strength.
        max_iter: Maximum number of optimizer iterations.
        elastic_net_param: 0.0 for pure L2, 1.0 for pure L1.
    """
    feature_pipeline = build_feature_pipeline()
    classifier = LogisticRegression(
        featuresCol=FEATURES_COLUMN,
        labelCol=LABEL_COLUMN,
        predictionCol=PREDICTION_COLUMN,
        probabilityCol=PROBABILITY_COLUMN,
        rawPredictionCol=RAW_PREDICTION_COLUMN,
        regParam=reg_param,
        elasticNetParam=elastic_net_param,
        maxIter=max_iter,
    )
    return Pipeline(stages=[*feature_pipeline.getStages(), classifier])


def train_baseline(
    train_df: DataFrame,
    *,
    reg_param: float = DEFAULT_REG_PARAM,
    max_iter: int = DEFAULT_MAX_ITER,
    elastic_net_param: float = 0.0,
) -> PipelineModel:
    """Fit the baseline pipeline on ``train_df`` and return the fitted model."""
    pipeline = build_baseline_pipeline(
        reg_param=reg_param,
        max_iter=max_iter,
        elastic_net_param=elastic_net_param,
    )
    return pipeline.fit(train_df)
