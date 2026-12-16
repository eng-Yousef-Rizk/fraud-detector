"""Random undersampling logistic regression and probability calibration.

Downsamples the majority (legitimate) class on the training split only while
keeping all fraud rows. Includes the Dal Pozzolo et al. (2015) prior-correction
adjustment for probabilities learned under undersampling.
"""

from __future__ import annotations

from typing import TypedDict

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.functions import vector_to_array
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


class UndersamplingStats(TypedDict):
    """Composition and sampling rate of the undersampled training set."""

    original_train_rows: int
    original_train_fraud: int
    original_train_legit: int
    sampled_train_rows: int
    sampled_train_fraud: int
    sampled_train_legit: int
    majority_to_minority_ratio: float
    beta: float


def undersample_majority(
    train_df: DataFrame,
    *,
    seed: int = 42,
    majority_to_minority_ratio: float = 1.0,
    label_column: str = LABEL_COLUMN,
    exact: bool = True,
) -> tuple[DataFrame, UndersamplingStats]:
    """Randomly undersample class 0 in ``train_df`` to match class 1 ratio.

    Must be called on the training split only so validation and test splits
    preserve the real-world class distribution.
    """
    if majority_to_minority_ratio <= 0:
        raise ValueError("majority_to_minority_ratio must be positive")

    rows = train_df.groupBy(label_column).count().collect()
    counts = {int(row[label_column]): int(row["count"]) for row in rows}

    n_legit = counts.get(0, 0)
    n_fraud = counts.get(1, 0)
    if n_legit <= 0 or n_fraud <= 0:
        raise ValueError(
            f"Both classes (0 and 1) must be present in training data; got {counts}"
        )

    target_legit = min(n_legit, max(1, int(round(n_fraud * majority_to_minority_ratio))))
    fraud_df = train_df.filter(F.col(label_column) == 1)
    legit_df = train_df.filter(F.col(label_column) == 0)

    if target_legit >= n_legit:
        sampled_legit = legit_df
        sampled_legit_count = n_legit
    elif exact:
        # Oversample slightly in a single distributed pass, then trim to exact count
        # so we avoid globally sorting all majority rows while guaranteeing balance.
        oversample_fraction = min(1.0, (target_legit * 1.25 + 50.0) / n_legit)
        candidate_legit = legit_df.sample(
            withReplacement=False,
            fraction=oversample_fraction,
            seed=seed,
        )
        sampled_legit = candidate_legit.orderBy(F.rand(seed)).limit(target_legit)
        sampled_legit_count = sampled_legit.count()
        if sampled_legit_count < target_legit:
            sampled_legit = legit_df.orderBy(F.rand(seed)).limit(target_legit)
            sampled_legit_count = sampled_legit.count()
    else:
        sampled_legit = legit_df.sample(
            withReplacement=False,
            fraction=target_legit / n_legit,
            seed=seed,
        )
        sampled_legit_count = sampled_legit.count()

    undersampled_df = fraud_df.unionByName(sampled_legit)
    beta = float(sampled_legit_count / n_legit)

    stats: UndersamplingStats = {
        "original_train_rows": n_legit + n_fraud,
        "original_train_fraud": n_fraud,
        "original_train_legit": n_legit,
        "sampled_train_rows": n_fraud + sampled_legit_count,
        "sampled_train_fraud": n_fraud,
        "sampled_train_legit": sampled_legit_count,
        "majority_to_minority_ratio": float(majority_to_minority_ratio),
        "beta": beta,
    }
    return undersampled_df, stats


def build_undersampled_classifier(
    *,
    reg_param: float = DEFAULT_REG_PARAM,
    max_iter: int = DEFAULT_MAX_ITER,
    elastic_net_param: float = 0.0,
) -> LogisticRegression:
    """Create the logistic regression stage with shared hyperparameters."""
    return LogisticRegression(
        featuresCol=FEATURES_COLUMN,
        labelCol=LABEL_COLUMN,
        predictionCol=PREDICTION_COLUMN,
        probabilityCol=PROBABILITY_COLUMN,
        rawPredictionCol=RAW_PREDICTION_COLUMN,
        regParam=reg_param,
        elasticNetParam=elastic_net_param,
        maxIter=max_iter,
    )


def train_undersampled(
    train_df: DataFrame,
    *,
    seed: int = 42,
    majority_to_minority_ratio: float = 1.0,
    reg_param: float = DEFAULT_REG_PARAM,
    max_iter: int = DEFAULT_MAX_ITER,
    elastic_net_param: float = 0.0,
    scale_on_full_train: bool = True,
    exact: bool = True,
) -> tuple[PipelineModel, UndersamplingStats]:
    """Fit logistic regression on an undersampled copy of ``train_df``.

    When ``scale_on_full_train`` is true (default), ``StandardScaler`` is fit on
    the full ``train_df`` so feature scaling matches the baseline and weighted
    models, while ``LogisticRegression`` fits only on the undersampled rows.
    """
    undersampled_df, stats = undersample_majority(
        train_df,
        seed=seed,
        majority_to_minority_ratio=majority_to_minority_ratio,
        exact=exact,
    )
    classifier = build_undersampled_classifier(
        reg_param=reg_param,
        max_iter=max_iter,
        elastic_net_param=elastic_net_param,
    )

    if scale_on_full_train:
        feature_model = build_feature_pipeline().fit(train_df)
        undersampled_features = feature_model.transform(undersampled_df)
        lr_model = classifier.fit(undersampled_features)
        model = PipelineModel(stages=[*feature_model.stages, lr_model])
    else:
        feature_pipeline = build_feature_pipeline()
        pipeline = Pipeline(stages=[*feature_pipeline.getStages(), classifier])
        model = pipeline.fit(undersampled_df)

    return model, stats


def dal_pozzolo_calibrate_prob(p_s: float, beta: float) -> float:
    """Adjust an undersampled positive probability for the original class prior.

    Applies Dal Pozzolo et al. (2015): ``p = beta * p_s / (beta * p_s - p_s + 1)``,
    where ``beta`` is the fraction of majority-class training rows retained.
    """
    if not 0.0 < beta <= 1.0:
        raise ValueError(f"beta must be in (0, 1], got {beta}")
    denom = beta * p_s - p_s + 1.0
    if denom <= 0.0:
        return 0.0
    return float(min(1.0, max(0.0, (beta * p_s) / denom)))


def calibrate_undersampled_probabilities(
    predictions: DataFrame,
    beta: float,
    *,
    probability_column: str = PROBABILITY_COLUMN,
    calibrated_probability_column: str = "calibrated_probability",
    calibrated_prediction_column: str = "calibrated_prediction",
    threshold: float = 0.5,
) -> DataFrame:
    """Add Dal Pozzolo et al. (2015) calibrated probability and prediction columns."""
    if not 0.0 < beta <= 1.0:
        raise ValueError(f"beta must be in (0, 1], got {beta}")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")

    p_s = vector_to_array(F.col(probability_column)).getItem(1)
    denom = F.lit(beta) * p_s - p_s + F.lit(1.0)
    raw_calibrated = F.when(denom > 0.0, (F.lit(beta) * p_s) / denom).otherwise(
        F.lit(0.0)
    )
    calibrated_p = F.least(F.lit(1.0), F.greatest(F.lit(0.0), raw_calibrated)).cast(
        "double"
    )

    return predictions.withColumn(
        calibrated_probability_column, calibrated_p
    ).withColumn(
        calibrated_prediction_column,
        F.when(F.col(calibrated_probability_column) >= F.lit(threshold), 1.0)
        .otherwise(0.0)
        .cast("double"),
    )
