"""Data loading and preprocessing for the credit card fraud dataset.

The functions in this module are intentionally framework-agnostic with respect
to the modelling approach: every experiment should load and split the data in
the same way so results stay comparable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from pyspark.ml import Pipeline
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import LongType, StructField, StructType

LABEL_COLUMN = "Class"
ROW_ID_COLUMN = "row_id"
SPLIT_COLUMN = "split"
TIME_COLUMN = "Time"
AMOUNT_COLUMN = "Amount"
V_COLUMNS: tuple[str, ...] = tuple(f"V{i}" for i in range(1, 29))
FEATURE_COLUMNS: tuple[str, ...] = (TIME_COLUMN,) + V_COLUMNS + (AMOUNT_COLUMN,)


def load_transactions(
    spark: SparkSession,
    path: str | Path,
    *,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    label_column: str = LABEL_COLUMN,
) -> DataFrame:
    """Read the credit card CSV and validate the expected columns.

    Args:
        spark: Active Spark session.
        path: Path to ``creditcard.csv``.
        feature_columns: Columns expected in the file.
        label_column: Name of the target column.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If any expected column is missing.
    """
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Download creditcard.csv from "
            "Kaggle and place it in the data/ directory."
        )

    df = spark.read.csv(str(csv_path), header=True, inferSchema=True)
    missing = [
        column
        for column in (*feature_columns, label_column)
        if column not in df.columns
    ]
    if missing:
        raise ValueError(f"Missing expected columns: {', '.join(missing)}")
    return df


def clean_transactions(
    df: DataFrame,
    *,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    label_column: str = LABEL_COLUMN,
) -> DataFrame:
    """Cast every feature to double, the label to int, and drop null rows."""
    features = [
        F.col(column).cast("double").alias(column) for column in feature_columns
    ]
    label = F.col(label_column).cast("int").alias(label_column)
    return df.select(*features, label).na.drop(
        subset=[*feature_columns, label_column]
    )


def split_transactions(
    df: DataFrame,
    *,
    seed: int = 42,
    train_fraction: float = 0.7,
    validation_fraction: float = 0.15,
) -> tuple[DataFrame, DataFrame, DataFrame]:
    """Split into train/validation/test sets with a fixed seed.

    ``DataFrame.randomSplit`` is not stratified. With only 492 fraud cases,
    splits can vary slightly in size; use the same ``seed`` across experiments
    so all approaches see identical rows.
    """
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0 < validation_fraction < 1 - train_fraction:
        raise ValueError(
            "validation_fraction must be positive and leave room for a test set"
        )

    test_fraction = 1.0 - train_fraction - validation_fraction
    train, validation, test = df.randomSplit(
        [train_fraction, validation_fraction, test_fraction], seed=seed
    )
    return train, validation, test


def add_row_id(df: DataFrame) -> DataFrame:
    """Attach a 0-based ``row_id`` equal to the row's position in the CSV file.

    ``zipWithIndex`` numbers rows partition by partition in file order, so the
    ids match the pandas index used by ``data/make_split.py``. This relies on
    ``clean_transactions`` not dropping rows (creditcard.csv has no nulls).
    """
    schema = StructType(
        list(df.schema.fields) + [StructField(ROW_ID_COLUMN, LongType(), False)]
    )
    indexed = df.rdd.zipWithIndex().map(lambda pair: (*pair[0], pair[1]))
    return df.sparkSession.createDataFrame(indexed, schema)


def split_from_manifest(
    df: DataFrame, manifest_path: str | Path
) -> tuple[DataFrame, DataFrame]:
    """Split ``df`` into (train, test) using a shared manifest file.

    The manifest (``row_id,split``) is created once by ``data/make_split.py`` so
    the scikit-learn baseline and the Spark pipeline use exactly the same rows.
    """
    manifest_file = Path(manifest_path)
    if not manifest_file.is_file():
        raise FileNotFoundError(
            f"Split manifest not found at {manifest_file}. "
            "Create it with: python3 data/make_split.py"
        )
    manifest = df.sparkSession.read.csv(str(manifest_file), header=True, inferSchema=True)
    keyed = add_row_id(df)
    joined = keyed.join(F.broadcast(manifest), on=ROW_ID_COLUMN, how="inner")
    drop_cols = (ROW_ID_COLUMN, SPLIT_COLUMN)
    train = joined.filter(F.col(SPLIT_COLUMN) == "train").drop(*drop_cols)
    test = joined.filter(F.col(SPLIT_COLUMN) == "test").drop(*drop_cols)
    return train, test


def build_feature_pipeline(
    *,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    output_column: str = "features",
    scale: bool = True,
) -> Pipeline:
    """Build the feature-engineering stages shared by all models.

    A ``VectorAssembler`` combines the feature columns. When ``scale`` is true,
    a ``StandardScaler`` is appended; it learns its statistics when the
    pipeline is fit, so it must be fit on the training split only.

    The pipeline writes a column named ``features`` (or ``output_column``),
    which is the default input column for Spark ML estimators.
    """
    assembler_output = "raw_features" if scale else output_column

    stages: list = [
        VectorAssembler(
            inputCols=list(feature_columns),
            outputCol=assembler_output,
            handleInvalid="error",
        )
    ]
    if scale:
        stages.append(
            StandardScaler(
                inputCol=assembler_output,
                outputCol=output_column,
                withMean=True,
                withStd=True,
            )
        )
    return Pipeline(stages=stages)
