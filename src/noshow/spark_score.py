"""Batch scoring with PySpark: the same model and features as the API, on any number of partitions.

The model is broadcast once per executor and applied with `mapInPandas`, so the scoring code stays
the pandas one. A test checks that both paths return the same probabilities.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DateType

from noshow.data import download
from noshow.features import align_categories, build_features

BARE_FS_URL = (
    "https://repo1.maven.org/maven2/com/globalmentor/hadoop-bare-naked-local-fs/0.1.0/"
    "hadoop-bare-naked-local-fs-0.1.0.jar"
)
BARE_FS_SHA256 = "e0cc30fb0531eb0b59468dc0abf5b257533d2365b5e9f45e795edd707aa78c62"
SCHEMA = "reservation_id string, hotel_id string, arrival_date date, cancel_probability double"


def get_spark() -> SparkSession:
    # The workers must run in this environment, not in whichever `python` comes first on the path
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    builder = (
        SparkSession.builder.appName("noshow-scoring")
        .master(os.environ.get("SPARK_MASTER", "local[2]"))
        .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "1g"))
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
    )
    if os.name == "nt":
        file_system = "com.globalmentor.apache.hadoop.fs.BareLocalFileSystem"
        builder = builder.config("spark.driver.extraClassPath", _windows_file_system()).config(
            "spark.hadoop.fs.file.impl", file_system
        )
    return builder.getOrCreate()


def _windows_file_system() -> str:
    """Hadoop needs winutils.exe to write on Windows. This small drop-in file system does not."""
    jar = Path.home() / ".cache" / "noshow" / BARE_FS_URL.rsplit("/", 1)[1]
    download(BARE_FS_URL, jar, BARE_FS_SHA256)
    return str(jar)


def score_pandas(frame: pd.DataFrame, bundle: dict[str, Any]) -> pd.DataFrame:
    X = align_categories(build_features(frame), bundle["reference"])
    raw = bundle["model"].predict_proba(X)[:, 1]
    return pd.DataFrame(
        {
            "reservation_id": frame["reservation_id"].astype(str),
            "hotel_id": frame["hotel_id"],
            "arrival_date": pd.to_datetime(frame["arrival_date"]).dt.date,
            "cancel_probability": bundle["calibrator"].transform(raw),
        }
    )


def score(bookings: DataFrame, bundle: dict[str, Any]) -> DataFrame:
    # A timestamp at midnight can cross a time zone and land on the day before: the weekday, and
    # so the score, would then be wrong without any error. A date cannot.
    if bookings.schema["arrival_date"].dataType != DateType():
        raise TypeError("arrival_date must be a date, not a timestamp")
    shared = bookings.sparkSession.sparkContext.broadcast(bundle)

    def partition(batches: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
        local = shared.value
        # each Spark task already has a core: LightGBM must not take them all
        local["model"].set_params(n_jobs=1)
        for batch in batches:
            if len(batch):
                yield score_pandas(batch, local)

    return bookings.mapInPandas(partition, schema=SCHEMA)  # type: ignore[arg-type]


def expected_arrivals(scored: DataFrame) -> DataFrame:
    """Per hotel and arrival day: what the overbooking optimiser needs to know."""
    p = F.col("cancel_probability")
    return scored.groupBy("hotel_id", "arrival_date").agg(
        F.count("*").alias("bookings"),
        F.sum(1 - p).alias("expected_arrivals"),
        F.sum(p * (1 - p)).alias("arrivals_variance"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bookings", required=True, help="Bookings to score, in Parquet.")
    parser.add_argument("--hotels", required=True)
    parser.add_argument("--model", default="artifacts/model_group.joblib")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    spark = get_spark()
    hotels = spark.read.parquet(args.hotels).selectExpr("hotel_id", "brand as hotel_type")
    active = (
        spark.read.parquet(args.bookings)
        .where("accepted and lead_time >= 7")
        .where("cancel_date is null or cancel_date >= date_sub(arrival_date, 7)")
        .drop("will_cancel", "will_noshow", "cancel_date", "accepted")
        .withColumn("arrival_date", F.to_date("arrival_date"))
        .join(hotels, "hotel_id")
    )
    scored = score(active, joblib.load(args.model))
    scored.write.mode("overwrite").parquet(f"{args.out}/scores")
    written = spark.read.parquet(f"{args.out}/scores")
    expected_arrivals(written).write.mode("overwrite").parquet(f"{args.out}/expected_arrivals")
    print(f"{written.count()} réservations notées, {active.rdd.getNumPartitions()} partitions")


if __name__ == "__main__":
    main()
