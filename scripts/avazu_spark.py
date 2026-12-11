"""Full-data Avazu feature pipeline with PySpark.

    python scripts/avazu_spark.py --input data/avazu/train --out data/avazu/features --driver-memory 4g

Run with plain `python` it uses every local core. Submitted to a cluster, leave --master
unset and pass gs:// paths for --input and --out.

Reads the raw CSV (about 40M rows), derives time features, splits by day, count-encodes
every categorical column with statistics from the training days only, and writes one
parquet dataset partitioned by split. Needs Java and `pip install pyspark`.
"""
from __future__ import annotations

import argparse

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

COLS = ["hod", "C1", "banner_pos", "site_id", "site_domain", "site_category", "app_id", "app_domain",
        "app_category", "device_model", "device_type", "device_conn_type",
        "C14", "C15", "C16", "C17", "C18", "C19", "C20", "C21"]


def add_time_and_split(df: DataFrame, train_last_day: int = 28, valid_day: int = 29) -> DataFrame:
    """hour is YYMMDDHH. Days up to train_last_day train, valid_day validates, later days test."""
    day = F.substring("hour", 5, 2).cast("int")
    return (
        df.withColumn("click", F.col("click").cast("int"))
        .withColumn("day", day)
        .withColumn("hod", F.substring("hour", 7, 2))
        .withColumn(
            "split",
            F.when(day <= train_last_day, "train").when(day == valid_day, "valid").otherwise("test"),
        )
    )


def count_encode(df: DataFrame, cols=COLS) -> DataFrame:
    """Add <col>_cnt = how often the value occurs in the *training* rows (0 if never seen)."""
    train = df.filter(F.col("split") == "train")
    out = df
    for c in cols:
        counts = train.groupBy(c).agg(F.count("*").alias(f"{c}_cnt"))
        # Each lookup table is small (one row per distinct value), so ship it to every
        # executor instead of shuffling the 40M-row side of the join.
        out = out.join(F.broadcast(counts), on=c, how="left")
    return out.fillna(0, subset=[f"{c}_cnt" for c in cols])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="raw Avazu train CSV")
    ap.add_argument("--out", default="data/avazu/features")
    ap.add_argument("--master", help="e.g. local[*]; leave unset when submitting to a cluster")
    ap.add_argument("--driver-memory", help="e.g. 4g, for local runs; a cluster sets its own")
    args = ap.parse_args()

    builder = SparkSession.builder.appName("avazu-features").config("spark.sql.shuffle.partitions", "64")
    if args.master:
        builder = builder.master(args.master)
    if args.driver_memory:
        builder = builder.config("spark.driver.memory", args.driver_memory)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    raw = spark.read.csv(args.input, header=True)  # every column as string
    features = count_encode(add_time_and_split(raw)).select(
        "id", "click", "day", "split", *COLS, *[f"{c}_cnt" for c in COLS]
    )
    features.write.mode("overwrite").partitionBy("split").parquet(args.out)

    written = spark.read.parquet(args.out)
    written.groupBy("split").agg(
        F.count("*").alias("rows"), F.round(F.avg("click"), 4).alias("ctr")
    ).orderBy("split").show()
    spark.stop()


if __name__ == "__main__":
    main()
