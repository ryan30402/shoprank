"""Data-skew experiment: watch one join key overload a partition, then fix it three ways.

    # synthetic data, runs anywhere in a minute or two
    python scripts/spark_skew_demo.py

    # on the real Avazu features written by avazu_spark.py
    python scripts/spark_skew_demo.py --input data/avazu/features --key site_id

The job joins every impression with a per-key statistics table (the click rate of its
site), a typical feature-engineering join. Three strategies are compared by how evenly
the joined rows are spread over partitions and by wall time:

  sort_merge  shuffle both sides by key; every row of a hot key lands in one partition
  broadcast   ship the small table to all executors; the big side is never shuffled
  salted      split each key into N sub-keys so a hot key spreads over N partitions

Adaptive query execution is switched off so the plans stay fixed and comparable.
"""
from __future__ import annotations

import argparse
import statistics
import time

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


def synthetic_impressions(spark: SparkSession, rows: int, hot_share: float = 0.4, n_keys: int = 5000) -> DataFrame:
    """Impressions where one key ('hot') owns hot_share of all rows."""
    r = F.rand(seed=1)
    key = F.when(r < hot_share, F.lit("hot")).otherwise(
        F.concat(F.lit("k"), (F.rand(seed=2) * n_keys).cast("int").cast("string"))
    )
    return (
        spark.range(rows)
        .withColumn("key", key)
        .withColumn("click", (F.rand(seed=3) < 0.17).cast("int"))
        .select("key", "click")
    )


def key_stats(fact: DataFrame, key: str) -> DataFrame:
    """One row per key: how many impressions and what click rate."""
    return fact.groupBy(key).agg(F.count("*").alias("key_rows"), F.avg("click").alias("key_ctr"))


def salted_join(fact: DataFrame, dim: DataFrame, key: str, n_salts: int) -> DataFrame:
    """Join on (key, salt): each key is split into n_salts sub-keys.

    The fact side gets a random salt per row; the dim side is replicated once per salt
    so every (key, salt) pair still finds its match. The result has the same rows as a
    plain join on key.
    """
    salted_fact = fact.withColumn("_salt", (F.rand(seed=7) * n_salts).cast("int"))
    salts = fact.sparkSession.range(n_salts).select(F.col("id").cast("int").alias("_salt"))
    salted_dim = dim.crossJoin(salts)
    return salted_fact.join(salted_dim, on=[key, "_salt"], how="left").drop("_salt")


def partition_sizes(df: DataFrame) -> list[int]:
    """Rows in each partition of df (an action: it runs the whole plan)."""
    rows = df.groupBy(F.spark_partition_id().alias("pid")).count().collect()
    return sorted(r["count"] for r in rows)


def summarize(name: str, sizes: list[int], seconds: float) -> dict:
    med = statistics.median(sizes)
    return {
        "strategy": name, "partitions": len(sizes), "max_rows": max(sizes), "median_rows": int(med),
        "max_over_median": round(max(sizes) / max(med, 1), 1), "seconds": round(seconds, 1),
    }


def run_all(spark: SparkSession, fact: DataFrame, key: str, n_salts: int = 32) -> list[dict]:
    dim = key_stats(fact, key).cache()
    dim.count()
    results = []

    def timed(name, build):
        t0 = time.perf_counter()
        sizes = partition_sizes(build())
        results.append(summarize(name, sizes, time.perf_counter() - t0))

    # Force real shuffles: no automatic broadcast, no adaptive re-planning.
    spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
    spark.conf.set("spark.sql.adaptive.enabled", "false")
    timed("sort_merge", lambda: fact.join(dim, on=key, how="left"))
    timed("broadcast", lambda: fact.join(F.broadcast(dim), on=key, how="left"))
    timed("salted", lambda: salted_join(fact, dim, key, n_salts))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="parquet dataset with the key column and 'click'; omit for synthetic data")
    ap.add_argument("--key", default="key")
    ap.add_argument("--synthetic-rows", type=int, default=2_000_000)
    ap.add_argument("--salts", type=int, default=32)
    ap.add_argument("--shuffle-partitions", type=int, default=32)
    ap.add_argument("--master", help="e.g. local[*]; leave unset when submitting to a cluster")
    args = ap.parse_args()

    builder = (
        SparkSession.builder.appName("skew-demo")
        .config("spark.sql.shuffle.partitions", args.shuffle_partitions)
        .config("spark.ui.showConsoleProgress", "false")
    )
    if args.master:
        builder = builder.master(args.master)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    if args.input:
        fact = spark.read.parquet(args.input).select(args.key, F.col("click").cast("int").alias("click"))
    else:
        fact = synthetic_impressions(spark, args.synthetic_rows)
    fact = fact.cache()
    total = fact.count()

    top = fact.groupBy(args.key).count().orderBy(F.desc("count")).limit(3).collect()
    print(f"rows: {total:,}")
    print("top keys:", [(r[args.key], f"{r['count'] / total:.1%}") for r in top])

    results = run_all(spark, fact, args.key, args.salts)
    cols = ["strategy", "partitions", "max_rows", "median_rows", "max_over_median", "seconds"]
    print("  ".join(f"{c:>15}" for c in cols))
    for r in results:
        print("  ".join(f"{str(r[c]):>15}" for c in cols))
    spark.stop()


if __name__ == "__main__":
    main()
