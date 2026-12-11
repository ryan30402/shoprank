import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyspark")
if shutil.which("java") is None:
    pytest.skip("Java is required for Spark", allow_module_level=True)

from pyspark.sql import SparkSession  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402



def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


avazu_spark = _load_script("avazu_spark")
skew = _load_script("spark_skew_demo")


@pytest.fixture(scope="module")
def spark():
    session = (
        SparkSession.builder.master("local[2]").appName("test")
        .config("spark.sql.shuffle.partitions", "4").config("spark.ui.enabled", "false").getOrCreate()
    )
    yield session
    session.stop()


def test_split_and_count_encoding_match_pandas(spark):
    rng = np.random.default_rng(0)
    n = 3000
    pdf = pd.DataFrame(
        {
            "id": np.arange(n).astype(str),
            "click": rng.integers(0, 2, n).astype(str),
            "hour": [f"1410{d:02d}{h:02d}" for d, h in zip(rng.integers(21, 31, n), rng.integers(0, 24, n))],
            "site_id": rng.integers(0, 40, n).astype(str),
            "C1": rng.integers(0, 5, n).astype(str),
        }
    )
    cols = ["hod", "site_id", "C1"]
    out = avazu_spark.count_encode(avazu_spark.add_time_and_split(spark.createDataFrame(pdf)), cols).toPandas()
    out = out.set_index("id").loc[pdf["id"]]

    day = pdf["hour"].str[4:6].astype(int).to_numpy()
    expected_split = np.where(day <= 28, "train", np.where(day == 29, "valid", "test"))
    assert (out["split"].to_numpy() == expected_split).all()
    assert (out["hod"].to_numpy() == pdf["hour"].str[6:8].to_numpy()).all()

    train = pdf[expected_split == "train"]
    for c, source in [("site_id", pdf["site_id"]), ("C1", pdf["C1"]), ("hod", pdf["hour"].str[6:8])]:
        train_values = train[c] if c != "hod" else train["hour"].str[6:8]
        expected = source.map(train_values.value_counts()).fillna(0).astype(int).to_numpy()
        assert (out[f"{c}_cnt"].to_numpy() == expected).all()
    assert len(out) == n  # the joins neither drop nor duplicate rows


def test_salted_join_keeps_rows_and_evens_out_partitions(spark):
    fact = skew.synthetic_impressions(spark, 40_000, hot_share=0.5, n_keys=200).cache()
    dim = skew.key_stats(fact, "key").cache()
    spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
    spark.conf.set("spark.sql.adaptive.enabled", "false")
    spark.conf.set("spark.sql.shuffle.partitions", "32")

    plain = fact.join(dim, on="key", how="left")
    salted = skew.salted_join(fact, dim, "key", n_salts=32)

    # Same result: salting must not drop, duplicate or mismatch rows.
    assert salted.count() == plain.count() == 40_000
    agg = lambda df: df.groupBy("key").agg(F.count("*").alias("n"), F.max("key_rows").alias("kr")).orderBy("key").collect()  # noqa: E731
    assert agg(salted) == agg(plain)
    assert salted.filter(F.col("key_rows").isNull()).count() == 0

    plain_sizes, salted_sizes = skew.partition_sizes(plain), skew.partition_sizes(salted)
    assert max(plain_sizes) >= 20_000 * 0.9          # the hot key sits in one partition
    assert max(salted_sizes) < max(plain_sizes) / 2  # salting spreads it out
    row = skew.summarize("x", [1, 2, 9], 1.234)
    assert row["max_over_median"] == 4.5 and row["seconds"] == 1.2
