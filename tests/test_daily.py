import importlib.util
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("duckdb")

_spec = importlib.util.spec_from_file_location(
    "avazu_daily", Path(__file__).resolve().parents[1] / "scripts" / "avazu_daily.py"
)
daily = importlib.util.module_from_spec(_spec)
sys.modules["avazu_daily"] = daily
_spec.loader.exec_module(daily)


@pytest.fixture
def raw_csv(tmp_path):
    rows = [
        {"id": "1", "click": "1", "hour": "14102100", "site_id": "a"},
        {"id": "2", "click": "0", "hour": "14102123", "site_id": "b"},
        {"id": "3", "click": "0", "hour": "14102205", "site_id": "a"},
    ]
    path = tmp_path / "train"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def test_ingest_one_day_and_stats(raw_csv, tmp_path):
    day = date(2014, 10, 21)
    out = daily.ingest_day(raw_csv, str(tmp_path / "daily"), day)
    got = pd.read_parquet(out)
    assert sorted(got["id"]) == ["1", "2"] and got["hour"].str.startswith("141021").all()
    assert daily.day_stats(out, day) == {"date": "2014-10-21", "rows": 2, "clicks": 1, "ctr": 0.5}
    empty = daily.ingest_day(raw_csv, str(tmp_path / "daily"), date(2014, 10, 25))
    assert daily.day_stats(empty, date(2014, 10, 25))["rows"] == 0


def test_rerun_is_idempotent(raw_csv, tmp_path):
    stats_csv = str(tmp_path / "stats.csv")
    for _ in range(3):  # a retry or a backfill runs the same day again
        for d in (date(2014, 10, 22), date(2014, 10, 21)):
            out = daily.ingest_day(raw_csv, str(tmp_path / "daily"), d)
            daily.upsert_stats(stats_csv, daily.day_stats(out, d))
    stats = pd.read_csv(stats_csv)
    assert stats["date"].tolist() == ["2014-10-21", "2014-10-22"]  # one row per day, sorted
    assert stats["rows"].tolist() == [2, 1]
    assert len(pd.read_parquet(tmp_path / "daily" / "day=2014-10-21" / "data.parquet")) == 2
