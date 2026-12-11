"""Ingest one day of Avazu and update the daily statistics table.

    python scripts/avazu_daily.py --date 2014-10-21

Writes data/avazu/daily/day=<date>/data.parquet and one row for that date in
data/avazu/daily_stats.csv. Running it again for the same date overwrites both, so a
retry or a backfill never duplicates data (the job is idempotent).

Set AVAZU_FAIL_DATE=<date> to make that date fail on purpose, to practise recovery.
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import date as Date
from pathlib import Path

import duckdb
import pandas as pd


def ingest_day(raw_csv: str, out_root: str, day: Date) -> Path:
    """Copy the rows of one day from the raw CSV into its own parquet partition."""
    prefix = day.strftime("%y%m%d")  # the hour column is YYMMDDHH
    target = Path(out_root) / f"day={day.isoformat()}"
    target.mkdir(parents=True, exist_ok=True)
    out_file = target / "data.parquet"
    tmp_file = target / "data.parquet.tmp"
    con = duckdb.connect()
    con.execute(
        f"""
        COPY (
            SELECT * FROM read_csv('{raw_csv}', header=true, all_varchar=true)
            WHERE hour LIKE '{prefix}%'
        ) TO '{tmp_file}' (FORMAT parquet)
        """
    )
    con.close()
    # Write to a temporary name, then rename: a crash never leaves a half-written file
    # under the final name.
    os.replace(tmp_file, out_file)
    return out_file


def day_stats(parquet_file: Path, day: Date) -> dict:
    con = duckdb.connect()
    rows, clicks = con.execute(
        f"SELECT COUNT(*), COALESCE(SUM(CAST(click AS INTEGER)), 0) FROM '{parquet_file}'"
    ).fetchone()
    con.close()
    return {"date": day.isoformat(), "rows": int(rows), "clicks": int(clicks),
            "ctr": round(clicks / rows, 4) if rows else None}


def upsert_stats(stats_csv: str, row: dict) -> pd.DataFrame:
    """Replace the row of this date (or add it); never append a duplicate."""
    path = Path(stats_csv)
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[old["date"] != row["date"]], new], ignore_index=True)
    new = new.sort_values("date").reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--raw", default="data/avazu/train")
    ap.add_argument("--out-root", default="data/avazu/daily")
    ap.add_argument("--stats", default="data/avazu/daily_stats.csv")
    args = ap.parse_args()
    day = Date.fromisoformat(args.date)

    if os.environ.get("AVAZU_FAIL_DATE") == args.date:
        print(f"injected failure for {args.date} (AVAZU_FAIL_DATE is set)", file=sys.stderr)
        sys.exit(1)

    stats = day_stats(ingest_day(args.raw, args.out_root, day), day)
    if stats["rows"] == 0:
        # Data-quality check: an empty day means the upstream data has not arrived.
        print(f"no rows for {args.date}; upstream data missing or late", file=sys.stderr)
        sys.exit(1)
    upsert_stats(args.stats, stats)
    print("ingested:", stats)


if __name__ == "__main__":
    main()
