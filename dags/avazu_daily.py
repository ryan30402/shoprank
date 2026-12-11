"""Daily incremental ingestion of Avazu, one run per calendar day of data.

The data covers 2014-10-21 to 2014-10-30. With catchup=True the scheduler creates one
run for every day in that window that has not run yet: a backfill. Each run handles
only its own day ({{ ds }} is the run's logical date, YYYY-MM-DD) and overwrites its
own outputs, so any day can be retried or re-run safely.

    airflow dags test avazu_daily 2014-10-21        # run one day in the foreground
    airflow dags unpause avazu_daily                 # let the scheduler backfill all ten days
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta

try:  # Airflow 3
    from airflow.providers.standard.operators.bash import BashOperator
    from airflow.sdk import DAG
except ImportError:  # Airflow 2
    from airflow import DAG
    from airflow.operators.bash import BashOperator

REPO = os.environ.get("SHOPRANK_HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PYTHON = os.environ.get("SHOPRANK_PYTHON", "python")
RAW = os.environ.get("AVAZU_RAW", f"{REPO}/data/avazu/train")
OUT = os.environ.get("AVAZU_DAILY_ROOT", f"{REPO}/data/avazu/daily")
STATS = os.environ.get("AVAZU_DAILY_STATS", f"{REPO}/data/avazu/daily_stats.csv")

with DAG(
    dag_id="avazu_daily",
    schedule="@daily",
    start_date=datetime(2014, 10, 21),
    end_date=datetime(2014, 10, 30),
    catchup=True,          # create a run for every past day that has none yet
    max_active_runs=1,     # one day at a time: the runs share daily_stats.csv
    default_args={"retries": 1, "retry_delay": timedelta(minutes=1)},
    tags=["shoprank", "avazu"],
) as dag:
    BashOperator(
        task_id="ingest_day",
        bash_command=(
            f"cd {REPO} && {PYTHON} scripts/avazu_daily.py "
            "--date {{ ds }} " f"--raw {RAW} --out-root {OUT} --stats {STATS}"
        ),
    )
