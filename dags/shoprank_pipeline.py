"""Weekly retraining pipeline for the ShopRank ranker.

    prepare_data -> bm25_baseline -> train_ltr -> gate_and_register

The last task promotes the new model into models/registry only if it beats the
baseline on dev; otherwise the task fails and the previous version keeps serving.

Every task is a shell command run with the project's own Python (SHOPRANK_PYTHON), so
Airflow can live in a separate virtual environment without the ML dependencies.

Run it locally:
    export AIRFLOW_HOME=~/airflow SHOPRANK_HOME=$(pwd) SHOPRANK_PYTHON=$(pwd)/.venv/bin/python
    export AIRFLOW__CORE__DAGS_FOLDER=$SHOPRANK_HOME/dags AIRFLOW__CORE__LOAD_EXAMPLES=False
    airflow db migrate
    airflow dags test shoprank_weekly          # one full run in the foreground
    airflow standalone                         # scheduler + web UI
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
RAW = os.environ.get("SHOPRANK_RAW", f"{REPO}/data/esci-data/shopping_queries_dataset")
DATA = os.environ.get("SHOPRANK_DATA", f"{REPO}/data/processed")
PYTHON = os.environ.get("SHOPRANK_PYTHON", "python")
GATE_BASELINE = os.environ.get("SHOPRANK_GATE_BASELINE", "bm25_full")
GATE_MIN_GAIN = os.environ.get("SHOPRANK_GATE_MIN_GAIN", "0.0")


with DAG(
    dag_id="shoprank_weekly",
    schedule="@weekly",
    start_date=datetime(2026, 1, 1),
    catchup=False,  # do not back-fill a run for every week since start_date
    default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
    tags=["shoprank"],
) as dag:
    prepare = BashOperator(
        task_id="prepare_data",
        bash_command=f"cd {REPO} && {PYTHON} scripts/prepare_data.py --raw-dir {RAW} --out-dir {DATA}",
    )
    baseline = BashOperator(
        task_id="bm25_baseline",
        bash_command=f"cd {REPO} && {PYTHON} scripts/bm25_baseline.py --data-dir {DATA} --split dev",
    )
    train = BashOperator(
        task_id="train_ltr",
        bash_command=f"cd {REPO} && {PYTHON} scripts/train_ltr.py --data-dir {DATA} --name lambdamart",
    )
    promote = BashOperator(
        task_id="gate_and_register",
        bash_command=(
            f"cd {REPO} && {PYTHON} scripts/promote.py --candidate lambdamart "
            f"--baseline {GATE_BASELINE} --min-gain {GATE_MIN_GAIN}"
        ),
    )

    # Sequential on purpose: baseline and training both append to results/results.csv,
    # and two tasks writing the same file at once would lose rows.
    prepare >> baseline >> train >> promote
