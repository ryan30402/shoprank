# ShopRank starter kit

Building blocks for an e-commerce search, ranking and sponsored-ads project on the
Amazon Shopping Queries (ESCI) dataset. Replace this file with your own README when
the project has results.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # core + tests
pytest -q                        # unit tests, a few seconds
make toy                         # phase-1 pipeline on synthetic data, no download
pip install -e ".[neural,serve]" # torch, sentence-transformers, faiss, fastapi (when needed)
```

## Layout

| Path | What it holds |
| --- | --- |
| `src/shoprank/data.py` | ESCI loading, gains and grades, query-level dev split |
| `src/shoprank/metrics.py` | nDCG, recall, MRR, `evaluate()` |
| `src/shoprank/bm25.py`, `fusion.py` | BM25 index, Reciprocal Rank Fusion |
| `src/shoprank/features.py`, `ltr.py` | LTR features, LambdaMART training |
| `src/shoprank/ctr_metrics.py` | log loss, normalized entropy, ECE, calibration |
| `src/shoprank/deepfm.py` | DeepFM in PyTorch |
| `src/shoprank/simulator.py`, `ips.py` | position-based click simulator, propensity estimation, IPS weights |
| `src/shoprank/auction.py`, `pacing.py` | eCPM ranking with GSP pricing, budget pacing simulation |
| `src/shoprank/abtest.py` | bucketing, Welch t-test, bootstrap CI, sample size |
| `src/shoprank/registry.py` | promotion gate and file-based model registry |
| `src/shoprank/api.py` | FastAPI demo with timings, `/metrics` and model version |
| `scripts/` | data preparation, baselines, fine-tuning, LTR, IPS demo, Spark features and skew experiment, daily ingestion, promotion |
| `dags/shoprank_pipeline.py` | Airflow DAG: prepare, baseline, train, gate and register |
| `dags/avazu_daily.py` | Airflow DAG: daily incremental ingestion with catch-up |
| `Dockerfile` | container image for the demo API |
| `tests/` | unit tests for every module above |

## What has been run

- Unit tests and `make toy` pass on synthetic data.
- `dense_retrieval.py`, `finetune_two_tower.py` and `finetune_cross_encoder.py` were
  smoke-tested with a tiny randomly initialised model on the toy data
  (sentence-transformers 6.3, transformers 5.26). They have not been run on the real
  ESCI data or with the default pretrained checkpoints.
- `scripts/avazu_spark.py` was run on a 60,000-row synthetic CSV with PySpark 4.3 and its
  output is checked against pandas in `tests/test_spark.py`. Not run on the real 40M rows.
- `scripts/spark_skew_demo.py` was run on 2M synthetic rows in local mode. Not run on a
  cluster or on real data.
- `dags/avazu_daily.py` was run on synthetic data with Airflow 3.4: single days with
  `airflow dags test`, a repeated day, an injected failure and its recovery, and a
  scheduler-driven catch-up of the remaining days.
- `dags/shoprank_pipeline.py` was run end to end with `airflow dags test` on Airflow 3.4
  against the toy data, once with a failing gate and once with a passing one.
- `Dockerfile`, `.dockerignore` and `.gcloudignore` have not been built or deployed: the authoring environment could
  not pull the base image.
