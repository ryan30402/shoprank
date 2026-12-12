# ShopRank

Building blocks for an e-commerce search, ranking and sponsored-ads project on the
Amazon Shopping Queries (ESCI) dataset.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # core + tests
pytest -q                        # unit tests, a few seconds
make toy                         # phase-1 pipeline on synthetic data, no download
pip install -e ".[neural,serve]" # torch, sentence-transformers, faiss, fastapi (when needed)
```

## Evaluation

Every ranking number in this repo comes from one function, `shoprank.metrics.evaluate`,
and is reported under one of two settings. Scores from different settings are not
comparable, so each result names its setting.

### Data and splits

- Amazon Shopping Queries (ESCI), US locale, reduced version (`small_version == 1`),
  the subset used by the official ranking task.
- 29,844 queries and 601,354 query-product judgements. A query has a median of 16
  judged products (mean 20.1, max 188).
- Label share: Exact 43.5%, Substitute 35.1%, Irrelevant 16.9%, Complement 4.5%.
- The dataset ships with train (20,888 queries) and test (8,956 queries). 10% of the
  train queries (2,089) are held out as a dev set. The split is by `query_id` with a
  fixed seed, so no query appears in two splits.
- Models are compared and tuned on dev. Test is run once, at the end.

### Metrics

| Metric | Definition |
| --- | --- |
| nDCG@10 | DCG over the top 10 with linear gain, `gain / log2(rank + 1)`, divided by the ideal DCG built from all judged products of the query. Gains follow the official task: E 1.0, S 0.1, C 0.01, I 0. Primary metric. |
| nDCG | The same over the whole returned list. This is the number to compare with the official baseline. |
| Recall@100 | Share of a query's Exact products that appear in the top 100. |
| MRR@10 | Reciprocal rank of the first Exact product in the top 10, or 0 if there is none. |

Each metric is averaged over queries. Tied scores are ordered by a seeded shuffle,
never by input order, so a model that outputs a constant score gets no free credit.

### Two settings

| Setting | Candidates | What it measures |
| --- | --- | --- |
| `rerank` | Only the judged products of each query, about 20. This is the official ranking-task setting. | Whether the ranker orders E above S, C and I. |
| `full` | The top 100 retrieved from the whole US catalogue, 1,215,854 products. | Whether retrieval finds the right products, and then how well they are ordered. |

How to read them:

- `rerank` has a high floor. About 79% of judged candidates are E or S and the lists
  are short, so a random order already scores nDCG@10 0.574 on dev. Gains are read
  against that floor, not against zero.
- Recall@100 carries no information in `rerank`, because every candidate is already
  in the list. It only matters in `full`.
- `full` scores are a lower bound. A retrieved product without a judgement counts as
  not relevant, although some of them would be judged relevant. Use `full` to compare
  systems with each other, not as an absolute quality number.

### Results so far

Dev split, 2,089 queries.

| Model | Setting | nDCG@10 | nDCG | Recall@100 | MRR@10 |
| --- | --- | --- | --- | --- | --- |
| Random order | rerank | 0.574 | 0.744 | 1.000 | 0.607 |
| BM25, title only | rerank | 0.695 | 0.822 | 1.000 | 0.762 |
| BM25, title + brand + bullet points | rerank | 0.700 | 0.822 | 1.000 | 0.751 |
| BM25, title only | full | 0.253 | 0.330 | 0.473 | 0.397 |
| BM25, title + brand + bullet points | full | 0.247 | 0.329 | 0.482 | 0.375 |
| Two-tower, zero-shot (all-MiniLM-L6-v2) | rerank | 0.704 | 0.825 | 1.000 | 0.758 |
| Two-tower, zero-shot (all-MiniLM-L6-v2) | full | 0.213 | 0.291 | 0.434 | 0.345 |
| Two-tower, fine-tuned (in-batch negatives) | rerank | 0.720 | 0.835 | 1.000 | 0.777 |
| Two-tower, fine-tuned (in-batch negatives) | full | 0.253 | 0.344 | 0.511 | 0.392 |
| Two-tower, fine-tuned (hard negatives) | rerank | 0.728 | 0.840 | 1.000 | 0.784 |
| Two-tower, fine-tuned (hard negatives) | full | 0.255 | 0.341 | 0.500 | 0.398 |
| Two-tower, fine-tuned (hard negatives, E+S positives) | rerank | 0.727 | 0.838 | 1.000 | 0.777 |
| Two-tower, fine-tuned (hard negatives, E+S positives) | full | 0.247 | 0.334 | 0.491 | 0.390 |

```bash
python scripts/prepare_data.py --raw-dir data/esci-data/shopping_queries_dataset --out-dir data/processed
python scripts/bm25_baseline.py --data-dir data/processed --split dev   # random and BM25, both settings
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
