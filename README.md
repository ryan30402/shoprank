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
| Random order | rerank | 0.5744 | 0.7443 | 0.9999 | 0.6073 |
| BM25, title only | rerank | 0.6951 | 0.8215 | 0.9999 | 0.7616 |
| BM25, title only | full | 0.2532 | 0.3296 | 0.4734 | 0.3973 |
| BM25, title + brand + bullet points | rerank | 0.7004 | 0.8215 | 0.9999 | 0.7514 |
| BM25, title + brand + bullet points | full | 0.2475 | 0.3294 | 0.4823 | 0.3754 |
| Two-tower, zero-shot (all-MiniLM-L6-v2) | rerank | 0.7038 | 0.8247 | 1.0000 | 0.7581 |
| Two-tower, zero-shot (all-MiniLM-L6-v2) | full | 0.2132 | 0.2905 | 0.4341 | 0.3453 |
| Two-tower, fine-tuned (in-batch negatives) | rerank | 0.7205 | 0.8351 | 1.0000 | 0.7767 |
| Two-tower, fine-tuned (in-batch negatives) | full | 0.2529 | 0.3438 | 0.5107 | 0.3919 |
| Two-tower, fine-tuned (hard negatives) | rerank | 0.7285 | 0.8400 | 1.0000 | 0.7839 |
| Two-tower, fine-tuned (hard negatives) | full | 0.2547 | 0.3414 | 0.5002 | 0.3980 |
| Two-tower, fine-tuned (hard negatives, E+S positives) | rerank | 0.7267 | 0.8381 | 1.0000 | 0.7767 |
| Two-tower, fine-tuned (hard negatives, E+S positives) | full | 0.2468 | 0.3343 | 0.4914 | 0.3902 |
| Hybrid RRF: BM25 + two-tower (hard negatives) | full | 0.2905 | 0.3852 | 0.5566 | 0.4427 |
| Hybrid RRF: BM25 + two-tower (in-batch negatives) | full | 0.2860 | 0.3829 | 0.5568 | 0.4416 |
| LambdaMART, lexical features | rerank | 0.7154 | 0.8312 | 1.0000 | 0.7780 |
| LambdaMART, lexical features + two-tower similarity | rerank | 0.7395 | 0.8453 | 1.0000 | 0.7969 |
| Cross-encoder | rerank | 0.7599 | 0.8585 | 1.0000 | 0.8231 |
| Cross-encoder, trained on half of the train queries | rerank | 0.7550 | 0.8569 | 1.0000 | 0.8220 |
| LambdaMART stacked on two-tower and cross-encoder scores | rerank | 0.7626 | 0.8596 | 1.0000 | 0.8241 |
| Cross-encoder on title + brand + bullet points, half of the train queries | rerank | 0.7657 | 0.8627 | 1.0000 | 0.8299 |
| LambdaMART stacked on two-tower and full-text cross-encoder scores | rerank | 0.7699 | 0.8647 | 1.0000 | 0.8339 |

Hard negatives vs in-batch negatives, rerank nDCG@10: +0.008, 95% CI [+0.005, +0.011]
(paired bootstrap over the 2,089 dev queries, 10,000 resamples). The interval excludes zero.

BM25 and the two-tower retrieve different products. Of all Exact products of the dev
queries, 33.6% are in both top-100 lists, 11.5% only in BM25's, 13.9% only in the
two-tower's and 41.0% in neither. 43% of the Exact products that are retrieved at all
come from just one system, which is why rank fusion reaches Recall@100 0.557, above
BM25 (0.482) and the two-tower (0.500) alone. The 41% that neither system retrieves is
a ceiling the ranking stage inherits in the `full` setting.

Surface features do not explain which system wins. Only BM25 finds an Exact product for
140 of the 2,089 dev queries, only the two-tower for 185, and neither for 223. In each of
these groups queries average 3.7 to 3.9 words and 18 to 21% contain a digit, the same as
the dev set overall. In random samples of 15 per group, the two-tower's unique wins include
variant spellings (`sublimationprinter`, `mens raybans`), and BM25's include brand and model
tokens and Spanish queries (`galco shoulder holster p365`, `zapatos antirresbalante dama`).
The queries neither system answers include very broad ones (`tops for women plus size`,
`new years eve dress`), where relevant products far outnumber the judged ones, so part of
the 41% is likely the `full` setting's undercount rather than a retrieval miss.

```bash
python scripts/prepare_data.py --raw-dir data/esci-data/shopping_queries_dataset --out-dir data/processed
python scripts/bm25_baseline.py --data-dir data/processed --split dev   # random and BM25, both settings
```

### Error analysis

Run on the stacked model, dev split (rerank nDCG@10 0.763).

Raw scores per query group mislead, because groups differ in how hard their candidate lists
are. Queries with a negation word (`without`, `not`, `no`, `non`; 179 of 2,089) score 0.688
against 0.770 for the rest, but a random order also scores lower on them (0.474 against
0.582): their lists are longer (30 candidates against 19) and hold fewer Exact products
(36.6% against 43.5%). Measured as lift over a random order, the model does no worse on them
(+0.214 against +0.187; difference +0.027, 95% CI [-0.005, +0.058], bootstrap). The same
holds for long queries: those with nine words or more score 0.710 but gain +0.320 over
random, the largest lift of any length bucket (only 35 queries).

Reading the ranked lists of six of the lowest-scoring queries shows where the model does fail:

| Failure | Example | What happened |
| --- | --- | --- |
| The excluded term counts as a match | `spin mop only no bucket` | Spin mops sold with a bucket (Irrelevant) rank above replacement handles (Exact) |
| Same product family, wrong model | `fitbit charge hr` | Cables and bands for Inspire HR and Alta HR rank above a Charge 2 HR band (Exact) |
| Relevance is not in the title | `bbc` | Titles such as "Episode 1" carry no signal; the one Exact product ranks last of 16 |
| Labels are inconsistent | `1.5 quart saucepan without lid` | Two of the three Exact products are sold with a lid, as are several Substitutes |

Several of the lowest scores come from queries with one or two Exact products among 16 to 40
candidates, where a single label decides the score (`ventis mx4`, `patrick rothfuss doors of
stone`). The neural models read only the product title, so brand, description and product
type are the obvious next inputs.

Following up on that last point, a cross-encoder that reads title, brand and bullet points
(256 tokens instead of 128) was trained on the same half of the train queries as the
title-only one. Rerank nDCG@10 on dev rose from 0.755 to 0.766 (+0.011, 95% CI [+0.006,
+0.016], paired bootstrap), and the stacked model built on it from 0.763 to 0.770 (+0.007,
95% CI [+0.003, +0.012]). The cost is speed: scoring on a T4 fell from about 4,700 to about
1,250 pairs per second. No further changes were made after this one.

### Final test results

Test split, run once after every modelling choice above was made on dev. Early stopping
uses dev, never test.

| Model | Setting | nDCG@10 | nDCG | Recall@100 | MRR@10 |
| --- | --- | --- | --- | --- | --- |
| Random order | rerank | 0.5802 | 0.7480 | 1.0000 | 0.6104 |
| BM25, title only | rerank | 0.6974 | 0.8218 | 1.0000 | 0.7554 |
| BM25, title only | full | 0.2499 | 0.3269 | 0.4686 | 0.3948 |
| BM25, title + brand + bullet points | rerank | 0.7021 | 0.8245 | 1.0000 | 0.7560 |
| BM25, title + brand + bullet points | full | 0.2530 | 0.3353 | 0.4876 | 0.3903 |
| LambdaMART stacked on two-tower and cross-encoder scores | rerank | 0.7644 | 0.8619 | 1.0000 | 0.8301 |
| LambdaMART stacked on two-tower and full-text cross-encoder scores | rerank | 0.7710 | 0.8652 | 1.0000 | 0.8354 |
| Two-tower, fine-tuned (hard negatives) | rerank | 0.7327 | 0.8421 | 1.0000 | 0.7914 |
| Two-tower, fine-tuned (hard negatives) | full | 0.2456 | 0.3362 | 0.4980 | 0.3929 |
| Hybrid RRF: BM25 + two-tower (hard negatives) | full | 0.2893 | 0.3850 | 0.5591 | 0.4473 |

The final ranker is the last stacked model in the table: rerank nDCG@10 0.771 on test, against 0.702 for BM25 and
0.580 for a random order. The gain from the full-text cross-encoder is +0.007 on test, the
same as on dev, and nDCG@10 on test is within 0.01 of dev for every model, so choosing on
dev did not overfit it. For reference, the dataset paper's baseline, a MiniLM-L-12
cross-encoder fine-tuned on query and title, reports nDCG 0.857 on the English public test
set of 4,477 queries ([Reddy et al., 2022](https://arxiv.org/abs/2206.06588)). The `test`
split here has 8,956 queries, so the comparison with this model's nDCG of 0.865 is
indicative, not exact. In the `full` setting on test, hybrid
retrieval reaches Recall@100 0.559, against 0.488 for BM25 and 0.498 for the two-tower alone.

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
