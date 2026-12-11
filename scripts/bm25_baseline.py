"""Random and BM25 baselines in both evaluation settings.

    python scripts/bm25_baseline.py --data-dir data/processed --split dev

rerank: order only the judged candidates of each query (official Task 1 setting).
full:   retrieve top-k from the whole catalogue; unjudged items count as not relevant.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from shoprank.bm25 import BM25Index
from shoprank.metrics import evaluate
from shoprank.results import log_result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--results", default="results/results.csv")
    args = ap.parse_args()

    data = Path(args.data_dir)
    examples = pd.read_parquet(data / "examples.parquet")
    products = pd.read_parquet(data / "products.parquet")
    ex = examples[examples["split"] == args.split]
    qrels = ex[["query_id", "product_id", "gain"]]
    queries = ex.drop_duplicates("query_id")[["query_id", "query"]]
    runs = Path(args.runs_dir)
    runs.mkdir(parents=True, exist_ok=True)

    # Floor: random order of the judged candidates.
    rng = np.random.default_rng(0)
    random_run = ex[["query_id", "product_id"]].assign(score=rng.random(len(ex)))
    summary, _ = evaluate(random_run, qrels)
    log_result("random", "rerank", args.split, summary, args.results)
    print("random  rerank", summary)

    for name, texts in [("bm25_title", products["product_title"].fillna("")), ("bm25_full", products["text"])]:
        index = BM25Index(texts, products["product_id"])

        rows = []
        for qid, grp in ex.groupby("query_id", sort=False):
            scores = index.score_pairs(grp["query"].iloc[0], grp["product_id"].to_numpy())
            rows.append(pd.DataFrame({"query_id": qid, "product_id": grp["product_id"].to_numpy(), "score": scores}))
        rerank_run = pd.concat(rows, ignore_index=True)
        rerank_run.to_parquet(runs / f"{name}_{args.split}_rerank.parquet", index=False)
        summary, _ = evaluate(rerank_run, qrels)
        log_result(name, "rerank", args.split, summary, args.results)
        print(f"{name} rerank", summary)

        ids, scores = index.search(queries["query"].tolist(), k=args.k)
        full_run = pd.DataFrame(
            {
                "query_id": np.repeat(queries["query_id"].to_numpy(), ids.shape[1]),
                "product_id": ids.reshape(-1),
                "score": scores.reshape(-1),
            }
        )
        full_run.to_parquet(runs / f"{name}_{args.split}.parquet", index=False)
        summary, _ = evaluate(full_run, qrels, recall_k=args.k)
        log_result(name, "full", args.split, summary, args.results)
        print(f"{name} full  ", summary)


if __name__ == "__main__":
    main()
